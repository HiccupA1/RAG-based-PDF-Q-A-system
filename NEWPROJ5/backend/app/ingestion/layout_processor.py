from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import pdfplumber

from .captioning import ImageCaptioner
from .config import IngestionConfig
from .models import BBox, ChunkType, IngestionResult, LayoutChunk, TableMetadata
from .ocr import OCRTextLine, extract_text_lines_from_image
from .utils import ensure_directory, join_text_lines, make_stable_id, normalize_bbox

LOGGER = logging.getLogger(__name__)


class LayoutAwarePdfProcessor:
    """
    Layout-aware ingestion for PDF documents.

    Extracts text blocks using word/line clustering, table structures, image assets,
    and applies OCR fallback for pages without extractable text.
    """

    def __init__(
        self,
        config: IngestionConfig,
        captioner: Optional[ImageCaptioner] = None,
    ) -> None:
        self.config = config
        self.captioner = captioner

    def process_pdf(self, source_pdf: Path | str, doc_id: Optional[str] = None) -> IngestionResult:
        pdf_path = Path(source_pdf).expanduser().resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc_id = doc_id or self._derive_doc_id(pdf_path)
        artifacts_dir = ensure_directory(self.config.output_root / doc_id)
        images_dir = ensure_directory(artifacts_dir / "images")

        page_index: dict[str, list[str]] = {}
        chunks: List[LayoutChunk] = []
        stats: dict[str, int] = defaultdict(int)
        warnings: List[str] = []

        with pdfplumber.open(str(pdf_path)) as pdf:
            total_pages = len(pdf.pages)

            for page_number, page in enumerate(pdf.pages, start=1):
                page_id = f"{doc_id}::page-{page_number}"
                page_index[page_id] = []
                page_chunks: List[LayoutChunk] = []

                try:
                    page_chunks.extend(
                        self._extract_text_chunks(page=page, source_pdf=pdf_path, doc_id=doc_id, page_id=page_id, page_number=page_number)
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = f"Text extraction failed on page {page_number}: {exc}"
                    LOGGER.warning(msg)
                    warnings.append(msg)

                if self.config.extract_tables:
                    try:
                        page_chunks.extend(
                            self._extract_table_chunks(
                                page=page,
                                source_pdf=pdf_path,
                                doc_id=doc_id,
                                page_id=page_id,
                                page_number=page_number,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        msg = f"Table extraction failed on page {page_number}: {exc}"
                        LOGGER.warning(msg)
                        warnings.append(msg)

                if self.config.include_images:
                    try:
                        page_chunks.extend(
                            self._extract_image_chunks(
                                page=page,
                                source_pdf=pdf_path,
                                doc_id=doc_id,
                                page_id=page_id,
                                page_number=page_number,
                                images_dir=images_dir,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        msg = f"Image extraction failed on page {page_number}: {exc}"
                        LOGGER.warning(msg)
                        warnings.append(msg)

                if not page_chunks and self.config.include_ocr_fallback:
                    try:
                        page_chunks.extend(
                            self._extract_ocr_chunks(
                                page=page,
                                source_pdf=pdf_path,
                                doc_id=doc_id,
                                page_id=page_id,
                                page_number=page_number,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        msg = f"OCR fallback failed on page {page_number}: {exc}"
                        LOGGER.warning(msg)
                        warnings.append(msg)

                if not page_chunks:
                    msg = f"No extractable content on page {page_number}"
                    LOGGER.info(msg)
                    warnings.append(msg)
                    continue

                for chunk in page_chunks:
                    chunks.append(chunk)
                    page_index[page_id].append(chunk.chunk_id)
                    stats[chunk.chunk_type.value] += 1

            stats["pages_with_content"] = sum(1 for values in page_index.values() if values)

        return IngestionResult(
            doc_id=doc_id,
            source_pdf=pdf_path,
            total_pages=total_pages,
            artifacts_dir=artifacts_dir,
            chunks=chunks,
            page_index=page_index,
            chunk_count_by_type={k: int(v) for k, v in stats.items()},
            stats={
                "pages_processed": total_pages,
                "chunks_total": len(chunks),
            },
            warnings=warnings,
        )

    def _derive_doc_id(self, pdf_path: Path) -> str:
        stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", pdf_path.stem).strip("_") or "document"
        return stem

    def _extract_text_chunks(
        self,
        page: "pdfplumber.page.Page",
        source_pdf: Path,
        doc_id: str,
        page_id: str,
        page_number: int,
    ) -> List[LayoutChunk]:
        words = page.extract_words(
            x_tolerance=self.config.line_tolerance,
            y_tolerance=self.config.line_tolerance,
            keep_blank_chars=False,
            use_text_flow=True,
        )
        if not words:
            return []

        lines = self._cluster_words_to_lines(words)
        paragraphs = self._cluster_lines_to_paragraphs(lines)
        chunks: List[LayoutChunk] = []
        cursor = 0

        for paragraph in paragraphs:
            paragraph_text = join_text_lines(line["text"] for line in paragraph)
            if len(paragraph_text) < self.config.min_text_block_chars:
                continue

            for part in self._split_long_text(paragraph_text, self.config.max_text_block_chars):
                chunk_id = make_stable_id(
                    doc_id,
                    page_id,
                    "text",
                    str(page_number),
                    str(cursor),
                    part[:40],
                )
                chunks.append(
                    LayoutChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        source_path=source_pdf,
                        page_number=page_number,
                        chunk_type=ChunkType.TEXT,
                        content=part,
                        sequence=cursor,
                        parent_id=page_id,
                        bbox=self._bbox_union([line["bbox"] for line in paragraph]),
                        metadata={
                            "source": "layout_words",
                            "line_count": len(paragraph),
                            "page_size": [float(page.width), float(page.height)],
                        },
                    )
                )
                cursor += 1
        return chunks

    def _extract_table_chunks(
        self,
        page: "pdfplumber.page.Page",
        source_pdf: Path,
        doc_id: str,
        page_id: str,
        page_number: int,
    ) -> List[LayoutChunk]:
        if not self.config.extract_tables:
            return []

        chunks: List[LayoutChunk] = []
        seen: set[tuple[float, float, float, float]] = set()
        cursor = 0

        for table_settings in self.config.table_settings:
            tables = page.find_tables(table_settings=table_settings)
            for table_index, table in enumerate(tables):
                rows = table.extract() if hasattr(table, "extract") else []
                if not rows:
                    continue

                bbox = normalize_bbox(table.bbox if hasattr(table, "bbox") else None)
                if bbox is not None:
                    quantized = tuple(round(v, 2) for v in bbox)
                    if quantized in seen:
                        continue
                    seen.add(quantized)

                markdown = self._table_to_markdown(rows)
                if not markdown:
                    continue

                column_count = max((len(r) for r in rows), default=0)
                valid_rows = len([row for row in rows if any(cell not in (None, "") for cell in row)])
                chunk_id = make_stable_id(
                    doc_id,
                    page_id,
                    "table",
                    str(page_number),
                    str(table_index),
                    markdown[:60],
                )
                metadata = TableMetadata(
                    rows=valid_rows,
                    cols=column_count,
                    has_header=valid_rows > 1,
                    bbox=bbox,
                ).model_dump()
                metadata["source"] = "pdf_table"
                metadata["page_size"] = [float(page.width), float(page.height)]

                chunks.append(
                    LayoutChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        source_path=source_pdf,
                        page_number=page_number,
                        chunk_type=ChunkType.TABLE,
                        content=markdown,
                        markdown=markdown,
                        sequence=cursor,
                        parent_id=page_id,
                        bbox=bbox,
                        metadata=metadata,
                    )
                )
                cursor += 1

        return chunks

    def _extract_image_chunks(
        self,
        page: "pdfplumber.page.Page",
        source_pdf: Path,
        doc_id: str,
        page_id: str,
        page_number: int,
        images_dir: Path,
    ) -> List[LayoutChunk]:
        if not self.config.include_images:
            return []

        chunks: List[LayoutChunk] = []
        cursor = 0

        for idx, image in enumerate(page.images or []):
            x0 = float(image.get("x0", 0.0))
            x1 = float(image.get("x1", 0.0))
            y0 = float(image.get("y0", 0.0))
            y1 = float(image.get("y1", 0.0))
            width = x1 - x0
            height = y1 - y0
            if width < self.config.image_min_width or height < self.config.image_min_height:
                continue

            bbox = (
                max(0.0, x0 - self.config.crop_padding_pts),
                max(0.0, y0 - self.config.crop_padding_pts),
                min(float(page.width), x1 + self.config.crop_padding_pts),
                min(float(page.height), y1 + self.config.crop_padding_pts),
            )

            crop = page.crop(bbox)
            if crop is None:
                continue

            image_name = f"{doc_id}_p{page_number:03d}_img_{idx:02d}_{cursor:03d}.png"
            image_path = images_dir / image_name
            crop.to_image(resolution=self.config.image_render_dpi).original.save(image_path, format="PNG")

            caption = None
            if self.config.caption_images:
                if self.captioner is None:
                    self.captioner = ImageCaptioner.from_config(self.config)
                caption = self.captioner.caption(image_path)

            chunk_content = caption if caption else f"Diagram or chart asset {image_name}"
            chunk_id = make_stable_id(
                doc_id,
                page_id,
                "image",
                str(page_number),
                str(idx),
                str(cursor),
            )

            chunks.append(
                LayoutChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_path=source_pdf,
                    page_number=page_number,
                    chunk_type=ChunkType.IMAGE,
                    content=chunk_content,
                    sequence=cursor,
                    parent_id=page_id,
                    bbox=self._bbox_union([bbox]),
                    metadata={
                        "image_asset": str(image_path),
                        "source": "pdf_image",
                        "page_size": [float(page.width), float(page.height)],
                        "caption": caption,
                    },
                )
            )
            cursor += 1

        return chunks

    def _extract_ocr_chunks(
        self,
        page: "pdfplumber.page.Page",
        source_pdf: Path,
        doc_id: str,
        page_id: str,
        page_number: int,
    ) -> List[LayoutChunk]:
        rendered = page.to_image(resolution=self.config.ocr_render_dpi).original
        ocr_lines = extract_text_lines_from_image(
            image=rendered,
            language=self.config.ocr_language,
            min_confidence=self.config.ocr_min_confidence,
        )
        if not ocr_lines:
            return []

        chunks: List[LayoutChunk] = []
        for cursor, line in enumerate(ocr_lines):
            chunk_id = make_stable_id(
                doc_id,
                page_id,
                "ocr",
                str(page_number),
                str(cursor),
                line.text[:40],
            )
            chunks.append(
                LayoutChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_path=source_pdf,
                    page_number=page_number,
                    chunk_type=ChunkType.OCR,
                    content=line.text,
                    sequence=cursor,
                    parent_id=page_id,
                    bbox=line.bbox,
                    metadata={
                        "source": "ocr_fallback",
                        "confidence": line.confidence,
                        "page_size": [float(page.width), float(page.height)],
                    },
                )
            )
        return chunks

    def _cluster_words_to_lines(self, words: list[dict]) -> list[dict[str, object]]:
        if not words:
            return []

        ordered = sorted(words, key=lambda item: (float(item.get("top", 0.0)), float(item.get("x0", 0.0))))
        lines: list[dict[str, object]] = []

        for word in ordered:
            text = str(word.get("text", "")).strip()
            if not text:
                continue

            y = (float(word.get("top", 0.0)) + float(word.get("bottom", 0.0))) / 2
            line_entry = None
            for line in lines:
                if abs(float(line["center_y"]) - y) <= self.config.line_tolerance:
                    line_entry = line
                    break

            if line_entry is None:
                lines.append(
                    {
                        "center_y": y,
                        "words": [word],
                    }
                )
            else:
                line_words = line_entry["words"]
                assert isinstance(line_words, list)
                line_words.append(word)

        normalized: list[dict[str, object]] = []
        for line in lines:
            line_words = sorted(line["words"], key=lambda item: float(item.get("x0", 0.0)))
            line["words"] = line_words
            texts = [str(item.get("text", "")).strip() for item in line_words]
            bbox = self._bbox_union(
                [
                    (
                        float(item.get("x0", 0.0)),
                        float(item.get("top", 0.0)),
                        float(item.get("x1", 0.0)),
                        float(item.get("bottom", 0.0)),
                    )
                    for item in line_words
                ]
            )
            normalized.append(
                {
                    "text": join_text_lines(texts),
                    "bbox": bbox,
                    "y0": float(line.get("center_y")),
                }
            )

        return sorted(normalized, key=lambda item: item["y0"])

    def _cluster_lines_to_paragraphs(self, lines: list[dict[str, object]]) -> list[list[dict[str, object]]]:
        if not lines:
            return []

        paragraphs: list[list[dict[str, object]]] = []
        current: list[dict[str, object]] = []
        previous = float(lines[0]["y0"]) if lines else 0.0

        for line in lines:
            y0 = float(line["y0"])
            if current and abs(y0 - previous) > self.config.paragraph_tolerance:
                paragraphs.append(current)
                current = []
            current.append(line)
            previous = y0

        if current:
            paragraphs.append(current)
        return paragraphs

    @staticmethod
    def _split_long_text(text: str, max_chars: int) -> List[str]:
        content = text.strip()
        if not content:
            return []
        if len(content) <= max_chars:
            return [content]

        out: List[str] = []
        step = max(1, max_chars - 120)
        for start in range(0, len(content), step):
            out.append(content[start : start + max_chars].strip())
        return [item for item in out if item]

    @staticmethod
    def _bbox_union(bboxes: list[BBox | None]) -> BBox | None:
        normalized = [normalize_bbox(bbox) for bbox in bboxes if bbox is not None]
        if not normalized:
            return None

        x0, y0, x1, y1 = normalized[0]
        for candidate in normalized[1:]:
            x0 = min(x0, candidate[0])
            y0 = min(y0, candidate[1])
            x1 = max(x1, candidate[2])
            y1 = max(y1, candidate[3])
        return (x0, y0, x1, y1)

    @staticmethod
    def _table_to_markdown(rows: list[list[object]]) -> str:
        normalized = [["" if cell is None else str(cell).replace("|", "\\|") for cell in row] for row in rows]
        if not normalized or not normalized[0]:
            return ""

        def normalize_row(row: list[str]) -> str:
            cells = [str(cell).replace("\n", " ").strip() for cell in row]
            return "| " + " | ".join(cells) + " |"

        width = max(len(row) for row in normalized)
        padded = [row + [""] * (width - len(row)) for row in normalized]

        header = normalize_row(padded[0])
        sep = "| " + " | ".join(["---"] * width) + " |"
        body = "\n".join(normalize_row(row) for row in padded[1:])

        if body:
            return f"{header}\n{sep}\n{body}"
        return header
