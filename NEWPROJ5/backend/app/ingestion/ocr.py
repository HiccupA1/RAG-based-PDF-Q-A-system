from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from PIL import Image

from .utils import BBox

LOGGER = logging.getLogger(__name__)


@dataclass
class OCRTextLine:
    text: str
    bbox: BBox
    confidence: float


def _safe_confidence(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def extract_text_lines_from_image(
    image: Image.Image,
    language: str = "eng",
    min_confidence: int = 45,
) -> List[OCRTextLine]:
    """
    Uses pytesseract to recover text from page images when a PDF has
    no text extraction path.
    """
    try:
        import pytesseract  # type: ignore
        from pytesseract import Output  # type: ignore
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("OCR dependency missing: %s", exc)
        return []

    try:
        data = pytesseract.image_to_data(
            image,
            lang=language,
            output_type=Output.DICT,
            config="--psm 6",
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("OCR execution failed: %s", exc)
        return []

    lines: dict[tuple[int, int], list[dict]] = {}
    count = len(data.get("text", []))

    for i in range(count):
        raw_text = str(data["text"][i]).strip()
        conf = _safe_confidence(data.get("conf", [0])[i])
        if conf < min_confidence or not raw_text:
            continue

        block_num = int(data.get("block_num", [0])[i])
        line_num = int(data.get("line_num", [0])[i])
        key = (block_num, line_num)
        bucket = lines.setdefault(key, [])
        bucket.append(
            {
                "text": raw_text,
                "x": float(data.get("left", [0])[i]),
                "y": float(data.get("top", [0])[i]),
                "w": float(data.get("width", [0])[i]),
                "h": float(data.get("height", [0])[i]),
                "conf": conf,
            }
        )

    output: list[OCRTextLine] = []
    for key in sorted(lines):
        words = lines[key]
        words.sort(key=lambda v: v["x"])
        text = " ".join(w["text"] for w in words).strip()
        if not text:
            continue

        x0 = min(w["x"] for w in words)
        y0 = min(w["y"] for w in words)
        x1 = max(w["x"] + w["w"] for w in words)
        y1 = max(w["y"] + w["h"] for w in words)
        conf = sum(w["conf"] for w in words) / len(words)
        output.append(OCRTextLine(text=text, bbox=(x0, y0, x1, y1), confidence=conf))
    return output


def is_ocr_available() -> bool:
    try:
        import pytesseract  # type: ignore
    except Exception:
        return False
    return True
