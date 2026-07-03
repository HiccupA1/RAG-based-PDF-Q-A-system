from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class IngestionConfig:
    # Output
    output_root: Path = Path("backend/data/processed")
    include_images: bool = True
    include_ocr_fallback: bool = True

    # Layout extraction
    line_tolerance: float = 3.0
    paragraph_tolerance: float = 9.0
    min_text_block_chars: int = 2
    min_line_overlap_ratio: float = 0.35
    max_text_chunk_chars: int = 1800

    # Table extraction
    extract_tables: bool = True
    table_settings: list[dict] = field(
        default_factory=lambda: [
            {
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 3,
                "join_tolerance": 3,
                "intersection_tolerance": 2,
                "edge_min_length": 3,
            },
            {
                "vertical_strategy": "text",
                "horizontal_strategy": "text",
                "snap_tolerance": 2,
                "join_tolerance": 2,
                "intersection_tolerance": 2,
            },
        ]
    )

    # Image extraction
    image_min_width: int = 90
    image_min_height: int = 90
    image_render_dpi: int = 220
    crop_padding_pts: float = 2.0

    # OCR
    ocr_language: str = "eng"
    ocr_render_dpi: int = 300
    ocr_min_confidence: int = 45

    # Captioning
    caption_images: bool = True
    caption_model: str = "Salesforce/blip-image-captioning-base"
    caption_device: str = "cpu"

