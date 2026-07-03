from __future__ import annotations

import argparse
from pathlib import Path

from .config import IngestionConfig
from .pipeline import IngestionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 ingestion for PDF documents.")
    parser.add_argument("pdf_path", help="Path to source PDF document")
    parser.add_argument("--doc-id", help="Optional explicit document identifier", default=None)
    parser.add_argument("--output-root", help="Override output directory", default="backend/data/processed")
    parser.add_argument("--no-images", action="store_true", help="Disable image extraction")
    parser.add_argument("--no-tables", action="store_true", help="Disable table extraction")
    parser.add_argument("--no-caption", action="store_true", help="Disable image captioning")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fallback")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = IngestionConfig(
        output_root=Path(args.output_root),
        include_images=not args.no_images,
        extract_tables=not args.no_tables,
        caption_images=not args.no_caption and not args.no_images,
        include_ocr_fallback=not args.no_ocr,
    )
    pipeline = IngestionPipeline(config=config)
    result = pipeline.ingest(Path(args.pdf_path), doc_id=args.doc_id)
    print(f"doc_id={result.doc_id}")
    print(f"pages={result.total_pages}")
    print(f"chunks={result.chunk_count()}")
    for key, value in result.chunk_count_by_type.items():
        print(f"{key}={value}")
    if result.warnings:
        print("warnings:")
        for warning in result.warnings:
            print(f"- {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
