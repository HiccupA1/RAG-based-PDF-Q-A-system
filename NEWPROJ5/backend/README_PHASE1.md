# Backend Directory Structure (Phase 1)

backend/
├── app/
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── captioning.py
│   │   ├── config.py
│   │   ├── layout_processor.py
│   │   ├── models.py
│   │   ├── ocr.py
│   │   ├── pipeline.py
│   │   └── utils.py
│   └── __init__.py
├── data/
│   └── processed/              # created at runtime
├── pyproject.toml
└── README_PHASE1.md

Phase 1 pipeline currently implemented:
- Layout-aware PDF parsing with pdfplumber.
- Text block extraction with layout clustering.
- Table extraction + Markdown conversion.
- Image cropping, saving, and optional captioning.
- OCR fallback path for textless pages.
- Typed chunk model with parent page linkage in metadata.
