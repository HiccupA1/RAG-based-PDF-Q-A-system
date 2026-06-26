# Hierarchical Layout-Aware Multimodal RAG

Production-ready starter for a **hierarchical layout-aware RAG stack** with PDF ingestion, hybrid dense + sparse retrieval, RRF fusion, local cross-encoder reranking, and SSE-based streamed answers.

## Repository structure

- `backend/`: FastAPI service, ingestion pipeline, indexing + search + synthesis.
- `frontend/`: Next.js UI with document viewer + chat interface.

## Backend

- Layout-aware PDF parser (pdfplumber)
  - text block extraction with layout grouping
  - table extraction + markdown conversion
  - image crop + optional BLIP captioning
  - OCR fallback using Tesseract when needed
- Hybrid indexing
  - Chroma vector index (sentence-transformers)
  - BM25 inverted index (`rank-bm25`) for keywords
- Retrieval pipeline
  - RRF blend of dense + sparse
  - optional cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default)
  - SSE answer streaming endpoint

## Quick start

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Set `NEXT_PUBLIC_API_BASE=http://localhost:8000/api` if frontend runs elsewhere.

## API

- `POST /api/documents/ingest` (`multipart/form-data`: `file`, optional `doc_id`)
- `GET /api/documents`
- `GET /api/documents/{doc_id}/chunks`
- `GET /api/documents/{doc_id}/file`
- `POST /api/search`
- `GET /api/chat/stream?query=...&doc_ids=...&top_k=...` (SSE)

## Notes

- OCR (`pytesseract`) and captioning (`transformers`) are optional fallbacks; pipeline continues without them if dependencies are unavailable.
- Registry files and indices are persisted under `/tmp/hierarchical_rag_data` by default and configurable via `RAG_*` environment variables.
