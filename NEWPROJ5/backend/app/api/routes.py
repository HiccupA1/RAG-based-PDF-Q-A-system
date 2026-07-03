from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi import Request
from fastapi.responses import FileResponse, StreamingResponse

from app.api.schemas import IngestResponse, SearchQuery, SearchResponse, SourceBlock
from app.services.pipeline_service import RagPipelineService

_SANITIZE_DOC_ID = re.compile(r"[^a-zA-Z0-9._-]+")


def create_router() -> APIRouter:
    router = APIRouter()

    async def get_service(request: Request) -> RagPipelineService:
        service = getattr(request.app.state, "rag_service", None)
        if service is None:
            raise HTTPException(status_code=500, detail="Pipeline service unavailable")
        return service

    @router.get("/documents")
    async def list_documents(service: RagPipelineService = Depends(get_service)):
        return service.get_documents()

    @router.get("/documents/{doc_id}/chunks")
    async def get_document_chunks(doc_id: str, service: RagPipelineService = Depends(get_service)):
        return {"doc_id": doc_id, "chunks": service.get_document_chunks(doc_id)}

    @router.get("/documents/{doc_id}/file")
    async def serve_document_file(doc_id: str, service: RagPipelineService = Depends(get_service)):
        docs = service.get_documents()
        record = next((item for item in docs if item["doc_id"] == doc_id), None)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        source_pdf = Path(record["source_pdf"])
        if not source_pdf.exists():
            raise HTTPException(status_code=404, detail="Source file not found")
        return FileResponse(
            path=str(source_pdf),
            filename=f"{doc_id}.pdf",
            media_type="application/pdf",
        )

    @router.post("/documents/ingest", response_model=IngestResponse)
    async def ingest_document(
        file: UploadFile = File(...),
        doc_id: str | None = None,
        service: RagPipelineService = Depends(get_service),
    ):
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")

        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        safe_doc_id = _SANITIZE_DOC_ID.sub("_", doc_id or file.filename)
        staging_root = service.settings.processed_root / "uploads"
        staged = staging_root / safe_doc_id
        staging_root.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(file_bytes)

        result = await service.ingest_pdf_path(str(staged), doc_id=safe_doc_id)
        return IngestResponse(
            doc_id=result["doc_id"],
            total_pages=result["total_pages"],
            chunk_count=result["chunk_count"],
            chunk_stats=result["chunk_stats"],
            warnings=result["warnings"],
        )

    @router.post("/search")
    async def search_documents(request: SearchQuery, service: RagPipelineService = Depends(get_service)):
        results = service.search_chunks(request.query, request.doc_ids, top_k=request.top_k)
        sources = service.search.format_sources(results)
        top = sources[: request.top_k]
        response = SearchResponse(
            query=request.query,
            results=[SourceBlock.model_validate(source) for source in top],
        )
        return response

    @router.get("/chat/stream")
    async def chat_stream(
        query: str = Query(..., min_length=3),
        doc_ids: Optional[str] = Query(default=None),
        top_k: int = Query(default=5, ge=1, le=20),
        service: RagPipelineService = Depends(get_service),
    ):
        selected_doc_ids = [value.strip() for value in (doc_ids.split(",") if doc_ids else []) if value.strip()]

        async def _event_stream():
            try:
                reranked = await asyncio.get_running_loop().run_in_executor(
                    None,
                    lambda: service.search_chunks(query=query, top_k=top_k, doc_ids=selected_doc_ids),
                )
                sources = service.search.format_sources(reranked)
                selected_sources = sources[:top_k]

                yield f"event: start\\ndata: {json.dumps({'type': 'start'})}\\n\\n"

                for token in service.generator.stream(
                    query=query,
                    contexts=selected_sources,
                    doc_ids=selected_doc_ids,
                ):
                    payload = {"type": "token", "text": token}
                    yield f"data: {json.dumps(payload)}\\n\\n"

                yield f"event: done\\ndata: {json.dumps({'type': 'done', 'sources': selected_sources})}\\n\\n"
            except Exception as exc:  # noqa: BLE001
                payload = {"type": "error", "text": str(exc)}
                yield f"event: error\\ndata: {json.dumps(payload)}\\n\\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store"},
        )

    return router
