from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Hierarchical Layout-Aware Multimodal RAG"
    debug: bool = False

    data_root: Path = Path("/tmp/hierarchical_rag_data")
    processed_root: Path = Path("/tmp/hierarchical_rag_data/processed")
    chroma_root: Path = Path("/tmp/hierarchical_rag_data/chroma")
    bm25_root: Path = Path("/tmp/hierarchical_rag_data/bm25")
    sparse_index_path: Path = Path("/tmp/hierarchical_rag_data/bm25/index.pkl")
    doc_registry_path: Path = Path("/tmp/hierarchical_rag_data/documents.json")
    chunk_registry_path: Path = Path("/tmp/hierarchical_rag_data/chunks.json")

    dense_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "gpt2"
    llm_device: str = "cpu"
    llm_max_tokens: int = 280
    llm_temperature: float = 0.2

    api_prefix: str = "/api"
    enable_cross_encoder_rerank: bool = True
    enable_llm_generation: bool = True
    max_candidates: int = 25

    top_k_dense: int = 20
    top_k_sparse: int = 25
    final_top_k: int = 5
    rrf_k: float = 60.0

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
