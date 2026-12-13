"""FastAPI RAG blueprint service."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .core import HybridRetriever, RagStore


class IngestRequest(BaseModel):
    document_id: str
    text: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


def create_app(store=None):
    store = store or RagStore()
    retriever = HybridRetriever(store)
    app = FastAPI(title="infra-rag-service-blueprint", version="0.1.0")
    app.state.store = store
    app.state.retriever = retriever

    @app.get("/health")
    async def health():
        return {"status": "ok", "chunks": len(store.all_chunks())}

    @app.post("/ingest")
    async def ingest(payload: IngestRequest):
        ids = store.add_document(payload.document_id, payload.text, payload.metadata)
        return {"document_id": payload.document_id, "chunk_ids": ids}

    @app.post("/query")
    async def query(payload: QueryRequest):
        return retriever.answer(payload.query, top_k=payload.top_k)

    return app
