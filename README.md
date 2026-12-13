# infra-rag-service-blueprint

End-to-end RAG microservice blueprint with ingestion worker logic, hybrid retrieval, and an eval-ready query API. Production deployments swap the SQLite store for pgvector using the bundled Compose service.

Built in Python for DevOps, application security, and backend infrastructure—container-ready, auditable, and tested offline.

## Problem

RAG samples often show only a vector search snippet. This blueprint wires ingestion, chunking, hybrid scoring, citations, and serving into one testable service.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Ingest and query from the CLI:

```bash
infra-rag-service-blueprint ingest notes.txt --document-id notes --db rag.db
infra-rag-service-blueprint query "capital of France" --db rag.db
```

3. Run the API:

```bash
infra-rag-service-blueprint serve --db rag.db --port 8080
```

## Architecture

Documents are chunked on sentence boundaries with overlap. Embeddings use a deterministic hashing embedder for offline tests; replace `hash_embedding` with a model embedder and `RagStore` with pgvector in production. Retrieval blends cosine similarity with BM25.

## Usage

```python
from infra_rag_service_blueprint import RagStore, HybridRetriever

store = RagStore("rag.db")
store.add_document("d1", "Paris is the capital of France.")
print(HybridRetriever(store).answer("capital of France"))
```

CLI commands: `serve [--host HOST] [--port PORT] [--db PATH]`, `ingest FILE --document-id ID [--db PATH]`, and `query TEXT [--db PATH] [--top-k N]`.

## License

Apache-2.0. See [LICENSE](LICENSE).
