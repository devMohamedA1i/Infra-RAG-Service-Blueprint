from fastapi.testclient import TestClient

from infra_rag_service_blueprint import RagStore, chunk_text, create_app, hash_embedding
from infra_rag_service_blueprint.cli import build_parser


def test_chunk_hash_and_store():
    assert len(chunk_text("a. " * 500, max_chars=100)) > 1
    vector = hash_embedding("retrieval augmented generation")
    assert len(vector) == 128
    store = RagStore()
    ids = store.add_document("doc1", "Paris is the capital of France. Berlin is in Germany.")
    assert len(ids) == 1


def test_api_ingest_query():
    app = create_app(RagStore())
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert (
            client.post(
                "/ingest", json={"document_id": "d1", "text": "Paris is the capital of France."}
            ).status_code
            == 200
        )
        result = client.post("/query", json={"query": "capital of France", "top_k": 1}).json()
        assert "Paris" in result["answer"]
        assert result["citations"][0]["document_id"] == "d1"


def test_cli_parser():
    args = build_parser().parse_args(["query", "hello"])
    assert args.top_k == 3
