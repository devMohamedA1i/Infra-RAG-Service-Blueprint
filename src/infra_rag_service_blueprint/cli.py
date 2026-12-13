"""CLI for infra-rag-service-blueprint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from . import __version__
from .app import create_app
from .core import HybridRetriever, RagStore


def build_parser():
    p = argparse.ArgumentParser(
        prog="infra-rag-service-blueprint",
        description="Ingest documents and answer with hybrid retrieval citations.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the RAG service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--db", default="rag.db")
    ing = sub.add_parser("ingest", help="ingest a text file")
    ing.add_argument("file", type=Path)
    ing.add_argument("--document-id", required=True)
    ing.add_argument("--db", default="rag.db")
    q = sub.add_parser("query", help="answer a query from stored chunks")
    q.add_argument("query")
    q.add_argument("--db", default="rag.db")
    q.add_argument("--top-k", type=int, default=3)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        store = RagStore(args.db)
        if args.command == "serve":
            uvicorn.run(create_app(store), host=args.host, port=args.port)
            return 0
        if args.command == "ingest":
            ids = store.add_document(args.document_id, args.file.read_text(encoding="utf-8"))
            print(json.dumps({"chunk_ids": ids}))
            return 0
        print(json.dumps(HybridRetriever(store).answer(args.query, top_k=args.top_k), indent=2))
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
