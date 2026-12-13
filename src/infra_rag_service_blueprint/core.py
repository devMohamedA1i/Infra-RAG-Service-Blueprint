"""Hybrid retrieval blueprint: BM25 plus hashed dense embeddings."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


def hash_embedding(text, dimensions=128):
    vector = np.zeros(dimensions, dtype=np.float32)
    tokens = tokenize(text)
    grams = list(tokens) + [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]
    for gram in grams:
        digest = hashlib.sha256(gram.encode()).digest()
        index = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = np.linalg.norm(vector)
    return (vector / norm if norm else vector).astype(np.float32)


def cosine(a, b):
    return float(np.dot(a, b))


def chunk_text(text, max_chars=1200, overlap_chars=150):
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    id: int
    document_id: str
    text: str
    embedding: tuple[float, ...]
    metadata: dict

    def to_dict(self):
        return {
            "id": self.id,
            "document_id": self.document_id,
            "text": self.text,
            "metadata": self.metadata,
        }


class RagStore:
    def __init__(self, path=":memory:"):
        self.path = str(path)
        self._lock = threading.Lock()
        self._memory = None
        if self.path == ":memory:":
            self._memory = sqlite3.connect(self.path, check_same_thread=False)
            self._memory.row_factory = sqlite3.Row
        conn = self._conn()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.commit()
        if self._memory is None:
            conn.close()

    def _conn(self):
        if self._memory is not None:
            return self._memory
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add_document(self, document_id, text, metadata=None, max_chars=1200):
        pieces = chunk_text(text, max_chars=max_chars)
        ids = []
        with self._lock, self._conn() as conn:
            for piece in pieces:
                embedding = hash_embedding(piece).tolist()
                cur = conn.execute(
                    "INSERT INTO chunks(document_id,text,embedding,metadata) VALUES(?,?,?,?)",
                    (
                        document_id,
                        piece,
                        __import__("json").dumps(embedding),
                        __import__("json").dumps(metadata or {}),
                    ),
                )
                ids.append(cur.lastrowid)
        return ids

    def all_chunks(self):
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM chunks ORDER BY id").fetchall()
        return [
            ChunkRecord(
                r["id"],
                r["document_id"],
                r["text"],
                tuple(__import__("json").loads(r["embedding"])),
                __import__("json").loads(r["metadata"]),
            )
            for r in rows
        ]


class HybridRetriever:
    def __init__(self, store):
        self.store = store

    def search(self, query, top_k=5, vector_weight=0.7):
        chunks = self.store.all_chunks()
        if not chunks:
            return []
        query_vector = hash_embedding(query)
        query_terms = Counter(tokenize(query))
        avg_len = sum(len(tokenize(c.text)) for c in chunks) / len(chunks) or 1
        scored = []
        bm25_scores = []
        for chunk in chunks:
            terms = Counter(tokenize(chunk.text))
            score = 0.0
            for term, q_count in query_terms.items():
                freq = terms.get(term, 0)
                if not freq:
                    continue
                df = sum(1 for other in chunks if term in tokenize(other.text))
                idf = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
                denom = freq + 1.5 * (1 - 0.75 + 0.75 * len(terms) / avg_len)
                score += q_count * idf * (freq * 2.5) / denom
            bm25_scores.append(score)
        max_bm25 = max(bm25_scores) or 1.0
        for chunk, bm25 in zip(chunks, bm25_scores, strict=True):
            dense = cosine(query_vector, np.array(chunk.embedding, dtype=np.float32))
            blended = vector_weight * dense + (1 - vector_weight) * (bm25 / max_bm25)
            scored.append((blended, chunk))
        scored.sort(key=lambda item: -item[0])
        return [{"chunk": chunk.to_dict(), "score": score} for score, chunk in scored[:top_k]]

    def answer(self, query, top_k=3):
        results = self.search(query, top_k=top_k)
        citations = []
        sentences = []
        for result in results:
            chunk = result["chunk"]
            citations.append(
                {
                    "document_id": chunk["document_id"],
                    "chunk_id": chunk["id"],
                    "score": result["score"],
                }
            )
            sentences.extend(
                [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk["text"]) if s.strip()]
            )
        return {"answer": " ".join(sentences[:3]), "citations": citations, "results": results}
