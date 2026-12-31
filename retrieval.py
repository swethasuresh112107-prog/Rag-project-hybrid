"""Hybrid retrieval: ChromaDB (dense) + BM25 (keyword), merged with Reciprocal Rank Fusion."""
import hashlib
import json
import re
import sys
import threading
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rerank import rerank

CHUNKS = Path("data/chunks.jsonl")
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def rrf(rankings, k=60):
    """Merge ranked id lists; ids ranked high in several lists come first."""
    scores = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self):
        if not CHUNKS.is_file():
            raise SystemExit(f"{CHUNKS} not found. Run: python ingest.py")
        raw = CHUNKS.read_bytes()
        chunks = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        self.chunks = {c["id"]: c for c in chunks}
        self.ids = list(self.chunks)
        texts = [f"{c['section']}\n\n{c['text']}" for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.model = SentenceTransformer(MODEL)
        self._lock = threading.Lock()

        # A new chunks file or model gives a new fingerprint, which triggers a rebuild
        fingerprint = hashlib.sha256(MODEL.encode() + raw).hexdigest()
        client = chromadb.PersistentClient(path="chroma_db")
        self.collection = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
        if (self.collection.metadata or {}).get("fingerprint") != fingerprint:
            client.delete_collection("docs")
            self.collection = client.create_collection("docs", metadata={"hnsw:space": "cosine"})
            self._index(texts)
            # Saved last, so an interrupted build is redone on the next run
            self.collection.modify(metadata={"fingerprint": fingerprint})

    def _index(self, texts):
        limit = self.model.max_seq_length
        long = sum(len(ids) > limit for ids in self.model.tokenizer(texts, verbose=False)["input_ids"])
        print(f"Indexing {len(texts)} chunks ({long} exceed {limit} tokens and will be truncated)")
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        for i in range(0, len(texts), 1000):
            self.collection.add(ids=self.ids[i : i + 1000], embeddings=vectors[i : i + 1000].tolist())

    def add_chunks(self, new_chunks):
        """Append new chunks to chunks.jsonl, ChromaDB, and BM25 without restarting."""
        if not new_chunks:
            return 0
        with self._lock:
            new_ids = [c["id"] for c in new_chunks]
            new_texts = [f"{c['section']}\n\n{c['text']}" for c in new_chunks]
            vectors = self.model.encode(new_texts, normalize_embeddings=True)

            with open(CHUNKS, "a", encoding="utf-8") as out:
                out.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in new_chunks)

            for i in range(0, len(new_texts), 1000):
                self.collection.add(
                    ids=new_ids[i : i + 1000],
                    embeddings=vectors[i : i + 1000].tolist(),
                )

            for c in new_chunks:
                self.chunks[c["id"]] = c
            self.ids = list(self.chunks)
            all_texts = [f"{c['section']}\n\n{c['text']}" for c in self.chunks.values()]
            self.bm25 = BM25Okapi([tokenize(t) for t in all_texts])

            fingerprint = hashlib.sha256(MODEL.encode() + CHUNKS.read_bytes()).hexdigest()
            self.collection.modify(metadata={"fingerprint": fingerprint})
        return len(new_chunks)

    def dense(self, query, k=20):
        vector = self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
        return self.collection.query(query_embeddings=[vector.tolist()], n_results=k)["ids"][0]

    def keyword(self, query, k=20):
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [self.ids[i] for i in best if scores[i] > 0]

    def search(self, query, k=5, mode="hybrid"):
        """Return the top k chunks. mode: hybrid, dense, bm25, or rerank."""
        if not query.strip():
            return []
        if mode == "dense":
            ids = self.dense(query, k)
        elif mode == "bm25":
            ids = self.keyword(query, k)
        elif mode == "hybrid":
            pool = max(k, 20)
            ids = rrf([self.dense(query, pool), self.keyword(query, pool)])[:k]
        elif mode == "rerank":
            pool = max(k * 4, 20)
            candidates = self.search(query, k=pool, mode="hybrid")
            return rerank(query, candidates, k=k, text_of=lambda c: f"{c['section']}\n\n{c['text']}")
        else:
            raise ValueError(f"unknown mode: {mode}")
        return [self.chunks[i] for i in ids]


if __name__ == "__main__":
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"
    question = " ".join(sys.argv[1:]) or "How does dependency injection work in FastAPI?"
    retriever = Retriever()
    for mode in ("dense", "bm25", "hybrid", "rerank"):
        print(f"\n=== {mode} ===")
        for n, c in enumerate(retriever.search(question, mode=mode), 1):
            print(f"{n}. {c['section']}\n   {c['url']}")