"""Part 4: rerank hybrid search candidates with a cross-encoder."""
import os
from functools import lru_cache

from sentence_transformers import CrossEncoder

MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")


@lru_cache(maxsize=1)
def _model() -> CrossEncoder:
    # Loaded on first use, then reused for every query.
    return CrossEncoder(MODEL_NAME, max_length=512)


def rerank(query, candidates, k=5, text_of=lambda c: c["text"]):
    """Return the k candidates most relevant to the query, best first.

    candidates: the results from hybrid search, in any format.
    text_of:    function that gets the chunk text from one candidate.
    """
    if not candidates:
        return []
    pairs = [(query, text_of(c)) for c in candidates]
    scores = _model().predict(pairs, batch_size=16, show_progress_bar=False)
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [candidates[i] for i in order[:k]]