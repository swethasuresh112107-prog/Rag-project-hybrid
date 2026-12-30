"""Compare dense, BM25 and hybrid retrieval using file-level Recall@5 and MRR@5."""
import json
from pathlib import Path

from retrieval import Retriever

K = 5
MODES = ("dense", "bm25", "hybrid", "rerank")


def main():
    questions = json.loads(Path("eval_questions.json").read_text(encoding="utf-8"))
    retriever = Retriever()
    indexed = {c["file"] for c in retriever.chunks.values()}
    unknown = sorted({q["file"] for q in questions} - indexed)
    if unknown:
        raise SystemExit(f"Files in eval_questions.json that are not indexed: {unknown}")

    results, misses = {}, []
    for mode in MODES:
        hits, reciprocal = 0, 0.0
        for q in questions:
            files = [c["file"] for c in retriever.search(q["question"], k=K, mode=mode)]
            if q["file"] in files:
                hits += 1
                reciprocal += 1 / (files.index(q["file"]) + 1)
            else:
                misses.append((mode, q, files))
        results[mode] = (hits / len(questions), reciprocal / len(questions), len(questions) - hits)

    print(f"\n{len(questions)} questions\n")
    print(f"{'mode':<8}{'Recall@5':>10}{'MRR@5':>8}{'misses':>8}")
    for mode, (recall, mrr, missed) in results.items():
        print(f"{mode:<8}{recall:>10.3f}{mrr:>8.3f}{missed:>8}")

    print("\nMisses")
    if not misses:
        print("none")
    for mode, q, files in misses:
        print(f"[{mode}] {q['question']}")
        print(f"  expected: {q['file']}")
        print(f"  got:      {', '.join(dict.fromkeys(files)) or 'nothing'}")


if __name__ == "__main__":
    main()