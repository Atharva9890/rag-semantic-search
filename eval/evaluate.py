"""Recall@k against a small hand-written Q&A set. This isn't trying to be a
rigorous IR benchmark - it's twelve questions I wrote myself against docs I
also wrote myself, so I know exactly which source file should answer each
one. What it's actually for is catching regressions: if I change the
chunk size, swap the embedding model, or "improve" the chunker, this is
what tells me whether retrieval quality moved in the direction I meant it
to, on both backends, instead of guessing from a handful of manual queries.

Run against whichever backend VECTOR_BACKEND currently points at:
    VECTOR_BACKEND=faiss python -m eval.evaluate
    VECTOR_BACKEND=pgvector python -m eval.evaluate
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.embeddings import embed_query
from app.vectorstore import get_vector_store

_DATASET_PATH = Path(__file__).parent / "dataset.jsonl"


@dataclass
class EvalCase:
    question: str
    expected_source: str


def load_dataset() -> list[EvalCase]:
    cases = []
    with open(_DATASET_PATH) as f:
        for line in f:
            row = json.loads(line)
            cases.append(EvalCase(question=row["question"], expected_source=row["expected_source"]))
    return cases


def evaluate(k: int = 3) -> None:
    cases = load_dataset()
    store = get_vector_store()

    hits = 0
    reciprocal_ranks = []
    misses = []

    for case in cases:
        results = store.search(embed_query(case.question), k)
        sources = [r.chunk.source for r in results]

        if case.expected_source in sources:
            hits += 1
            rank = sources.index(case.expected_source) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)
            misses.append((case.question, case.expected_source, sources))

    recall_at_k = hits / len(cases)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    print(f"backend:      {settings.vector_backend}")
    print(f"chunks:       {store.count()}")
    print(f"questions:    {len(cases)}")
    print(f"recall@{k}:     {recall_at_k:.2f} ({hits}/{len(cases)})")
    print(f"MRR@{k}:        {mrr:.2f}")

    if misses:
        print("\nmisses:")
        for question, expected, got in misses:
            print(f"  Q: {question}")
            print(f"     expected {expected!r}, got {got}")


if __name__ == "__main__":
    import sys

    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    evaluate(k)
