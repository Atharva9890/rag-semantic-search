"""Real, measured search latency for both backends against the sample
corpus - not a made-up number in a README. Same discipline as
raft-kv-store's bench/main.go: run it, print what actually happened,
and that's the number that goes in the README.

This measures search() only, not embedding - embedding time is
Ollama-model-dependent and already visible on its own if anyone cares,
but the thing actually worth comparing between FAISS and pgvector is
how each one performs on the same query vectors once you have them.

    VECTOR_BACKEND=faiss python -m bench.bench
    VECTOR_BACKEND=pgvector python -m bench.bench
"""

from __future__ import annotations

import statistics
import time

from app.config import settings
from app.embeddings import embed_query
from app.vectorstore import get_vector_store

_QUERIES = [
    "How does Raft elect a leader?",
    "What does a Kafka consumer track between restarts?",
    "Why chunk documents before embedding them?",
    "What makes an approximate nearest neighbor index degenerate?",
    "How does Raft replicate its log to followers?",
]


def bench(iterations: int = 50, k: int = 5) -> None:
    store = get_vector_store()
    if store.count() == 0:
        raise RuntimeError("nothing ingested - run `python -m app.ingest docs/sample_docs` first")

    # embed once per query up front so the timing loop below measures pure
    # vector-store search latency, not Ollama round trips.
    embedded_queries = [embed_query(q) for q in _QUERIES]

    latencies_ms = []
    for i in range(iterations):
        query_embedding = embedded_queries[i % len(embedded_queries)]
        start = time.perf_counter()
        store.search(query_embedding, k)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[int(len(latencies_ms) * 0.95) - 1]
    mean = statistics.mean(latencies_ms)

    print(f"backend:    {settings.vector_backend}")
    print(f"chunks:     {store.count()}")
    print(f"iterations: {iterations}, k={k}")
    print(f"mean:       {mean:.2f} ms")
    print(f"p50:        {p50:.2f} ms")
    print(f"p95:        {p95:.2f} ms")


if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    bench(n)
