#!/usr/bin/env bash
# Walks through the whole pipeline against the sample docs: ingest, search,
# ask. Assumes the venv is already active and Ollama is running - see the
# README's quickstart if either of those isn't true yet.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== ingesting docs/sample_docs =="
python -m app.ingest docs/sample_docs

echo
echo "== semantic search: 'how does leader election work' =="
python - <<'PY'
from app.embeddings import embed_query
from app.vectorstore import get_vector_store

results = get_vector_store().search(embed_query("how does leader election work"), 3)
for r in results:
    print(f"  [{r.score:.3f}] {r.chunk.source} :: {r.chunk.text[:80]}...")
PY

echo
echo "== ask: 'What happens when a Kafka partition leader crashes?' =="
python - <<'PY'
from app.rag import answer

result = answer("What happens when a Kafka partition leader crashes?")
print(result.answer)
print()
print("sources:", [s.chunk.source for s in result.sources])
PY

echo
echo "== eval: recall@3 on the hand-written question set =="
python -m eval.evaluate 3

echo
echo "== bench: search latency =="
python -m bench.bench 50
