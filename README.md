# rag-semantic-search

[![CI](https://github.com/Atharva9890/rag-semantic-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Atharva9890/rag-semantic-search/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A retrieval-augmented generation pipeline, built to be a real, runnable
version of the "1M-Document RAG Semantic Search" line on my resume rather
than a slide deck about one. Everything here runs locally and for $0 -
Ollama for embeddings and generation, and a choice of FAISS (in-process) or
Postgres+pgvector for the vector store.

Given a folder of `.txt`/`.md`/`.pdf` files, it chunks them, embeds the
chunks, stores the vectors, and answers questions grounded in whatever it
retrieves - either through a Python API or a small FastAPI service.

![demo](docs/demo.gif)

## Why it's built this way

**Two vector store backends behind one interface.** My resume lists both
FAISS and pgvector, so I wanted an honest implementation of each rather
than picking one and hand-waving the other. `app/vectorstore/base.py`
defines a three-method `VectorStore` interface (`add`, `search`, `count`);
`faiss_store.py` and `pgvector_store.py` both implement it, and
`VECTOR_BACKEND=faiss|pgvector` picks which one loads. Both use exact
cosine similarity - FAISS via `IndexFlatIP` on L2-normalized vectors,
pgvector via `<=>` with no approximate index - so their results should
agree, and the eval harness below confirms they do.

**No ANN index on the pgvector table, on purpose.** I built one first
(`ivfflat`, `lists=100`) and it silently returned zero rows against a
3-row test table. An `ivfflat` index clusters rows into `lists` buckets
and only probes a few per query; with far more buckets than rows, that's
degenerate, and it can miss everything without raising an error. Removed
it - at this project's actual scale (personal notes, low thousands of
chunks) an exact sequential scan is correct at any size and plenty fast,
and it keeps pgvector directly comparable to FAISS's exact index for eval
purposes. Scaling past that would mean adding an index *and* tuning it
against real data volume, not cargo-culting a default. Full writeup is in
the comment above `_SCHEMA` in `app/vectorstore/pgvector_store.py`.

**Ollama runs natively, not in Docker.** `docker-compose.yml` only starts
Postgres. Ollama in Docker on Apple Silicon can't use the GPU, which makes
embedding and generation painfully slow for no reason - so Ollama runs on
the host and Postgres runs in a container, which is also just what you'd
actually do if this were a real service talking to a real database.

**Grounded answers, with an explicit "I don't know."** The chat prompt in
`app/rag.py` tells the model to answer only from retrieved context and say
so if the context doesn't cover the question, instead of guessing. If
nothing has been ingested yet, `answer()` skips the model call entirely
rather than let it hallucinate from training data - which would defeat the
point of RAG.

## Architecture

```
 file/dir ──▶ chunk_text() ──▶ embed_texts() ──▶ VectorStore.add()
                (LangChain          (Ollama /            (FAISS or
             text splitter)      nomic-embed-text)        pgvector)

 question ──▶ embed_query() ──▶ VectorStore.search() ──▶ ChatOllama
                                    (top-k chunks)      (llama3.2, grounded
                                                          in retrieved text)
```

- `app/chunking.py` - recursive character splitting (paragraph → line →
  sentence → word), configurable size/overlap
- `app/embeddings.py` - thin wrapper around `OllamaEmbeddings`
- `app/vectorstore/` - the `VectorStore` interface and both backends
- `app/ingest.py` - walks a file or directory, chunks + embeds + stores
- `app/rag.py` - retrieval + grounded generation
- `app/api.py` - FastAPI service: `/ingest`, `/search`, `/ask`, `/stats`
- `eval/` - recall@k harness against a hand-written question set
- `bench/` - real search-latency measurements for both backends

## Quickstart

Requires [Ollama](https://ollama.com) running locally and Docker for the
pgvector backend (optional - FAISS needs neither Docker nor Postgres).

```bash
ollama pull nomic-embed-text
ollama pull llama3.2

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # defaults work as-is for the FAISS backend

./scripts/demo.sh      # ingest sample docs, search, ask, eval, bench
```

To use pgvector instead of FAISS:

```bash
docker compose up -d postgres
# in .env: VECTOR_BACKEND=pgvector
```

To run the API:

```bash
uvicorn app.api:app --reload
# POST /ingest   (multipart file upload)
# POST /search   {"query": "...", "k": 5}
# POST /ask      {"question": "...", "k": 5}
# GET  /stats
```

## Eval results

`eval/dataset.jsonl` is twelve questions I wrote by hand against the three
sample docs in `docs/sample_docs/`, each with a known correct source file.
`eval/evaluate.py` embeds each question, retrieves top-k, and checks
whether the right source shows up.

```
$ python -m eval.evaluate 3
backend:      faiss
chunks:       14
questions:    12
recall@3:     1.00 (12/12)
MRR@3:        1.00

$ VECTOR_BACKEND=pgvector python -m eval.evaluate 3
backend:      pgvector
chunks:       14
questions:    12
recall@3:     1.00 (12/12)
MRR@3:        1.00
```

Both backends hit perfect recall on this set and agree with each other,
which is expected - they're both doing exact cosine similarity over the
same embeddings. This dataset is small and self-authored, so treat it as a
regression check (did a chunking/model change make retrieval worse?), not
a claim that retrieval is solved in general.

## Benchmark

`bench/bench.py` measures pure vector-store search latency (embedding
excluded) over 100 iterations against the 14-chunk sample corpus on my
M-series MacBook:

```
--- FAISS ---
mean:  2.58 ms   p50: 0.05 ms   p95: 0.07 ms

--- pgvector ---
mean:  16.86 ms  p50: 15.50 ms  p95: 24.70 ms
```

FAISS is an in-process index, so most calls are sub-millisecond; the mean
gets pulled up by first-call warmup. pgvector pays a real network round
trip to Postgres every time, which is the expected tradeoff for getting a
real SQL database (joins, filters, access control) instead of a
special-purpose index file. Neither number means much at 14 chunks - it's
here to be rerun and compared after any change, not as a scaling claim.

## Honest limitations

- No reranking - retrieval is a single dense-vector similarity pass.
- No hybrid (keyword + vector) search.
- The eval set is small and written by me, not an independent benchmark.
- pgvector has no ANN index, which is the right call at this project's
  scale and the wrong call well past it - see the writeup above.
- No auth, no rate limiting, no connection pooling on the pgvector
  backend - this is a portfolio project, not a production service.

## License

MIT - see [LICENSE](LICENSE).
