"""HTTP surface over the pipeline - thin on purpose. Every endpoint here is a
few lines of glue around ingest.py / embeddings.py / vectorstore / rag.py,
none of which know FastAPI exists. That split is what makes the eval
harness and the CLI able to reuse the exact same code paths this API
hits, instead of two implementations quietly drifting apart.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from app.embeddings import embed_query
from app.ingest import ingest_path
from app.rag import answer as rag_answer
from app.vectorstore import get_vector_store

app = FastAPI(title="rag-semantic-search")


class SearchRequest(BaseModel):
    query: str
    k: int | None = None


class SearchHit(BaseModel):
    source: str
    chunk_index: int
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchHit]


class AskRequest(BaseModel):
    question: str
    k: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SearchHit]


class IngestResponse(BaseModel):
    chunks_by_file: dict[str, int]
    total_chunks: int


class StatsResponse(BaseModel):
    backend: str
    chunk_count: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    from app.config import settings

    store = get_vector_store()
    return StatsResponse(backend=settings.vector_backend, chunk_count=store.count())


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    from app.config import settings

    query_embedding = embed_query(req.query)
    results = get_vector_store().search(query_embedding, req.k or settings.default_top_k)
    return SearchResponse(
        results=[
            SearchHit(source=r.chunk.source, chunk_index=r.chunk.chunk_index, text=r.chunk.text, score=r.score)
            for r in results
        ]
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    result = rag_answer(req.question, k=req.k)
    return AskResponse(
        answer=result.answer,
        sources=[
            SearchHit(source=s.chunk.source, chunk_index=s.chunk.chunk_index, text=s.chunk.text, score=s.score)
            for s in result.sources
        ],
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile) -> IngestResponse:
    # ingest_path() wants a real path on disk (PdfReader and Path.read_text
    # both do), so an uploaded file gets written to a temp path under its
    # original name rather than teaching the ingestion pipeline to also
    # understand file-like objects for this one caller.
    suffix = Path(file.filename or "upload").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        counts = ingest_path(tmp_path, source_prefix=None)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    finally:
        tmp_path.unlink(missing_ok=True)

    # ingest_path keys results by the temp file's basename, not the
    # original upload name - swap it back so the response matches what
    # the caller actually sent.
    renamed = {file.filename or tmp_path.name: v for v in counts.values()}
    return IngestResponse(chunks_by_file=renamed, total_chunks=sum(counts.values()))
