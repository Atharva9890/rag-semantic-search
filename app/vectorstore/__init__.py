"""Picks a VectorStore implementation based on settings.vector_backend. This
is the only place that needs to know both backends exist - everything else
just imports get_vector_store() and calls .add() / .search() on whatever
comes back.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import settings
from app.vectorstore.base import VectorStore


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    if settings.vector_backend == "faiss":
        from app.vectorstore.faiss_store import FaissVectorStore

        return FaissVectorStore()
    if settings.vector_backend == "pgvector":
        from app.vectorstore.pgvector_store import PgVectorStore

        return PgVectorStore()
    raise ValueError(
        f"unknown VECTOR_BACKEND {settings.vector_backend!r} - expected 'faiss' or 'pgvector'"
    )
