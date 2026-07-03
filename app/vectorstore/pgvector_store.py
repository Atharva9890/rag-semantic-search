"""Postgres + pgvector backend - the one that actually needs `docker compose
up -d postgres` running first. This is the backend I'd point at if this
project needed to live next to other relational data (which document a
chunk came from, who uploaded it, access control) instead of being a
fully separate index - joining against real SQL beats maintaining a
parallel ID-mapping system by hand, which is most of what faiss_store.py
exists to do.

I open a fresh connection per call rather than pooling. For this project's
actual traffic (a demo, an eval run, occasional real use) that overhead is
noise, and it sidesteps a whole class of "stale connection after postgres
restarted" bugs that a naive pool would hit in local dev. A real production
deployment would want a pool (psycopg_pool) - noted here rather than
pretending this is more production-ready than it is.
"""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings
from app.embeddings import embed_texts
from app.types import Chunk, SearchResult
from app.vectorstore.base import VectorStore

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    chunk_index INT NOT NULL,
    text TEXT NOT NULL,
    embedding VECTOR({dim}) NOT NULL
);
"""
# Deliberately no ivfflat/hnsw index here. I tried one first (ivfflat,
# lists=100) and it silently returned zero rows against a 3-row table -
# ivfflat clusters the data into `lists` buckets and only probes a couple
# of them per query, so an index with way more lists than rows is
# degenerate and can miss everything. That's not a toy-data-only problem,
# it's the general shape of the bug: an approximate index needs enough
# rows to actually approximate something, and "enough" is a moving target
# I'd rather not silently get wrong.
#
# Without an index, `<=> ORDER BY ... LIMIT k` falls back to an exact
# sequential scan - computing cosine distance against every row and
# sorting - which is correct at any table size and plenty fast for what
# this project actually targets (personal notes, low thousands of
# chunks). It's also what makes this backend directly comparable to
# FaissVectorStore's IndexFlatIP, which is exact too. If this ever needs
# to scale past that, the fix is adding an ivfflat/hnsw index *and*
# tuning lists/probes (or hnsw's m/ef_search) against real data volume -
# not cargo-culting a default that happens to break on small tables.


class PgVectorStore(VectorStore):
    def __init__(self) -> None:
        self._ensure_schema()

    def _connect(self) -> psycopg.Connection:
        # register_vector() looks up the "vector" type's OID in the
        # database, so it only works once CREATE EXTENSION has actually
        # run - which is exactly the chicken-and-egg _ensure_schema below
        # has to solve on a brand new database.
        conn = psycopg.connect(settings.postgres_dsn)
        register_vector(conn)
        return conn

    def _ensure_schema(self) -> None:
        # first pass: no register_vector yet, since the extension might not
        # exist. This connection only ever runs DDL, never touches a
        # vector-typed value directly, so it doesn't need the adapter.
        with psycopg.connect(settings.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute(_SCHEMA.format(dim=settings.embedding_dim))
            conn.commit()

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        to_embed = [c.text for c in chunks if c.embedding is None]
        if to_embed:
            embedded = iter(embed_texts(to_embed))
            for c in chunks:
                if c.embedding is None:
                    c.embedding = next(embedded)

        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (id, source, chunk_index, text, embedding)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    source = EXCLUDED.source,
                    chunk_index = EXCLUDED.chunk_index,
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding
                """,
                [(c.id, c.source, c.chunk_index, c.text, c.embedding) for c in chunks],
            )
            conn.commit()

    def search(self, query_embedding: list[float], k: int) -> list[SearchResult]:
        with self._connect() as conn, conn.cursor() as cur:
            # <=> is pgvector's cosine *distance* (0 = identical, 2 =
            # opposite) - I flip it to a similarity score (1 - distance) so
            # callers see "higher is better" regardless of which backend
            # answered, matching FaissVectorStore.
            # explicit ::vector cast - psycopg doesn't know a plain Python
            # list should become a pgvector value just because
            # register_vector() ran; that adapter covers *results* coming
            # back, not guessing the type of an outgoing parameter.
            cur.execute(
                """
                SELECT id, source, chunk_index, text, 1 - (embedding <=> %s::vector) AS score
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, query_embedding, k),
            )
            rows = cur.fetchall()

        return [
            SearchResult(
                chunk=Chunk(id=row[0], source=row[1], chunk_index=row[2], text=row[3]),
                score=float(row[4]),
            )
            for row in rows
        ]

    def count(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            return cur.fetchone()[0]
