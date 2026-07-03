"""Shared data shapes. Small enough that I didn't want them scattered across
chunking.py, ingest.py, and vectorstore/ each defining their own slightly
different version of "a chunk of text with some metadata."
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # filename (or path) this chunk came from
    chunk_index: int  # position of this chunk within its source document
    embedding: list[float] | None = None


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # higher is more similar - see each store's docstring for what scale this is on
