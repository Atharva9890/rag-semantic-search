"""The interface both backends implement. Kept deliberately small - add and
search are the only two operations anything in this project needs, and
every extra method I was tempted to add (delete, update, list) turned out
to be something I could do by re-ingesting instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.types import Chunk, SearchResult


class VectorStore(ABC):
    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None:
        """Embeds (if not already embedded) and persists chunks. Re-adding a
        chunk with an ID that already exists should overwrite it, not
        duplicate it - both backends key on Chunk.id for this reason.
        """

    @abstractmethod
    def search(self, query_embedding: list[float], k: int) -> list[SearchResult]:
        """Returns the k nearest chunks to query_embedding, best match
        first.
        """

    @abstractmethod
    def count(self) -> int:
        """How many chunks are currently stored - mostly for /search's
        response metadata and the eval harness's sanity checks.
        """
