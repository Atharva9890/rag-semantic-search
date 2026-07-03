"""Local, single-file vector index - no services to run, which is why it's
the default backend. Good enough for the corpus sizes this project
actually targets (personal notes, a handful of PDFs); not something I'd
reach for past maybe a few hundred thousand chunks on a laptop, at which
point pgvector's ability to filter/join against real SQL columns starts
mattering more than FAISS's raw speed anyway.

FAISS wants int64 IDs, not the "source::3" strings Chunk.id actually is, so
this file's main job beyond wrapping faiss itself is maintaining the
string-id <-> int-id mapping and persisting it next to the index.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np

from app.config import settings
from app.embeddings import embed_texts
from app.types import Chunk, SearchResult
from app.vectorstore.base import VectorStore


class FaissVectorStore(VectorStore):
    def __init__(self) -> None:
        self._dir = Path(settings.faiss_index_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.faiss"
        self._meta_path = self._dir / "meta.pkl"

        self._metadata: dict[int, Chunk] = {}
        self._id_to_int: dict[str, int] = {}
        self._next_int_id = 0

        if self._index_path.exists() and self._meta_path.exists():
            self._index = faiss.read_index(str(self._index_path))
            with open(self._meta_path, "rb") as f:
                saved = pickle.load(f)
            self._metadata = saved["metadata"]
            self._id_to_int = saved["id_to_int"]
            self._next_int_id = saved["next_int_id"]
        else:
            # inner product on L2-normalized vectors == cosine similarity.
            # I normalize by hand (see _normalize) rather than using
            # IndexFlatIP directly on raw embeddings, since Ollama's
            # embeddings aren't unit-length and cosine is what "similar
            # meaning" actually means here, not raw dot product magnitude.
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(settings.embedding_dim))

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid dividing a zero vector into NaNs
        return vectors / norms

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        to_embed = [c.text for c in chunks if c.embedding is None]
        if to_embed:
            embedded = iter(embed_texts(to_embed))
            for c in chunks:
                if c.embedding is None:
                    c.embedding = next(embedded)

        # upserting: if a chunk's string ID already exists, drop its old
        # vector before re-adding, otherwise the index ends up with two
        # entries for the same logical chunk.
        existing_int_ids = [self._id_to_int[c.id] for c in chunks if c.id in self._id_to_int]
        if existing_int_ids:
            self._index.remove_ids(np.array(existing_int_ids, dtype=np.int64))

        int_ids = []
        for c in chunks:
            int_id = self._id_to_int.get(c.id)
            if int_id is None:
                int_id = self._next_int_id
                self._next_int_id += 1
                self._id_to_int[c.id] = int_id
            int_ids.append(int_id)
            self._metadata[int_id] = c

        vectors = self._normalize(np.array([c.embedding for c in chunks], dtype=np.float32))
        self._index.add_with_ids(vectors, np.array(int_ids, dtype=np.int64))
        self._save()

    def search(self, query_embedding: list[float], k: int) -> list[SearchResult]:
        if self._index.ntotal == 0:
            return []
        query = self._normalize(np.array([query_embedding], dtype=np.float32))
        scores, ids = self._index.search(query, min(k, self._index.ntotal))
        results = []
        for score, int_id in zip(scores[0], ids[0]):
            if int_id == -1:  # faiss pads with -1 when fewer than k results exist
                continue
            results.append(SearchResult(chunk=self._metadata[int(int_id)], score=float(score)))
        return results

    def count(self) -> int:
        return self._index.ntotal

    def _save(self) -> None:
        faiss.write_index(self._index, str(self._index_path))
        with open(self._meta_path, "wb") as f:
            pickle.dump(
                {"metadata": self._metadata, "id_to_int": self._id_to_int, "next_int_id": self._next_int_id},
                f,
            )
