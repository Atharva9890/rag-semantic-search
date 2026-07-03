"""Turns raw document text into the Chunk objects everything downstream
(embeddings, vector stores, eval) actually works with.

I use LangChain's RecursiveCharacterTextSplitter rather than hand-rolling
this - it tries to split on paragraph breaks first, then sentences, then
words, only falling back to a hard character cut if it has to. That matters
more than the exact chunk_size number: a chunk that got sliced mid-sentence
embeds worse than one that respects a natural boundary, even at the same
length.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.types import Chunk


def chunk_text(text: str, source: str) -> list[Chunk]:
    """Splits one document's text into Chunks, IDed by source+position so
    re-ingesting the same file produces the same IDs (upsert, not duplicate).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(text)
    return [
        Chunk(id=f"{source}::{i}", text=piece, source=source, chunk_index=i)
        for i, piece in enumerate(pieces)
        if piece.strip()  # the splitter occasionally hands back whitespace-only tail pieces
    ]
