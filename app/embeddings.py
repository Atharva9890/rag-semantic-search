"""Thin wrapper around Ollama's embedding endpoint. Everything else in this
project imports from here rather than touching langchain_ollama directly -
if I ever swap embedding providers, this is the one file that changes.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_ollama import OllamaEmbeddings

from app.config import settings


@lru_cache(maxsize=1)
def _client() -> OllamaEmbeddings:
    # lru_cache instead of a module-level global so tests can blow away the
    # cache and rebuild against a different model/URL without a process
    # restart - `_client.cache_clear()` does it.
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embeds documents for ingestion. Ollama doesn't parallelize a
    batch call internally as far as I've observed - it's still one request
    per text under the hood - so this is really just a convenience wrapper,
    not a real throughput win. Fine for the corpus sizes this project
    targets (hundreds to low thousands of chunks on a laptop).
    """
    if not texts:
        return []
    return _client().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    """Separate from embed_texts because some embedding models (not
    nomic-embed-text, but others) use a different prompt template for
    queries vs. documents. Keeping the call sites distinct means swapping
    to one of those models later doesn't require hunting down every
    embed_texts call that was secretly embedding a query.
    """
    return _client().embed_query(text)
