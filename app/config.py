"""All the knobs I actually need, read from the environment once at import
time. Kept as a plain dataclass instead of pydantic-settings since I don't
need validation beyond "did I typo an env var name" - and that's something
I'll notice the first time I run the thing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # Ollama - both the embedding model and the chat model I use for the
    # generation half of RAG run through the same local Ollama instance.
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-embed-text"))
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", "llama3.2"))

    # which VectorStore implementation to use - see app/vectorstore/.
    # "faiss" needs nothing else running; "pgvector" needs the postgres
    # service from docker-compose.yml up.
    vector_backend: str = field(default_factory=lambda: os.getenv("VECTOR_BACKEND", "faiss"))
    faiss_index_dir: str = field(default_factory=lambda: os.getenv("FAISS_INDEX_DIR", "data/faiss_index"))
    postgres_dsn: str = field(
        default_factory=lambda: os.getenv("POSTGRES_DSN", "postgresql://rag:rag@localhost:5433/rag")
    )

    # chunking - these are the two numbers that most affect retrieval
    # quality, see the README for why I landed on these.
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120")))

    # embedding dimensionality for nomic-embed-text. If you swap the
    # embedding model, update this - pgvector's column type is fixed at
    # table-creation time and won't accept a different width silently, it'll
    # just error, which is the right failure mode.
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "768")))

    default_top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))


settings = Settings()
