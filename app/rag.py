"""The "generation" half of RAG - retrieve, then ask a local model to
answer using only what was retrieved. Kept separate from the vectorstore
and embeddings modules because this is the one piece that's genuinely
optional: /search works fine without ever touching this file. /ask is
where retrieval quality actually gets stress-tested, since a bad
retrieval shows up immediately as a wrong or evasive answer instead of
just a low similarity score nobody looks at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from langchain_ollama import ChatOllama

from app.config import settings
from app.embeddings import embed_query
from app.types import SearchResult
from app.vectorstore import get_vector_store

_SYSTEM_PROMPT = """You answer questions using ONLY the context provided below. \
If the context doesn't contain enough information to answer, say so plainly \
instead of guessing - a wrong confident answer is worse than "I don't know." \
Cite which source file each part of your answer came from, like [source.md]."""


@dataclass
class RagAnswer:
    answer: str
    sources: list[SearchResult] = field(default_factory=list)


@lru_cache(maxsize=1)
def _chat_client() -> ChatOllama:
    return ChatOllama(model=settings.chat_model, base_url=settings.ollama_base_url, temperature=0.1)


def _build_context(sources: list[SearchResult]) -> str:
    blocks = []
    for r in sources:
        blocks.append(f"[{r.chunk.source}] (similarity {r.score:.2f})\n{r.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def answer(question: str, k: int | None = None) -> RagAnswer:
    """Retrieves the top-k chunks for `question`, then asks the local chat
    model to answer grounded in exactly that context - nothing else. If
    retrieval comes back empty (nothing ingested yet), I skip the model
    call entirely rather than let it hallucinate an answer from its own
    training data, which would defeat the point of building this at all.
    """
    top_k = k or settings.default_top_k
    query_embedding = embed_query(question)
    sources = get_vector_store().search(query_embedding, top_k)

    if not sources:
        return RagAnswer(
            answer="I don't have anything ingested yet, so I can't answer that. Run ingestion first.",
            sources=[],
        )

    context = _build_context(sources)
    messages = [
        ("system", _SYSTEM_PROMPT),
        ("human", f"Context:\n\n{context}\n\nQuestion: {question}"),
    ]
    response = _chat_client().invoke(messages)
    return RagAnswer(answer=response.content, sources=sources)
