"""The only piece of this pipeline that doesn't need Ollama or a database
running, so it's the only thing that gets unit tests in CI - everything
else (embeddings, both vector stores, retrieval, generation) is exercised
by scripts/demo.sh and eval/evaluate.py against the real services instead,
since mocking Ollama out would just be testing my mocks.
"""

from app.chunking import chunk_text


def test_short_text_stays_one_chunk():
    chunks = chunk_text("just a short sentence.", source="short.md")
    assert len(chunks) == 1
    assert chunks[0].text == "just a short sentence."


def test_long_text_splits_into_multiple_chunks():
    text = "word " * 2000
    chunks = chunk_text(text, source="long.md")
    assert len(chunks) > 1


def test_chunk_ids_are_deterministic_and_ordered():
    text = "word " * 2000
    chunks = chunk_text(text, source="doc.md")
    ids = [c.id for c in chunks]
    assert ids == [f"doc.md::{i}" for i in range(len(chunks))]


def test_chunk_index_matches_position():
    text = "word " * 2000
    chunks = chunk_text(text, source="doc.md")
    for i, c in enumerate(chunks):
        assert c.chunk_index == i


def test_source_is_carried_onto_every_chunk():
    text = "word " * 2000
    chunks = chunk_text(text, source="doc.md")
    assert all(c.source == "doc.md" for c in chunks)
