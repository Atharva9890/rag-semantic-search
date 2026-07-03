"""Walks a file or directory, turns everything it finds into Chunks, and
hands them to whichever vector store is configured. This is the whole
"ingestion pipeline" - load, chunk, embed (embedding happens inside the
store's .add(), not here), store.
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from app.chunking import chunk_text
from app.types import Chunk
from app.vectorstore import get_vector_store

_SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    # join with a blank line between pages so the chunker's paragraph-first
    # splitting doesn't accidentally weld the last sentence of page 4 onto
    # the first sentence of page 5.
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _load_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path)
    return _read_text_file(path)


def _iter_source_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES)


def ingest_path(path: str | Path, source_prefix: str | None = None) -> dict[str, int]:
    """Ingests a single file or every supported file under a directory.
    Returns per-file chunk counts so callers (the CLI, the /ingest
    endpoint) can report what actually happened instead of a bare total.
    """
    root = Path(path)
    files = _iter_source_files(root)
    if not files:
        raise FileNotFoundError(f"no supported files ({sorted(_SUPPORTED_SUFFIXES)}) found under {root}")

    store = get_vector_store()
    counts: dict[str, int] = {}

    for file_path in files:
        text = _load_file(file_path)
        if not text.strip():
            counts[file_path.name] = 0
            continue

        source = f"{source_prefix}/{file_path.name}" if source_prefix else file_path.name
        chunks: list[Chunk] = chunk_text(text, source=source)
        store.add(chunks)
        counts[file_path.name] = len(chunks)

    return counts


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m app.ingest <file-or-directory>")
        raise SystemExit(1)

    result = ingest_path(sys.argv[1])
    total = sum(result.values())
    for name, n in result.items():
        print(f"  {name}: {n} chunks")
    print(f"ingested {total} chunks from {len(result)} file(s)")
