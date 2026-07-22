"""Ingest a single uploaded file: extract text -> chunk -> embed -> store.

Idempotent: the same file content (by SHA-256 hash) is never ingested twice.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from pypdf import PdfReader

from . import store
from .config import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_DIR


def _file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_text(path: Path) -> str:
    """Extract plain text from a PDF/TXT/MD file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")


def _chunk_text(text: str) -> list[str]:
    """Split text into ~CHUNK_SIZE character pieces, preferring paragraph boundaries.

    Consecutive chunks share CHUNK_OVERLAP characters so context isn't lost at the seams.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= CHUNK_SIZE:
            current = f"{current}\n{para}".strip()
            continue

        if current:
            chunks.append(current)
            tail = current[-CHUNK_OVERLAP:] if CHUNK_OVERLAP > 0 else ""
            current = f"{tail}\n{para}".strip()
        else:
            current = para

        # A single paragraph longer than CHUNK_SIZE: hard-split it.
        while len(current) > CHUNK_SIZE:
            chunks.append(current[:CHUNK_SIZE])
            current = current[CHUNK_SIZE - CHUNK_OVERLAP:]

    if current.strip():
        chunks.append(current.strip())
    return chunks


def ingest_file(uploaded_name: str, data: bytes, foundry_client, source_name: str | None = None) -> dict:
    """Ingest raw file bytes. Returns a status dict.

    status is one of: "ingested" | "skipped" | "failed".
    """
    file_hash = _file_hash(data)
    if store.document_exists(file_hash):
        return {"status": "skipped", "reason": "already_ingested", "filename": uploaded_name}

    # Keep the original file on disk (lets us re-chunk later if needed).
    safe_name = Path(uploaded_name).name
    dest = DOCUMENTS_DIR / safe_name
    dest.write_bytes(data)

    text = _extract_text(dest)
    if not text.strip():
        return {"status": "failed", "reason": "no_text_extracted", "filename": uploaded_name}

    pieces = _chunk_text(text)
    embeddings = foundry_client.embed(pieces)

    chunks = [
        {"ordinal": i, "section": None, "text": piece, "embedding": emb}
        for i, (piece, emb) in enumerate(zip(pieces, embeddings))
    ]
    store.add_document(
        filename=safe_name,
        source_name=source_name or safe_name,
        file_hash=file_hash,
        chunks=chunks,
    )
    return {"status": "ingested", "filename": uploaded_name, "chunks": len(chunks)}
