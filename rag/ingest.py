"""Ingest a single uploaded file: extract text -> chunk -> embed -> store.

Idempotent: the same file content (by SHA-256 hash) is never ingested twice.
Chunking is structure-aware — see `rag.chunking` for why that matters here.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from pypdf import PdfReader

from . import retrieve, store
from .chunking import chunk_document
from .config import DOCUMENTS_DIR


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


def _is_scanned_pdf(path: Path) -> bool:
    """True when a PDF carries page images but no embedded fonts.

    Such a file is a scan: pypdf finds nothing to extract and the document would
    otherwise be dropped without a word. Telling the two cases apart matters
    because the fix is different — a scan needs OCR, an empty file needs replacing.
    """
    if path.suffix.lower() != ".pdf":
        return False
    try:
        reader = PdfReader(str(path))
    except Exception:  # noqa: BLE001 - unreadable file is reported by the caller
        return False
    has_image = has_font = False
    for page in reader.pages:
        resources = page.get("/Resources") or {}
        if resources.get("/Font"):
            has_font = True
        xobjects = resources.get("/XObject")
        if xobjects and any(
            ref.get_object().get("/Subtype") == "/Image"
            for ref in xobjects.get_object().values()
        ):
            has_image = True
    return has_image and not has_font


def _chunk_text(text: str) -> list[str]:
    """Chunk texts of `text`, without the section metadata.

    Kept as a thin wrapper because it is the shape the tests and the plan matrix
    refer to; `rag.chunking.chunk_document` is the real implementation and the
    one `ingest_file` uses, since it also returns each chunk's section.
    """
    return [c.text for c in chunk_document(text)]


def ingest_file(uploaded_name: str, data: bytes, foundry_client, source_name: str | None = None) -> dict:
    """Ingest raw file bytes. Returns a status dict.

    status is one of: "ingested" | "skipped" | "failed".
    """
    file_hash = _file_hash(data)
    if store.document_exists(file_hash):
        return {"status": "skipped", "reason": "already_ingested", "filename": uploaded_name}

    safe_name = Path(uploaded_name).name

    # Extract from a scratch copy first. A file that turns out to be unreadable
    # must not be left in data/documents/, where the eval harness would pick it
    # up on every run and re-fail on it.
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / safe_name
        staged.write_bytes(data)
        text = _extract_text(staged)
        if not text.strip():
            scanned = _is_scanned_pdf(staged)
            return {
                "status": "failed",
                "reason": "scanned_pdf_needs_ocr" if scanned else "no_text_extracted",
                "detail": (
                    "PDF taranmış görüntüden oluşuyor (gömülü yazı katmanı yok), metin "
                    "çıkarılamaz. Belgenin metin tabanlı sürümünü yükleyin ya da önce OCR uygulayın."
                    if scanned else
                    "Dosyadan hiç metin çıkarılamadı (boş ya da okunamayan içerik)."
                ),
                "filename": uploaded_name,
            }

    pieces = chunk_document(text)
    if not pieces:
        return {
            "status": "failed",
            "reason": "no_chunks",
            "detail": "Metin çıkarıldı ama anlamlı bir parçaya bölünemedi.",
            "filename": uploaded_name,
        }

    embeddings = foundry_client.embed([c.text for c in pieces])

    # Only now is the document known-good: keep the original so it can be
    # re-chunked later without asking the user to upload it again.
    (DOCUMENTS_DIR / safe_name).write_bytes(data)

    store.add_document(
        filename=safe_name,
        source_name=source_name or safe_name,
        file_hash=file_hash,
        chunks=[
            {"ordinal": c.ordinal, "section": c.section, "text": c.text, "embedding": emb}
            for c, emb in zip(pieces, embeddings)
        ],
    )
    retrieve.reset_cache()  # the corpus changed; drop the cached scoring index
    return {"status": "ingested", "filename": uploaded_name, "chunks": len(pieces)}
