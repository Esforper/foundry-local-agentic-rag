"""SQLite persistence layer: documents and their embedded chunks.

Two tables:
  documents  -> one row per uploaded file (metadata)
  chunks     -> many rows per document (text + embedding), CASCADE-deleted with the document
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from .config import DB_PATH


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")  # required for ON DELETE CASCADE
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the tables if they don't exist yet. Safe to call on every startup."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                filename    TEXT    NOT NULL,
                source_name TEXT    NOT NULL,
                file_hash   TEXT    NOT NULL UNIQUE,
                uploaded_at TEXT    NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id    INTEGER NOT NULL,
                ordinal   INTEGER NOT NULL,
                section   TEXT,
                text      TEXT    NOT NULL,
                embedding TEXT    NOT NULL,  -- JSON-serialized list[float]
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
            )
            """
        )


def document_exists(file_hash: str) -> bool:
    """True if a document with this content hash was already ingested (idempotency check)."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM documents WHERE file_hash = ?", (file_hash,)
        ).fetchone()
        return row is not None


def add_document(filename: str, source_name: str, file_hash: str, chunks: list[dict]) -> int:
    """Insert a document plus all its chunks in one transaction. Returns the new document id.

    Each item in `chunks` is a dict: {ordinal, section, text, embedding(list[float])}.
    """
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO documents (filename, source_name, file_hash, uploaded_at, chunk_count) "
            "VALUES (?, ?, ?, ?, ?)",
            (filename, source_name, file_hash, datetime.now(timezone.utc).isoformat(), len(chunks)),
        )
        doc_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO chunks (doc_id, ordinal, section, text, embedding) VALUES (?, ?, ?, ?, ?)",
            [
                (doc_id, c["ordinal"], c.get("section"), c["text"], json.dumps(c["embedding"]))
                for c in chunks
            ],
        )
        return doc_id


def list_documents() -> list[dict]:
    """Return metadata for all documents, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, filename, source_name, uploaded_at, chunk_count "
            "FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def delete_document(doc_id: int) -> None:
    """Delete a document; its chunks are removed automatically (CASCADE)."""
    with _connect() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def get_all_chunks() -> list[dict]:
    """Return every chunk with its parsed embedding and source document name.

    For the MVP we load all chunks into memory and compute similarity in Python.
    This is fine for a small document set; Phase 2 swaps in a real vector index.
    """
    with _connect() as conn:
        rows = conn.execute(
            "SELECT c.id, c.text, c.section, c.embedding, d.source_name "
            "FROM chunks c JOIN documents d ON c.doc_id = d.id"
        ).fetchall()
    return [
        {
            "id": r["id"],
            "text": r["text"],
            "section": r["section"],
            "source_name": r["source_name"],
            "embedding": json.loads(r["embedding"]),
        }
        for r in rows
    ]
