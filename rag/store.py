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

    We load all chunks into memory and score them in Python — fine for a corpus
    of this size. `rag.retrieve` caches the result behind `corpus_fingerprint()`
    so the JSON embeddings are parsed once per corpus state, not once per query.
    """
    with _connect() as conn:
        rows = conn.execute(
            "SELECT c.id, c.doc_id, c.ordinal, c.text, c.section, c.embedding, d.source_name "
            "FROM chunks c JOIN documents d ON c.doc_id = d.id "
            "ORDER BY c.doc_id, c.ordinal"
        ).fetchall()
    return [
        {
            "id": r["id"],
            "doc_id": r["doc_id"],
            "ordinal": r["ordinal"],
            "text": r["text"],
            "section": r["section"],
            "source_name": r["source_name"],
            "embedding": json.loads(r["embedding"]),
        }
        for r in rows
    ]


def corpus_fingerprint() -> tuple[int, int]:
    """(chunk count, max chunk id) — changes whenever the corpus does.

    Cheap enough to run per query, which is what makes the retrieval-side cache
    safe: ingesting or deleting a document invalidates it automatically.
    """
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
    return int(row[0]), int(row[1])


def get_document_chunks(doc_id: int, limit: int = 40) -> list[dict]:
    """Chunks of one document in reading order, without their embeddings.

    The embedding column is ~20 KB of JSON per row and the UI never shows it,
    so it is left out of this query rather than parsed and discarded.
    """
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, ordinal, section, text FROM chunks "
            "WHERE doc_id = ? ORDER BY ordinal LIMIT ?",
            (doc_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def count_document_chunks(doc_id: int) -> int:
    with _connect() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchone()[0])


def get_chunks_by_section(pattern: str, limit: int = 5) -> list[dict]:
    """Chunks whose section breadcrumb matches `pattern` (SQL LIKE, case-insensitive).

    Backs the agent's `madde_getir` tool: once the model knows it needs
    "MADDE 54", looking the article up by name beats hoping similarity finds it.
    """
    with _connect() as conn:
        rows = conn.execute(
            "SELECT c.id, c.text, c.section, d.source_name "
            "FROM chunks c JOIN documents d ON c.doc_id = d.id "
            "WHERE c.section LIKE ? COLLATE NOCASE "
            "ORDER BY c.doc_id, c.ordinal LIMIT ?",
            (f"%{pattern}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]
