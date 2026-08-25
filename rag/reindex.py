"""Re-ingest every document in data/documents with the current chunking rules.

Chunking is not a one-off decision — changing how documents are split changes
every stored embedding. This command rebuilds the index from the files already
on disk so a chunking change can be evaluated without re-uploading anything.

    python -m rag.reindex                              # boots Foundry Local
    python -m rag.reindex --attach http://127.0.0.1:PORT/v1   # use a running service

`--attach` skips the multi-minute model load by connecting to the service the
app already has running (take the port from `foundry status`).
"""
from __future__ import annotations

import argparse
import sys

from . import retrieve, store
from .console import ARROW, FAIL, OK, use_utf8_stdout
from .config import DOCUMENTS_DIR
from .ingest import ingest_file


def _clear() -> int:
    """Delete every document (chunks cascade). Returns how many were removed."""
    docs = store.list_documents()
    for doc in docs:
        store.delete_document(doc["id"])
    retrieve.reset_cache()
    return len(docs)


def reindex(client, verbose: bool = True) -> dict:
    """Wipe the index and re-ingest data/documents. Returns a summary dict."""
    store.init_db()
    removed = _clear()
    if verbose:
        print(f"[reindex] {removed} belge dizinden kaldırıldı.", flush=True)

    files = sorted(
        p for p in DOCUMENTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".pdf", ".txt", ".md")
    )
    ingested, chunks, failures = 0, 0, []
    for path in files:
        result = ingest_file(path.name, path.read_bytes(), client, source_name=path.name)
        if result["status"] == "ingested":
            ingested += 1
            chunks += result["chunks"]
            if verbose:
                print(f"  {OK} {path.name} {ARROW} {result['chunks']} parça", flush=True)
        else:
            failures.append(result)
            if verbose:
                print(f"  {FAIL} {path.name} {ARROW} {result.get('reason')}", flush=True)

    retrieve.reset_cache()
    return {"removed": removed, "ingested": ingested, "chunks": chunks, "failures": failures}


def main() -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attach", metavar="URL",
                        help="Çalışan Foundry Local servisine bağlan (…/v1)")
    args = parser.parse_args()

    from .foundry_client import FoundryClient
    client = FoundryClient.attach(args.attach) if args.attach else FoundryClient()

    summary = reindex(client)
    print(
        f"\n[reindex] {summary['ingested']} belge, {summary['chunks']} parça indekslendi."
        + (f" {len(summary['failures'])} belge işlenemedi." if summary["failures"] else "")
    )
    for failure in summary["failures"]:
        print(f"  - {failure['filename']}: {failure.get('detail', failure.get('reason'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
