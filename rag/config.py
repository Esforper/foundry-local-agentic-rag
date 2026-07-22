"""Central configuration for the disciplinary-process RAG assistant.

Everything tweakable lives here so the rest of the code stays clean.
"""
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"  # original uploaded files are kept here
DB_PATH = DATA_DIR / "rag.db"           # single-file SQLite database

# --- Foundry Local models ---
# Run `foundry model list` (terminal) or `python -m rag.list_models` to see the
# exact aliases available on your machine, then adjust these if needed.
CHAT_MODEL_ALIAS = "qwen2.5-7b-instruct"    # good Turkish quality; if too slow: "qwen2.5-1.5b" or "phi-4-mini"
EMBED_MODEL_ALIAS = "qwen3-embedding-0.6b"  # multilingual embeddings (handles Turkish)
APP_NAME = "disiplin_rag_asistani"

# --- Chunking (character-based, simple and predictable) ---
CHUNK_SIZE = 900      # ~1-3 paragraphs per chunk
CHUNK_OVERLAP = 150   # characters carried over between consecutive chunks

# --- Retrieval ---
TOP_K = 4             # number of chunks fed to the model as context

# --- Generation ---
TEMPERATURE = 0.1     # low -> factual, grounded, less "creative"
MAX_OUTPUT_TOKENS = 600

# Make sure the data directories exist on import.
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
