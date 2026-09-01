"""Central configuration for the school-regulations RAG assistant.

Everything tweakable lives here so the rest of the code stays clean.

A note on what actually costs time
----------------------------------
Measured on this project's reference machine (i5-10300H, CPU-only inference,
qwen3-4b) a single answer took 227s — of which **203s was prefill**, i.e. the
model reading the prompt, and only 25s was writing the answer. Prefill ran at
roughly 19 characters/second.

That one number drives most of the settings below. Shortening the *answer* buys
almost nothing; shortening the **context** buys almost everything. So the knobs
that matter here are `MAX_CONTEXT_CHARS` and `TOP_K`, not `MAX_OUTPUT_TOKENS` —
and the graph is built to avoid re-sending context it has already paid for
(see `rag/verify.py`, which grades an answer without a second model pass).
"""
from pathlib import Path
import os

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"  # original uploaded files are kept here
DB_PATH = DATA_DIR / "rag.db"           # single-file SQLite database

APP_NAME = "disiplin_rag_asistani"

# Attach to an ALREADY-RUNNING Foundry Local service instead of booting one.
# Booting is not just slow, it can be *unboundedly* slow: the SDK's first call
# downloads and registers every execution provider it can use (a CUDA EP download
# on this machine), which is minutes of progress bar before the app draws a
# single answer. When `foundry status` already says Ready, point this at the URL
# it prints and the app connects in under a second:
#     $env:FOUNDRY_BASE_URL="http://127.0.0.1:55544/v1"
FOUNDRY_BASE_URL = os.environ.get("FOUNDRY_BASE_URL", "").strip()

# --- Performance profile --------------------------------------------------
# "fast"     : small model + tight context. Answers in tens of seconds on CPU.
# "balanced" : the larger model on the *small* model's context budget.
# "quality"  : larger model + more context. Best answers, several minutes on CPU.
# Override without editing this file:  set RAG_PROFILE=balanced
#
# All three share one embedding model, so switching profiles never invalidates
# the index — no re-ingest, no reindex.
PROFILE = os.environ.get("RAG_PROFILE", "fast").strip().lower()

_PROFILES = {
    # Context size is the main latency knob, since prefill dominates. It was
    # briefly cut to 2 passages after a 1.7B model collapsed into a loop on a
    # 3-passage context — but the third passage in that measurement was a blank
    # annex form, and a passage of repeated "İmza : / Tarih :" pairs is a worked
    # example of repetition sitting in the model's context. Those are filtered at
    # ingest now (`chunking.is_boilerplate`), so the reason for cutting to 2 is
    # gone, and 2 measurably hurt recall: "hangi disiplin cezaları verilebilir"
    # stopped reaching MADDE 54's penalty list and the assistant refused a
    # question it could answer.
    "fast": {
        "chat_model": "qwen3-1.7b",
        "top_k": 3,
        "max_context_chars": 1800,
        # 220, not 400, and this is the single most effective setting in the
        # file. A repetition loop needs *room*: at 400 tokens the model has
        # space for eight repetitions and fills it, and the loop becomes the
        # whole answer. Measured over the same eight questions:
        #
        #   400 tokens + "en fazla 5 cümle" -> 3/8 doğru, 4 çöküş, 43 sn
        #   220 tokens + "en fazla 3 cümle" -> 6/8 doğru, 1 çöküş, 24 sn
        #
        # Cutting the *context* as well (1100 chars) was faster still but only
        # 4/8 — the evidence goes with it. So: short answer, full context.
        "max_output_tokens": 220,
    },
    # The two measured facts about this machine point in opposite directions:
    # prefill dominates latency, so a big context is expensive — but qwen3-1.7b
    # is the component that actually fails, collapsing into a repeated phrase or
    # a duplicated block on 2 of 5 answerable eval questions. This profile pays
    # for the model and not for the context: qwen3-4b on the fast profile's
    # 1800-character budget, which is ~45% less prefill than `quality` asks for.
    "balanced": {
        "chat_model": "qwen3-4b",
        "top_k": 3,
        "max_context_chars": 1800,
        "max_output_tokens": 400,
    },
    "quality": {
        "chat_model": "qwen3-4b",
        "top_k": 4,
        "max_context_chars": 3200,
        "max_output_tokens": 600,
    },
}
_ACTIVE = _PROFILES.get(PROFILE, _PROFILES["fast"])

# --- Foundry Local models ---
# Run `foundry model list` (terminal) or `python -m rag.list_models` to see the
# exact aliases available on your machine, then adjust these if needed.
CHAT_MODEL_ALIAS = _ACTIVE["chat_model"]
EMBED_MODEL_ALIAS = "qwen3-embedding-0.6b"  # multilingual embeddings (handles Turkish)

# --- Chunking -------------------------------------------------------------
# Chunks are cut on the document's own structure (BÖLÜM → MADDE → a/b items),
# see rag/chunking.py; these are the size bounds that structure is packed into.
CHUNK_SIZE = 900      # hard ceiling per chunk, in characters
CHUNK_OVERLAP = 120   # characters carried over when one section must be split

#: Chunks embedded per request. Batching keeps a long document's ingestion
#: observable and stops one timeout from discarding the whole file's work.
EMBED_BATCH_SIZE = 16

# --- Retrieval ------------------------------------------------------------
TOP_K = _ACTIVE["top_k"]          # number of chunks fed to the model as context
LEXICAL_STEM_LEN = 6              # Turkish suffix-stripping: keep this many chars
RRF_K = 60                        # Reciprocal Rank Fusion constant (standard value)

# Minimum cosine similarity of the best chunk for the context to count as
# "relevant". Below this the assistant refuses instead of answering from weakly
# related text — stops out-of-domain questions being answered from noise.
# Tuned from eval data: out-of-domain top-sim ~0.26-0.32, real answers >=0.43.
MIN_RELEVANCE = 0.40  # set to 0.0 to disable the relevance gate

# Hard ceiling on the characters of retrieved text sent to the model. This is
# the single biggest latency lever on CPU — see the module docstring.
MAX_CONTEXT_CHARS = _ACTIVE["max_context_chars"]

# --- Generation -----------------------------------------------------------
# Decoding must stay clear of greedy. Qwen3's own guidance says so, and this
# project reproduced why. Measured on the same question and context, counting
# the most-repeated 5-gram in the answer:
#
#   temperature 0.1                     -> repeated 34x   (degenerate loop)
#   temperature 0.1 + frequency_penalty -> empty answer
#   temperature 0.3 + presence_penalty  -> repeated 21x
#   temperature 0.4, top_p 0.9          -> repeated 2x    (healthy)
#
# The loop is the dangerous failure, not an obvious one: every word in it comes
# from the retrieved context, so a grounding check scores it as flawless while
# the answer says nothing. Sampling is what fixes it.
TEMPERATURE = 0.4
TOP_P = 0.9
# Deliberately 0. `frequency_penalty` is the textbook fix for a repetition loop,
# but on this Foundry Local build (0.10.2) it returns an *empty* completion —
# the loop stops and so does the answer. Leave at 0 unless a later runtime
# handles it; `rag.verify` catches loops instead.
FREQUENCY_PENALTY = 0.0
# Used only to retry a collapsed generation. Only slightly above the default:
# the retry's real lever is the shorter context, not the temperature. Measured
# on the question that reproduces the collapse, one passage of context gave a
# clean answer 2/2 times at 0.4 but only 1/2 at 0.7 — pushing the temperature
# further makes the retry *worse*, not better.
REPAIR_TEMPERATURE = 0.45
# On the small model decoding is no longer negligible next to prefill
# (measured: ~6 tokens/s vs ~63 characters/s), so the answer budget is part of
# the profile rather than a single global number.
MAX_OUTPUT_TOKENS = _ACTIVE["max_output_tokens"]
# Qwen3 ships with a "thinking" mode that emits long English chain-of-thought
# before the answer. For grounded Turkish Q&A it wastes tokens/latency and can
# get truncated before the real answer appears, so we disable it by default
# (appends Qwen's "/no_think" hint and strips any <think>...</think> block).
# Set to False to see the model's reasoning.
DISABLE_THINKING = True

# --- Agent graph ----------------------------------------------------------
# The graph (rag/graph/agent.py) spends model calls in exactly two places: one
# short turn to pick a tool, and one full turn to write the answer.

# Each extra tool round re-sends the whole conversation, so on CPU the round
# count is a latency multiplier, not a quality dial. Two is enough for "search,
# and if that found nothing, search once more in different words".
MAX_TOOL_ROUNDS = 2
TOOL_RESULT_CHARS = 700   # per-tool-call budget for text handed back to the model

# The tool-selection turn only has to emit a function call. When the model
# ignores its tools and starts writing prose instead, this is what stops it
# burning a full answer's worth of decoding time before the graph notices —
# and that is not the rare case: measured on the CPU build, a question the
# model failed to route spent 61 seconds writing prose up to this cap before
# the graph fell back to search. A real call is well under 60 tokens
# (`belge_ara` plus a query), so the budget is set just above that.
TOOL_TURN_MAX_TOKENS = 128

# Budget for the optional LLM grounding check (rag/verify.verify_with_model).
# The shipped default is the lexical check, which costs nothing.
VERIFIER_MAX_TOKENS = 160

# Make sure the data directories exist on import.
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
