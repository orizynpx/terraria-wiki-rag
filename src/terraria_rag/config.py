"""Single source of truth for paths, models, limits, and retrieval settings.

Values that change between runs live here so notebooks never hardcode them.
Everything is import-safe on CPU (no torch / transformers imports).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Colab Drive project layout (override env vars for local runs/tests):
#   <DRIVE_ROOT>/data/raw/<ZIM_FILENAME>
#   <DRIVE_ROOT>/data/processed/   chunks.parquet, aliases.parquet,
#                                  parse_manifest.json, lancedb.tar.gz,
#                                  index_manifest.json
#   <DRIVE_ROOT>/runs/<run_id>/    eval_results.json, retrieval_debug.json, ...
# The Drive `notebooks/` folder is intentionally unused; notebook code lives in Git.
DRIVE_ROOT = Path(
    os.environ.get(
        "TERRARIA_RAG_DRIVE", "/content/drive/MyDrive/RAG/terraria-wiki-rag"
    )
)
DRIVE_DATA_DIR = DRIVE_ROOT / "data"
DRIVE_RAW_DIR = DRIVE_DATA_DIR / "raw"
DRIVE_PROCESSED_DIR = DRIVE_DATA_DIR / "processed"
DRIVE_RUNS_DIR = DRIVE_ROOT / "runs"

# Ephemeral, fast local workspace on Colab (never the source of truth).
LOCAL_DATA_DIR = Path(os.environ.get("TERRARIA_RAG_DATA", "/content/data"))
LOCAL_PROCESSED_DIR = LOCAL_DATA_DIR / "processed"

ZIM_FILENAME = "terraria.wiki.gg_en_all_full_2026-10.zim"


def _default_zim_path() -> Path:
    explicit = os.environ.get("TERRARIA_RAG_ZIM")
    if explicit:
        return Path(explicit)
    candidates = (
        DRIVE_RAW_DIR / ZIM_FILENAME,
        PROJECT_ROOT / "data" / "raw" / ZIM_FILENAME,
        PROJECT_ROOT / ZIM_FILENAME,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


ZIM_PATH = _default_zim_path()
ZIM_SNAPSHOT = "2026-10-23"  # dc:issued from the Kiwix catalog entry
ZIM_URL = (
    "https://lb.download.kiwix.org/zim/other/terraria.wiki.gg_en_all_full_2026-10.zim"
)

CHUNKS_FILENAME = "chunks.parquet"
ALIASES_FILENAME = "aliases.parquet"
PARSE_MANIFEST_FILENAME = "parse_manifest.json"
LANCEDB_DIRNAME = "lancedb"
LANCEDB_TABLE_NAME = "chunks"
LANCEDB_ARCHIVE_FILENAME = "lancedb.tar.gz"
INDEX_MANIFEST_FILENAME = "index_manifest.json"
VECTORS_FILENAME = "chunk_vectors.npy"
EMBED_PROGRESS_FILENAME = "embedding_progress.json"
RAGAS_ROWS_FILENAME = "ragas_rows.jsonl"
RAGAS_EXTRA_ROWS_FILENAME = "ragas_extra_rows.jsonl"

EVAL_RESULTS_FILENAME = "eval_results.json"
RETRIEVAL_DEBUG_FILENAME = "retrieval_debug.json"
RAGAS_SCORES_FILENAME = "ragas_scores.csv"
RAGAS_EXTRA_SCORES_FILENAME = "ragas_extra_scores.csv"
RUN_INDEX_FILENAME = "index.csv"
RUN_CONFIG_FILENAME = "config.json"

DRIVE_CHUNKS_PATH = DRIVE_PROCESSED_DIR / CHUNKS_FILENAME
DRIVE_ALIASES_PATH = DRIVE_PROCESSED_DIR / ALIASES_FILENAME
DRIVE_PARSE_MANIFEST_PATH = DRIVE_PROCESSED_DIR / PARSE_MANIFEST_FILENAME
DRIVE_LANCEDB_ARCHIVE_PATH = DRIVE_PROCESSED_DIR / LANCEDB_ARCHIVE_FILENAME
DRIVE_INDEX_MANIFEST_PATH = DRIVE_PROCESSED_DIR / INDEX_MANIFEST_FILENAME

DRIVE_VECTORS_PATH = DRIVE_PROCESSED_DIR / VECTORS_FILENAME
DRIVE_EMBED_PROGRESS_PATH = DRIVE_PROCESSED_DIR / EMBED_PROGRESS_FILENAME

# Read-only artifact source (Colab: same Drive processed dir; Kaggle: optional
# mounted input dataset with cached parse/index/embedding artifacts).
ARTIFACT_SOURCE_DIR = Path(
    os.environ.get("TERRARIA_RAG_ARTIFACT_SOURCE", str(DRIVE_PROCESSED_DIR))
)
SOURCE_CHUNKS_PATH = ARTIFACT_SOURCE_DIR / CHUNKS_FILENAME
SOURCE_ALIASES_PATH = ARTIFACT_SOURCE_DIR / ALIASES_FILENAME
SOURCE_PARSE_MANIFEST_PATH = ARTIFACT_SOURCE_DIR / PARSE_MANIFEST_FILENAME
SOURCE_VECTORS_PATH = ARTIFACT_SOURCE_DIR / VECTORS_FILENAME
SOURCE_EMBED_PROGRESS_PATH = ARTIFACT_SOURCE_DIR / EMBED_PROGRESS_FILENAME
SOURCE_LANCEDB_ARCHIVE_PATH = ARTIFACT_SOURCE_DIR / LANCEDB_ARCHIVE_FILENAME
SOURCE_INDEX_MANIFEST_PATH = ARTIFACT_SOURCE_DIR / INDEX_MANIFEST_FILENAME
LOCAL_VECTORS_PATH = LOCAL_PROCESSED_DIR / VECTORS_FILENAME
LOCAL_EMBED_PROGRESS_PATH = LOCAL_PROCESSED_DIR / EMBED_PROGRESS_FILENAME

LOCAL_CHUNKS_PATH = LOCAL_PROCESSED_DIR / CHUNKS_FILENAME
LOCAL_ALIASES_PATH = LOCAL_PROCESSED_DIR / ALIASES_FILENAME
LOCAL_LANCEDB_DIR = LOCAL_PROCESSED_DIR / LANCEDB_DIRNAME
LOCAL_LANCEDB_ARCHIVE_PATH = LOCAL_PROCESSED_DIR / LANCEDB_ARCHIVE_FILENAME
LOCAL_INDEX_MANIFEST_PATH = LOCAL_PROCESSED_DIR / INDEX_MANIFEST_FILENAME

# Kept as a convenient alias for code that only needs the parquet handoff path.
CHUNKS_PATH = DRIVE_CHUNKS_PATH

# ---------------------------------------------------------------------------
# Corpus scope
# ---------------------------------------------------------------------------

# Mainspace + Guide: only. Everything else in the ZIM is dropped.
NAMESPACE_ALLOWLIST = ("Guide",)  # prefix before ":" that is kept besides mainspace
NAMESPACE_DENYLIST = (
    "File",
    "Category",
    "Template",
    "User",
    "User talk",
    "Talk",
    "Special",
    "MediaWiki",
    "Help",
    "Module",
    "Legacy",  # Old-gen / 3DS content; out of scope for Desktop-priority corpus
)

# Section headings dropped wholesale (compared case-insensitively).
EXCLUDED_SECTIONS = frozenset(
    {
        "see also",
        "trivia",
        "references",
        "quotes",
        "gallery",
        "history",
        "external links",
        "navigation",
        "footnotes",
        "notes and references",
    }
)

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkingConfig:
    min_tokens: int = 500
    max_tokens: int = 800
    table_max_tokens: int = 1000
    # Sections whose body is shorter than this are folded into a neighbour.
    stub_section_tokens: int = 100
    header_template: str = "[Page: {page_title} | Section: {section_title}]"
    list_separator: str = " • "
    field_separator: str = ": "


CHUNKING = ChunkingConfig()

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalConfig:
    # Retrieve a deep candidate pool from each branch so recall@20 is measurable
    # and the reranker has enough candidates to reorder.
    dense_top_k: int = 50
    lexical_top_k: int = 50
    rrf_k: int = 60
    rerank_candidates: int = 30
    # Keep the strongest hybrid hits anchored ahead of reranker drift; the
    # reranker fills the remaining context slots.
    preserve_fused_top_n: int = 2
    max_chunks_per_page: int = 2
    max_context_chunks: int = 5
    max_context_tokens: int = 4000


RETRIEVAL = RetrievalConfig()

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
# Pin the Hugging Face revision the index was built with; see index_manifest.json.
EMBEDDING_MODEL_REVISION = "main"
EMBEDDING_DIM = 1024
# Chunk bodies are <= 1000 tokens (tables) plus the short header; cap the
# encoder sequence length so batches stay within T4 memory.
EMBEDDING_MAX_LENGTH = 1024
EMBEDDING_BATCH_SIZE = 16

# Query-side instruction for Qwen3-Embedding. Keep identical across runs.
QUERY_INSTRUCTION = (
    "Given a question about Terraria, retrieve wiki passages that answer it"
)

RERANKER_MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
RERANKER_INSTRUCTION = (
    "Given a question about Terraria, judge whether the passage contains "
    "the information needed to answer the question"
)
RERANKER_BATCH_SIZE = 8
RERANKER_MAX_LENGTH = 2048

LLM_REPO = "unsloth/Qwen3.5-9B-GGUF"
LLM_GGUF_FILENAME = "Qwen3.5-9B-Q4_K_M.gguf"
LLM_CTX_SIZE = 8192
LLM_TEMPERATURE = 0.0
LLM_TOP_P = 0.9
LLM_MAX_TOKENS = 1024

JUDGE_MODEL = "gemini-3.5-flash-lite"
JUDGE_EMBEDDING_MODEL = "gemini-embedding-001"

# Colab/Kaggle secret names checked for the Gemini API key(s), in order.
# ``GEMINI_API_KEY`` is the single-key legacy name; ``GEMINI_API_KEY_1..5``
# let one run rotate across separate Google Cloud projects.
GOOGLE_API_KEY_SECRET = "GEMINI_API_KEY"
GOOGLE_API_KEY_SECRET_NAMES = (
    "GEMINI_API_KEY",
    "GEMINI_API_KEY_1",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
    "GEMINI_API_KEY_4",
    "GEMINI_API_KEY_5",
    "GOOGLE_API_KEY",
)

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    recall_at_k: int = 20
    run_config_max_workers: int = 2
    run_config_timeout_s: int = 180
    # Google AI Studio free tier enforces tight per-minute and per-day limits.
    ragas_concurrency: int = 1
    ragas_min_interval_seconds: float = 5.0
    ragas_retry_delay_seconds: float = 30.0
    ragas_max_retries: int = 3


EVAL = EvalConfig()
