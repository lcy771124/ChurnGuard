"""Centralised configuration for the ChurnGuard RAG system."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
    override=False
)


# ---------------------------------------------------------
# Knowledge base configuration
# ---------------------------------------------------------

DOCUMENTS_DIR = PROJECT_ROOT / "documents"

CHUNK_FILE = (
    DOCUMENTS_DIR
    / "chunks"
    / "knowledge_chunks.json"
)

VECTOR_STORE_DIR = (
    PROJECT_ROOT
    / "data"
    / "vector_store"
)

EMBEDDING_CACHE_DIR = (
    PROJECT_ROOT
    / "data"
    / "embedding_cache"
)


# ---------------------------------------------------------
# Embedding configuration
# ---------------------------------------------------------

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

EMBEDDING_DIMENSION = 384

EMBEDDING_THREADS = 4

COLLECTION_NAME = "churnguard_knowledge"


# ---------------------------------------------------------
# Retrieval configuration
# ---------------------------------------------------------

TOP_K = int(
    os.getenv("RAG_TOP_K", "3")
)

LOW_CONFIDENCE_THRESHOLD = float(
    os.getenv(
        "RAG_LOW_CONFIDENCE_THRESHOLD",
        "0.60"
    )
)

HIGH_CONFIDENCE_THRESHOLD = float(
    os.getenv(
        "RAG_HIGH_CONFIDENCE_THRESHOLD",
        "0.70"
    )
)


# ---------------------------------------------------------
# Hosted language model configuration
# ---------------------------------------------------------

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "groq"
)

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    ""
).strip()

GROQ_API_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

GROQ_FALLBACK_MODEL = os.getenv(
    "GROQ_FALLBACK_MODEL",
    "openai/gpt-oss-20b"
)

LLM_TEMPERATURE = float(
    os.getenv("LLM_TEMPERATURE", "0.2")
)

LLM_MAX_TOKENS = int(
    os.getenv("LLM_MAX_TOKENS", "1024")
)

LLM_TIMEOUT_SECONDS = float(
    os.getenv("LLM_TIMEOUT_SECONDS", "60")
)


# ---------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------

if TOP_K < 1:
    raise ValueError(
        "RAG_TOP_K must be at least 1."
    )

if not (
    0.0 <= LOW_CONFIDENCE_THRESHOLD
    < HIGH_CONFIDENCE_THRESHOLD <= 1.0
):
    raise ValueError(
        "Invalid retrieval confidence thresholds."
    )

if not 0.0 <= LLM_TEMPERATURE <= 2.0:
    raise ValueError(
        "Invalid language model temperature."
    )

if LLM_MAX_TOKENS <= 0:
    raise ValueError(
        "LLM_MAX_TOKENS must be positive."
    )

if LLM_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "LLM timeout must be positive."
    )
