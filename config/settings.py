"""Central configuration for AgriSearch Intelligence.

Everything environment-dependent is read from environment variables (see
``.env.example``). Nothing in this module contains credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
CORPUS_META_DIR: Final[Path] = DATA_DIR / "_corpus"
UPLOAD_DIR: Final[Path] = DATA_DIR / "uploads"
VECTOR_DB_DIR: Final[Path] = Path(
    os.getenv("AGRISEARCH_VECTOR_DB", str(PROJECT_ROOT / "vector_db"))
)
ASSETS_DIR: Final[Path] = PROJECT_ROOT / "assets"
LOG_DIR: Final[Path] = PROJECT_ROOT / "logs"

GROUND_TRUTH_PATH: Final[Path] = CORPUS_META_DIR / "relevance_judgements.json"
CORPUS_MANIFEST_PATH: Final[Path] = CORPUS_META_DIR / "corpus_manifest.json"

for _d in (UPLOAD_DIR, VECTOR_DB_DIR, CORPUS_META_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Topics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    folder: str
    colour: str


TOPICS: Final[tuple[Topic, ...]] = (
    Topic("soil_salinity", "Soil Salinity & Agriculture", "soil_salinity", "#2563EB"),
    Topic("drought_resistance", "Drought-Resistant Crops", "drought_resistance", "#7C3AED"),
    Topic("irrigation", "Sustainable Irrigation", "irrigation", "#0891B2"),
    Topic("crop_productivity", "Crop Productivity", "crop_productivity", "#059669"),
    Topic("pest_resistance", "Pest-Resistant Varieties", "pest_resistance", "#D97706"),
)

TOPIC_BY_KEY: Final[dict[str, Topic]] = {t.key: t for t in TOPICS}


def topic_label(key: str) -> str:
    topic = TOPIC_BY_KEY.get(key)
    return topic.label if topic else key.replace("_", " ").title()


# --------------------------------------------------------------------------
# Embedding model
# --------------------------------------------------------------------------
# The problem statement specifies a model whose card mandates the literal
# prefixes "query: " and "passage: ". That is the E5 family. We therefore pin
# an E5 model rather than a generic sentence-transformer, so that the A/B/C/D
# prefix experiment exercises the model's *real* trained input format instead
# of an invented convention.

EMBEDDING_MODEL: Final[str] = os.getenv("AGRISEARCH_EMBEDDING_MODEL", "intfloat/e5-base-v2")
EMBEDDING_DIM_HINT: Final[int] = 768
EMBEDDING_MAX_TOKENS: Final[int] = 512
EMBEDDING_NORMALISE: Final[bool] = True
EMBEDDING_SIMILARITY: Final[str] = "cosine"

RERANKER_MODEL: Final[str] = os.getenv(
    "AGRISEARCH_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

EMBED_BATCH_SIZE: Final[int] = int(os.getenv("AGRISEARCH_EMBED_BATCH", "16"))


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

CHUNK_TARGET_WORDS: Final[int] = int(os.getenv("AGRISEARCH_CHUNK_WORDS", "180"))
CHUNK_OVERLAP_WORDS: Final[int] = int(os.getenv("AGRISEARCH_CHUNK_OVERLAP", "40"))
CHUNK_MIN_WORDS: Final[int] = 25


# --------------------------------------------------------------------------
# Vector store collections
# --------------------------------------------------------------------------
# Two granularities, deliberately:
#
#   abstract-level -> mirrors the problem statement, whose retrieval unit is a
#                     150-300 word abstract. Drives Experiment Lab + Length
#                     Bias Analysis.
#   chunk-level    -> drives the Research Copilot RAG pipeline, where passage
#                     level grounding and citation need finer granularity.
#
# Each prefix configuration needs its own document-side vectors (A, C and the
# B/D pair differ in document input text), which is exactly why Task 127.2(b)
# answers "yes, re-embedding is required".

ABSTRACT_COLLECTION_PREFIX: Final[str] = "agri_abstracts"
CHUNK_COLLECTION_PREFIX: Final[str] = "agri_chunks"


def abstract_collection(setup: str) -> str:
    return f"{ABSTRACT_COLLECTION_PREFIX}_{setup.lower()}"


def chunk_collection(setup: str) -> str:
    return f"{CHUNK_COLLECTION_PREFIX}_{setup.lower()}"


# --------------------------------------------------------------------------
# Retrieval defaults
# --------------------------------------------------------------------------

DEFAULT_TOP_K: Final[int] = 5
MAX_TOP_K: Final[int] = 15
DEFAULT_SETUP: Final[str] = "D"
RERANK_CANDIDATE_MULTIPLIER: Final[int] = 4

# The problem statement characterises user queries as 3-6 words.
SHORT_QUERY_MAX_WORDS: Final[int] = 6


# --------------------------------------------------------------------------
# LLM provider (provider-independent; credentials via env only)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMSettings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "none").strip().lower())
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "").strip())
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "").strip())
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "900")))
    timeout: int = field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT", "90")))

    @property
    def configured(self) -> bool:
        """True when enough configuration exists to attempt a real call."""
        if self.provider in ("", "none"):
            return False
        if self.provider == "ollama":
            return bool(self.model)
        return bool(self.api_key and self.model)


def llm_settings() -> LLMSettings:
    """Read LLM settings fresh, so a .env edit is picked up on rerun."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return LLMSettings()


# --------------------------------------------------------------------------
# UI theme tokens
# --------------------------------------------------------------------------


class Theme:
    NAVY = "#0F172A"
    NAVY_SOFT = "#1E293B"
    SURFACE = "#FFFFFF"
    CANVAS = "#F6F8FB"
    BORDER = "#E2E8F0"
    TEXT = "#0F172A"
    TEXT_MUTED = "#64748B"
    BLUE = "#2563EB"
    VIOLET = "#7C3AED"
    GREEN = "#059669"
    AMBER = "#D97706"
    RED = "#DC2626"
    PLOT_FONT = "Inter, -apple-system, Segoe UI, sans-serif"


APP_NAME: Final[str] = "AgriSearch Intelligence"
APP_TAGLINE: Final[str] = "Agricultural Research Discovery, Retrieval & Conversational Analysis"
PROBLEM_STATEMENT_ID: Final[str] = "127"
