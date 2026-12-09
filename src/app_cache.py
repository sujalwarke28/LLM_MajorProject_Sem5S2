"""Streamlit-aware caching for expensive resources.

Model loading and index reads happen on every rerun unless cached. Caching
lives here rather than in the engine modules so that ``src`` stays importable
and testable without a Streamlit runtime.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import streamlit as st

from config import settings
from src import embedding_engine as ee
from src import indexing_pipeline as pipeline
from src import retrieval_engine as rengine
from src import vector_store as vs

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def warm_embedding_model(model_name: str) -> dict[str, Any]:
    """Load the embedding model once per session and report its properties."""
    return ee.model_info(model_name)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_corpus_token_counts(model_name: str) -> dict[str, Any]:
    """Measure the evaluation corpus with the embedding model's own tokenizer.

    The Cost Calculator reports the problem statement's 280,000-document
    estimate and this local measurement side by side, and neither may be
    derived from the other: this one counts the actual tokens of the actual
    abstracts, in the exact strings each setup embeds.
    """
    from src import corpus_spec, retrieval_config

    per_setup: dict[str, int] = {}
    for config in retrieval_config.all_configs():
        per_setup[config.setup] = sum(
            ee.count_tokens(
                config.format_document(doc.abstract, title=doc.title), model_name
            )
            for doc in corpus_spec.DOCUMENTS
        )
    n_docs = len(corpus_spec.DOCUMENTS)
    return {
        "model": model_name,
        "n_documents": n_docs,
        "tokens_by_setup": per_setup,
        "mean_tokens_by_setup": {
            name: round(total / n_docs, 1) for name, total in per_setup.items()
        },
    }


@st.cache_resource(show_spinner=False)
def warm_reranker(model_name: str) -> bool:
    from src import reranking_engine

    return reranking_engine.is_available(model_name)


def ensure_model_ready() -> dict[str, Any] | None:
    """Load the embedding model, showing a spinner on first use.

    Returns model info, or ``None`` when the model could not be loaded — in
    which case an error has already been displayed.
    """
    try:
        with st.spinner("Loading the embedding model (first run downloads it)...", show_time=True):
            return warm_embedding_model(settings.EMBEDDING_MODEL)
    except ee.EmbeddingModelError as exc:
        st.error(
            f"The embedding model could not be loaded.\n\n{exc}\n\n"
            "See SETUP.md for troubleshooting.",
            icon=":material/error:",
        )
        return None


@st.cache_data(ttl=300, show_spinner=False)
def cached_registry() -> dict[str, dict]:
    return {k: v.to_dict() for k, v in pipeline.load_registry().items()}


@st.cache_data(ttl=120, show_spinner=False)
def cached_index_health() -> dict[str, Any]:
    return pipeline.index_health()


@st.cache_data(ttl=600, show_spinner=False)
def cached_ground_truth() -> dict[str, Any]:
    """The hand-authored relevance judgements, or an empty structure."""
    if not settings.GROUND_TRUTH_PATH.exists():
        return {"queries": [], "n_queries": 0, "corpus_statistics": {}}
    try:
        return json.loads(settings.GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read relevance judgements: %s", exc)
        return {"queries": [], "n_queries": 0, "corpus_statistics": {}}


@st.cache_data(ttl=600, show_spinner=False)
def cached_document_lengths() -> dict[str, int]:
    """Document id -> abstract word count, read from the index."""
    return {
        record.doc_id: record.abstract_word_count
        for record in vs.fetch_all("D", vs.ABSTRACT_LEVEL)
    }


def index_is_empty() -> bool:
    health = cached_index_health()
    return int(health.get("stored", 0)) == 0


def require_index() -> bool:
    """Show a build prompt when nothing is indexed. Returns readiness."""
    if not index_is_empty():
        return True
    st.warning(
        "No documents are indexed yet. Build the index from the **Knowledge Base** "
        "page, or run `python scripts/build_index.py` from the project directory.",
        icon=":material/database:",
    )
    return False


def invalidate_index_caches() -> None:
    """Clear cached index state after indexing or deletion."""
    cached_registry.clear()
    cached_index_health.clear()
    cached_document_lengths.clear()


def run_search(
    query: str,
    setup: str,
    top_k: int,
    level: str,
    topic: str | None,
    rerank: bool = False,
) -> rengine.SearchResponse:
    """Execute a search. Not cached: results depend on live index state."""
    return rengine.search(
        query, setup, top_k=top_k, level=level, topic=topic, rerank=rerank
    )
