"""Embedding generation with per-setup prefix application.

This is the one place in the application where text is turned into vectors,
and therefore the one place where Setups A-D differ materially. Everything
downstream (vector store, retrieval, RAG) is configuration-agnostic.

Two model properties are enforced rather than assumed, both of which appear on
the Task 127.4 adoption checklist:

* **Normalisation.** E5 is trained for cosine similarity, so vectors are L2
  normalised. With unit vectors, cosine similarity equals the dot product, and
  the inner-product space ChromaDB searches becomes equivalent to cosine.
* **Truncation.** Inputs longer than the model's maximum sequence length are
  silently truncated by the tokenizer. ``check_truncation`` reports this so the
  UI can warn rather than let it pass unnoticed.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from config import settings
from src.retrieval_config import SetupConfig, get_config

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model cannot be loaded or used."""


@dataclass(frozen=True)
class TruncationReport:
    text_preview: str
    token_count: int
    max_tokens: int

    @property
    def truncated(self) -> bool:
        return self.token_count > self.max_tokens

    @property
    def lost_tokens(self) -> int:
        return max(0, self.token_count - self.max_tokens)


def load_model(model_name: str | None = None):
    """Load and cache the SentenceTransformer model.

    Loading is expensive and thread-unsafe under Streamlit's rerun model, so
    the model is cached per name behind a lock.
    """
    name = model_name or settings.EMBEDDING_MODEL
    if name in _model_cache:
        return _model_cache[name]

    with _model_lock:
        if name in _model_cache:  # another thread won the race
            return _model_cache[name]
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise EmbeddingModelError(
                "sentence-transformers is not installed. Run "
                "`pip install -r requirements.txt`."
            ) from exc

        logger.info("Loading embedding model %s", name)
        try:
            model = SentenceTransformer(name)
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingModelError(
                f"Could not load embedding model {name!r}: {exc}. "
                "The first run downloads the model and needs internet access."
            ) from exc

        _model_cache[name] = model
        logger.info(
            "Loaded %s (dimension %s, max sequence %s)",
            name,
            model.get_sentence_embedding_dimension(),
            model.max_seq_length,
        )
        return model


def embedding_dimension(model_name: str | None = None) -> int:
    return int(load_model(model_name).get_sentence_embedding_dimension())


def max_sequence_length(model_name: str | None = None) -> int:
    return int(load_model(model_name).max_seq_length)


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------


def _encode(texts: Sequence[str], model_name: str | None, batch_size: int | None) -> np.ndarray:
    if not texts:
        return np.empty((0, embedding_dimension(model_name)), dtype=np.float32)

    model = load_model(model_name)
    try:
        vectors = model.encode(
            list(texts),
            batch_size=batch_size or settings.EMBED_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=settings.EMBEDDING_NORMALISE,
            show_progress_bar=False,
        )
    except Exception as exc:  # noqa: BLE001
        raise EmbeddingModelError(f"Embedding failed: {exc}") from exc
    return np.asarray(vectors, dtype=np.float32)


def embed_queries(
    queries: Sequence[str],
    setup: str | SetupConfig,
    *,
    model_name: str | None = None,
    batch_size: int | None = None,
) -> np.ndarray:
    """Embed queries with the setup's query-side prefix applied."""
    cfg = setup if isinstance(setup, SetupConfig) else get_config(setup)
    formatted = [cfg.format_query(q) for q in queries]
    return _encode(formatted, model_name, batch_size)


def embed_query(
    query: str, setup: str | SetupConfig, *, model_name: str | None = None
) -> np.ndarray:
    return embed_queries([query], setup, model_name=model_name)[0]


def embed_documents(
    texts: Sequence[str],
    setup: str | SetupConfig,
    *,
    titles: Sequence[str | None] | None = None,
    model_name: str | None = None,
    batch_size: int | None = None,
) -> np.ndarray:
    """Embed documents with the setup's document-side formatting applied.

    ``titles`` is required for Setup D, which prepends the paper title to the
    passage. Passing titles under other setups is harmless: they ignore it.
    """
    cfg = setup if isinstance(setup, SetupConfig) else get_config(setup)

    if titles is None:
        titles = [None] * len(texts)
    if len(titles) != len(texts):
        raise ValueError("titles must be the same length as texts.")

    if cfg.prepend_title and all(t is None for t in titles):
        logger.warning(
            "Setup %s prepends titles but none were supplied; "
            "document formatting will match Setup B instead.",
            cfg.setup,
        )

    formatted = [cfg.format_document(text, title) for text, title in zip(texts, titles)]
    return _encode(formatted, model_name, batch_size)


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between a vector (or batch) and a matrix of vectors."""
    a = np.atleast_2d(a).astype(np.float32)
    b = np.atleast_2d(b).astype(np.float32)

    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm[a_norm == 0] = 1.0
    b_norm[b_norm == 0] = 1.0

    sims = (a / a_norm) @ (b / b_norm).T
    return sims[0] if sims.shape[0] == 1 else sims


def is_normalised(vectors: np.ndarray, tolerance: float = 1e-3) -> bool:
    """Whether every vector has unit L2 norm, within tolerance."""
    norms = np.linalg.norm(np.atleast_2d(vectors), axis=1)
    return bool(np.all(np.abs(norms - 1.0) < tolerance))


# --------------------------------------------------------------------------
# Truncation
# --------------------------------------------------------------------------


def count_tokens(text: str, model_name: str | None = None) -> int:
    """Token count under the model's own tokenizer."""
    model = load_model(model_name)
    try:
        tokenizer = model.tokenizer
    except AttributeError:  # pragma: no cover - unusual model wrapper
        return len(text.split())
    return len(tokenizer.encode(text, add_special_tokens=True))


def check_truncation(text: str, model_name: str | None = None) -> TruncationReport:
    """Report whether a document would be truncated when embedded.

    Truncation is silent inside the tokenizer, so a long abstract can lose its
    final sentences without any error being raised. Surfacing it is item 2 on
    the Task 127.4 adoption checklist.
    """
    model = load_model(model_name)
    tokens = count_tokens(text, model_name)
    return TruncationReport(
        text_preview=text[:90],
        token_count=tokens,
        max_tokens=int(model.max_seq_length),
    )


def model_info(model_name: str | None = None) -> dict[str, object]:
    """Facts about the configured model, for the Model Configuration page."""
    from src import retrieval_config

    name = model_name or settings.EMBEDDING_MODEL
    model = load_model(name)
    return {
        "name": name,
        "dimension": int(model.get_sentence_embedding_dimension()),
        "max_seq_length": int(model.max_seq_length),
        "normalised": settings.EMBEDDING_NORMALISE,
        "similarity": settings.EMBEDDING_SIMILARITY,
        "prefix_aware": retrieval_config.is_prefix_aware_model(name),
        "limitation": retrieval_config.describe_limitations(name),
    }
