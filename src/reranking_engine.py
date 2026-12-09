"""Cross-encoder reranking — the second length-bias remedy (Task 127.3c).

Why reranking reduces length bias
---------------------------------
Bi-encoder retrieval compresses a whole passage into one fixed-size vector
before it ever sees the query. A long passage covering many subtopics produces
a vector that is a blend of all of them, which can sit moderately close to a
great many short queries without being especially relevant to any one of them.

A cross-encoder scores the query and the passage *together* in a single
forward pass, so it can judge whether this specific passage answers this
specific query rather than whether their summaries are near each other. Length
stops being a proxy for breadth-of-match: a focused short passage that
directly answers the query can outscore a long one that merely mentions the
topic.

The cost is speed. A cross-encoder runs once per candidate, so it is used to
reorder a shortlist the bi-encoder retrieved, never to search the corpus.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Sequence

from config import settings

if TYPE_CHECKING:  # avoid a circular import at runtime
    from src.retrieval_engine import SearchHit

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_reranker_cache: dict[str, object] = {}


class RerankerError(RuntimeError):
    """Raised when the cross-encoder cannot be loaded or applied."""


def load_reranker(model_name: str | None = None):
    """Load and cache the cross-encoder."""
    name = model_name or settings.RERANKER_MODEL
    if name in _reranker_cache:
        return _reranker_cache[name]

    with _model_lock:
        if name in _reranker_cache:
            return _reranker_cache[name]
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise RerankerError("sentence-transformers is not installed.") from exc

        logger.info("Loading reranker %s", name)
        try:
            model = CrossEncoder(name)
        except Exception as exc:  # noqa: BLE001
            raise RerankerError(
                f"Could not load reranker {name!r}: {exc}. "
                "The first use downloads the model and needs internet access."
            ) from exc

        _reranker_cache[name] = model
        return model


def is_available(model_name: str | None = None) -> bool:
    """Whether reranking can run, without raising if it cannot."""
    try:
        load_reranker(model_name)
        return True
    except RerankerError:
        return False


def score_pairs(
    query: str, passages: Sequence[str], model_name: str | None = None
) -> list[float]:
    """Relevance scores for (query, passage) pairs.

    Scores are unbounded logits, not similarities: they are comparable to one
    another for the same query, but not to cosine scores and not across
    queries. The UI labels them accordingly.
    """
    if not passages:
        return []
    model = load_reranker(model_name)
    try:
        raw = model.predict([(query, passage) for passage in passages])
    except Exception as exc:  # noqa: BLE001
        raise RerankerError(f"Reranking failed: {exc}") from exc
    return [float(score) for score in raw]


def rerank_hits(
    query: str,
    hits: Sequence["SearchHit"],
    *,
    top_k: int | None = None,
    model_name: str | None = None,
) -> list["SearchHit"]:
    """Reorder retrieval hits by cross-encoder score.

    Each returned hit keeps ``original_rank`` so the UI can show what moved.
    If the reranker is unavailable the original ordering is returned unchanged
    rather than failing the search.
    """
    if not hits:
        return []

    try:
        scores = score_pairs(query, [h.text for h in hits], model_name)
    except RerankerError as exc:
        logger.warning("Reranking unavailable, keeping bi-encoder order: %s", exc)
        return list(hits)[: top_k or len(hits)]

    scored = sorted(
        zip(hits, scores), key=lambda pair: pair[1], reverse=True
    )

    reordered: list["SearchHit"] = []
    for new_rank, (hit, score) in enumerate(scored, start=1):
        reordered.append(
            replace(hit, rank=new_rank, rerank_score=score, original_rank=hit.rank)
        )

    return reordered[: top_k or len(reordered)]


def rerank_effect_summary(reranked: Sequence["SearchHit"]) -> dict[str, object]:
    """Describe what reranking changed, for the Length Bias demonstration."""
    moved = [h for h in reranked if h.rank_change not in (None, 0)]
    promoted = [h for h in reranked if (h.rank_change or 0) > 0]

    lengths_before = sorted(reranked, key=lambda h: h.original_rank or h.rank)
    mean_len_before = (
        sum(h.word_count for h in lengths_before[: len(reranked)]) / len(reranked)
        if reranked
        else 0.0
    )
    mean_len_after = (
        sum(h.word_count for h in reranked) / len(reranked) if reranked else 0.0
    )

    return {
        "n_moved": len(moved),
        "n_promoted": len(promoted),
        "mean_length_before": round(mean_len_before, 1),
        "mean_length_after": round(mean_len_after, 1),
        "biggest_promotion": max((h.rank_change or 0) for h in reranked) if reranked else 0,
    }
