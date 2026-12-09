"""Retrieval metrics and the relative-improvement arithmetic.

Two distinct responsibilities live here:

1. ``relative_improvement`` and friends — the arithmetic Task 127.2(a) and
   Task 127.3(a) ask for. These operate on whatever numbers they are given,
   including the problem statement's supplied benchmark values.

2. ``recall_at_k`` / ``ndcg_at_k`` — genuine metric implementations. These
   require explicit relevance labels and raise if asked to score without
   them, so the application cannot report an evaluation metric it has no
   ground truth for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


class MissingRelevanceLabels(ValueError):
    """Raised when a metric is requested without relevance ground truth."""


# --------------------------------------------------------------------------
# Relative improvement (Task 127.2a, Task 127.3a)
# --------------------------------------------------------------------------


def relative_improvement(original: float, new: float) -> float:
    """((new - original) / original) * 100, as the problem statement specifies.

    Returned as a percentage. Raises on a zero baseline rather than returning
    infinity, since a zero baseline makes relative improvement undefined.
    """
    if original == 0:
        raise ZeroDivisionError(
            "Relative improvement is undefined against a baseline of zero."
        )
    return ((new - original) / original) * 100.0


def percent_higher(reference: float, observed: float) -> float:
    """How much higher ``observed`` is than ``reference``, as a percentage.

    Same arithmetic as ``relative_improvement``; named separately because
    Task 127.3(a) uses it to compare lengths rather than scores, where
    "improvement" would be the wrong word.
    """
    return relative_improvement(reference, observed)


@dataclass(frozen=True)
class ImprovementRow:
    setup: str
    recall_original: float
    recall_new: float
    recall_improvement_pct: float
    ndcg_original: float
    ndcg_new: float
    ndcg_improvement_pct: float

    @property
    def ndcg_gains_more(self) -> bool:
        return self.ndcg_improvement_pct > self.recall_improvement_pct

    @property
    def improvement_gap_pct_points(self) -> float:
        return self.ndcg_improvement_pct - self.recall_improvement_pct


def improvement_table(
    baseline_recall: float,
    baseline_ndcg: float,
    setups: Mapping[str, tuple[float, float]],
) -> list[ImprovementRow]:
    """Build relative-improvement rows for each setup against a baseline.

    ``setups`` maps setup name -> (recall, ndcg).
    """
    rows: list[ImprovementRow] = []
    for name, (recall, ndcg) in setups.items():
        rows.append(
            ImprovementRow(
                setup=name,
                recall_original=baseline_recall,
                recall_new=recall,
                recall_improvement_pct=relative_improvement(baseline_recall, recall),
                ndcg_original=baseline_ndcg,
                ndcg_new=ndcg,
                ndcg_improvement_pct=relative_improvement(baseline_ndcg, ndcg),
            )
        )
    return rows


# --------------------------------------------------------------------------
# Recall@K
# --------------------------------------------------------------------------


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
    *,
    min_grade: int = 1,
) -> float:
    """Share of relevant documents appearing in the top ``k``.

    ``relevance`` maps document id -> graded relevance. Documents with grade
    >= ``min_grade`` count as relevant. Raises if no labels are supplied.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant = {d for d, g in relevance.items() if g >= min_grade}
    if not relevant:
        raise MissingRelevanceLabels(
            "recall_at_k requires at least one relevant document."
        )
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


# --------------------------------------------------------------------------
# nDCG@K
# --------------------------------------------------------------------------


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    """Discounted cumulative gain with the standard log2(rank + 1) discount."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
) -> float:
    """Normalised DCG at ``k`` using graded relevance directly as gain.

    nDCG is rank-sensitive: moving a relevant document from rank 7 to rank 1
    raises nDCG while leaving recall unchanged. That asymmetry is the basis of
    the answer to Task 127.2(c).
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if not any(g > 0 for g in relevance.values()):
        raise MissingRelevanceLabels(
            "ndcg_at_k requires at least one document with positive relevance."
        )

    gains = [float(relevance.get(doc_id, 0)) for doc_id in retrieved_ids[:k]]
    ideal = sorted((float(g) for g in relevance.values() if g > 0), reverse=True)

    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(gains, k) / idcg


# --------------------------------------------------------------------------
# Length-bias measures (Task 127.3a)
# --------------------------------------------------------------------------


def mean_length_of_top_k(
    retrieved_ids: Sequence[str],
    lengths: Mapping[str, int],
    k: int,
) -> float | None:
    """Mean document length over the top ``k`` retrieved documents."""
    vals = [lengths[d] for d in retrieved_ids[:k] if d in lengths]
    return sum(vals) / len(vals) if vals else None


def short_relevant_found_rate(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, int],
    lengths: Mapping[str, int],
    k: int,
    *,
    short_threshold: int,
    min_grade: int = 1,
) -> tuple[int, int]:
    """Count short relevant documents found in the top ``k``.

    Returns ``(found, total_short_relevant)``. Mirrors the problem statement's
    "share of relevant short abstracts found in the top 10". Returned as a
    pair rather than a ratio so callers can aggregate across queries without
    averaging ratios of differing denominators.
    """
    short_relevant = {
        d
        for d, g in relevance.items()
        if g >= min_grade and lengths.get(d, 10**9) < short_threshold
    }
    if not short_relevant:
        return 0, 0
    found = sum(1 for d in retrieved_ids[:k] if d in short_relevant)
    return found, len(short_relevant)
