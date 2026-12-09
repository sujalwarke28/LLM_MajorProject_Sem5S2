"""Tests for metric and improvement arithmetic (Tasks 127.2a, 127.2c, 127.3a)."""

from __future__ import annotations

import math

import pytest

from src import benchmark_data as bd
from src import metrics


# --------------------------------------------------------------------------
# Relative improvement — must reproduce the problem statement's figures
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "setup, expected_recall_pct, expected_ndcg_pct",
    [("B", 18.03, 20.83), ("C", 4.92, 4.17), ("D", 22.95, 27.08)],
)
def test_relative_improvement_matches_problem_statement(
    setup: str, expected_recall_pct: float, expected_ndcg_pct: float
) -> None:
    a = bd.setup("A")
    s = bd.setup(setup)
    assert metrics.relative_improvement(a.recall_at_10, s.recall_at_10) == pytest.approx(
        expected_recall_pct, abs=0.005
    )
    assert metrics.relative_improvement(a.ndcg_at_10, s.ndcg_at_10) == pytest.approx(
        expected_ndcg_pct, abs=0.005
    )


def test_setup_a_top10_length_inflation_is_30_73_percent() -> None:
    """Task 127.3(a): Setup A's top 10 averages 268 words against 205 overall."""
    pct = metrics.percent_higher(
        bd.AVG_LENGTH_ALL_ABSTRACTS, bd.AVG_LENGTH_SETUP_A_TOP10
    )
    assert pct == pytest.approx(30.73, abs=0.005)


def test_relative_improvement_handles_decline() -> None:
    assert metrics.relative_improvement(0.5, 0.4) == pytest.approx(-20.0)


def test_relative_improvement_rejects_zero_baseline() -> None:
    with pytest.raises(ZeroDivisionError):
        metrics.relative_improvement(0.0, 0.5)


def test_improvement_table_flags_ndcg_gaining_more() -> None:
    """Task 127.2(c): nDCG improves relatively more than recall for B and D."""
    a = bd.setup("A")
    rows = metrics.improvement_table(
        a.recall_at_10,
        a.ndcg_at_10,
        {s: (bd.setup(s).recall_at_10, bd.setup(s).ndcg_at_10) for s in ("B", "C", "D")},
    )
    by_setup = {r.setup: r for r in rows}
    assert by_setup["B"].ndcg_gains_more
    assert by_setup["D"].ndcg_gains_more
    # Setup C is the exception: it barely moves either metric.
    assert not by_setup["C"].ndcg_gains_more


# --------------------------------------------------------------------------
# Recall@K
# --------------------------------------------------------------------------


def test_recall_at_k_counts_only_within_k() -> None:
    relevance = {"a": 2, "b": 1, "c": 2}
    assert metrics.recall_at_k(["a", "b", "c"], relevance, 3) == pytest.approx(1.0)
    assert metrics.recall_at_k(["a", "x", "y"], relevance, 3) == pytest.approx(1 / 3)
    assert metrics.recall_at_k(["x", "y", "z", "a"], relevance, 3) == pytest.approx(0.0)


def test_recall_at_k_respects_min_grade() -> None:
    relevance = {"a": 2, "b": 1}
    assert metrics.recall_at_k(["a", "b"], relevance, 2, min_grade=2) == pytest.approx(1.0)
    assert metrics.recall_at_k(["b"], relevance, 2, min_grade=2) == pytest.approx(0.0)


def test_recall_at_k_requires_labels() -> None:
    with pytest.raises(metrics.MissingRelevanceLabels):
        metrics.recall_at_k(["a"], {}, 5)
    with pytest.raises(metrics.MissingRelevanceLabels):
        metrics.recall_at_k(["a"], {"a": 0}, 5)


def test_recall_at_k_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError):
        metrics.recall_at_k(["a"], {"a": 1}, 0)


# --------------------------------------------------------------------------
# nDCG@K
# --------------------------------------------------------------------------


def test_ndcg_is_one_for_ideal_ranking() -> None:
    relevance = {"a": 2, "b": 1}
    assert metrics.ndcg_at_k(["a", "b", "x"], relevance, 3) == pytest.approx(1.0)


def test_ndcg_is_rank_sensitive_while_recall_is_not() -> None:
    """The mechanism behind Task 127.2(c).

    Identical documents retrieved at worse ranks leave recall unchanged but
    reduce nDCG. That is why a configuration fix which mainly *reorders*
    results raises nDCG more than recall.
    """
    relevance = {"d1": 2, "d2": 1}
    early = ["d1", "d2", "x", "y", "z"]
    late = ["x", "y", "z", "d1", "d2"]

    assert metrics.recall_at_k(early, relevance, 5) == metrics.recall_at_k(
        late, relevance, 5
    )
    assert metrics.ndcg_at_k(early, relevance, 5) > metrics.ndcg_at_k(late, relevance, 5)


def test_ndcg_zero_when_nothing_relevant_retrieved() -> None:
    assert metrics.ndcg_at_k(["x", "y"], {"a": 2}, 2) == pytest.approx(0.0)


def test_ndcg_uses_graded_gains() -> None:
    """A grade-2 document at rank 1 must outrank a grade-1 document at rank 1."""
    high = metrics.ndcg_at_k(["a"], {"a": 2, "b": 2}, 1)
    low = metrics.ndcg_at_k(["b"], {"a": 2, "b": 1}, 1)
    assert high > low


def test_dcg_discount_is_log2_rank_plus_one() -> None:
    assert metrics.dcg_at_k([1.0], 1) == pytest.approx(1.0)
    assert metrics.dcg_at_k([0.0, 1.0], 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_requires_labels() -> None:
    with pytest.raises(metrics.MissingRelevanceLabels):
        metrics.ndcg_at_k(["a"], {"a": 0}, 5)


# --------------------------------------------------------------------------
# Length-bias measures
# --------------------------------------------------------------------------


def test_mean_length_of_top_k() -> None:
    lengths = {"a": 100, "b": 300, "c": 200}
    assert metrics.mean_length_of_top_k(["a", "b"], lengths, 2) == pytest.approx(200.0)
    assert metrics.mean_length_of_top_k(["a", "b", "c"], lengths, 10) == pytest.approx(200.0)


def test_mean_length_returns_none_when_nothing_matches() -> None:
    assert metrics.mean_length_of_top_k(["zzz"], {"a": 100}, 5) is None


def test_short_relevant_found_rate() -> None:
    relevance = {"short1": 2, "short2": 1, "long1": 2}
    lengths = {"short1": 120, "short2": 140, "long1": 280}

    found, total = metrics.short_relevant_found_rate(
        ["short1", "long1"], relevance, lengths, 2, short_threshold=150
    )
    assert (found, total) == (1, 2)

    found, total = metrics.short_relevant_found_rate(
        ["long1"], relevance, lengths, 1, short_threshold=150
    )
    assert (found, total) == (0, 2)


def test_short_relevant_found_rate_with_no_short_relevant_docs() -> None:
    found, total = metrics.short_relevant_found_rate(
        ["long1"], {"long1": 2}, {"long1": 280}, 1, short_threshold=150
    )
    assert (found, total) == (0, 0)


# --------------------------------------------------------------------------
# The graded 0-3 scale actually used by the local evaluation dataset
#
# The 30-query dataset grades every labelled pair 0-3, counts grade >= 2 for
# recall and feeds the graded values to nDCG@10 unchanged. These tests pin
# that combination, because the two metrics read the same labels differently
# and a single shared threshold would quietly break one of them.
# --------------------------------------------------------------------------


GRADED = {
    "hi1": 3,
    "hi2": 3,
    "rel1": 2,
    "rel2": 2,
    "part1": 1,
    "part2": 1,
    "zero1": 0,
    "zero2": 0,
}


def test_recall_at_two_counts_grades_two_and_three_only() -> None:
    """Four of the eight labelled documents clear the threshold."""
    retrieved = ["hi1", "part1", "rel1", "zero1", "hi2", "rel2"]
    assert metrics.recall_at_k(retrieved, GRADED, 6, min_grade=2) == pytest.approx(1.0)
    assert metrics.recall_at_k(retrieved, GRADED, 3, min_grade=2) == pytest.approx(0.5)
    assert metrics.recall_at_k(["part1", "part2"], GRADED, 2, min_grade=2) == 0.0


def test_partially_relevant_documents_raise_ndcg_but_not_recall_at_two() -> None:
    """Grade 1 is deliberately visible to one metric and invisible to the other.

    A partially relevant result is worth something to a reader, so nDCG
    credits it; it is not what the query asked for, so Recall@K at a threshold
    of 2 does not. A test is the only thing that stops a later refactor from
    collapsing the two readings into one.
    """
    without = ["hi1", "rel1", "zero1"]
    with_partial = ["hi1", "rel1", "part1"]

    assert metrics.recall_at_k(without, GRADED, 3, min_grade=2) == pytest.approx(
        metrics.recall_at_k(with_partial, GRADED, 3, min_grade=2)
    )
    assert metrics.ndcg_at_k(with_partial, GRADED, 3) > metrics.ndcg_at_k(without, GRADED, 3)


def test_ndcg_at_ten_separates_three_from_two_at_the_same_rank() -> None:
    """The headline metric must distinguish highly relevant from relevant."""
    highly_first = ["hi1", "rel1"] + [f"pad{i}" for i in range(8)]
    merely_first = ["rel1", "hi1"] + [f"pad{i}" for i in range(8)]

    assert metrics.recall_at_k(highly_first, GRADED, 10, min_grade=2) == pytest.approx(
        metrics.recall_at_k(merely_first, GRADED, 10, min_grade=2)
    )
    assert metrics.ndcg_at_k(highly_first, GRADED, 10) > metrics.ndcg_at_k(
        merely_first, GRADED, 10
    )


def test_ndcg_at_ten_is_one_only_for_the_ideal_graded_order() -> None:
    ideal = ["hi1", "hi2", "rel1", "rel2", "part1", "part2", "zero1", "zero2"]
    assert metrics.ndcg_at_k(ideal, GRADED, 10) == pytest.approx(1.0)
    swapped = ["hi1", "rel1", "hi2", "rel2", "part1", "part2", "zero1", "zero2"]
    assert metrics.ndcg_at_k(swapped, GRADED, 10) < 1.0


def test_recall_at_one_is_bounded_by_the_number_of_relevant_documents() -> None:
    """Why the local Recall@1 figure is low in absolute terms.

    With four documents at grade >= 2, a perfect top result scores 0.25, not
    1.0. The bound is a property of the normalisation, not of the retriever,
    and the report says so rather than presenting 0.164 as a poor result.
    """
    n_relevant = sum(1 for g in GRADED.values() if g >= 2)
    perfect_first = metrics.recall_at_k(["hi1"], GRADED, 1, min_grade=2)
    assert perfect_first == pytest.approx(1 / n_relevant)


def test_zero_grades_do_not_count_as_labels_for_either_metric() -> None:
    only_zeros = {"a": 0, "b": 0}
    with pytest.raises(metrics.MissingRelevanceLabels):
        metrics.recall_at_k(["a"], only_zeros, 5, min_grade=2)
    with pytest.raises(metrics.MissingRelevanceLabels):
        metrics.ndcg_at_k(["a"], only_zeros, 5)


def test_grade_one_alone_satisfies_ndcg_but_not_recall_at_two() -> None:
    """A query labelled only partially relevant cannot support Recall@K at 2."""
    partial_only = {"a": 1, "b": 1}
    assert metrics.ndcg_at_k(["a", "b"], partial_only, 2) == pytest.approx(1.0)
    with pytest.raises(metrics.MissingRelevanceLabels):
        metrics.recall_at_k(["a"], partial_only, 2, min_grade=2)
