"""Tests for the cost model (Task 127.2b) and the prefix configuration engine."""

from __future__ import annotations

import pytest

from src import benchmark_data as bd
from src import cost_calculator as cc
from src import retrieval_config as rc


# --------------------------------------------------------------------------
# Cost model — Task 127.2(b)
# --------------------------------------------------------------------------


def test_benchmark_default_cost_is_168_rupees() -> None:
    """280,000 x 300 tokens = 84M tokens; 84 x Rs.2 = Rs.168."""
    est = cc.benchmark_default_estimate()
    assert est.total_tokens == 84_000_000
    assert est.millions_of_tokens == pytest.approx(84.0)
    assert est.total_cost == pytest.approx(168.0)


def test_cost_scales_linearly() -> None:
    base = cc.estimate_cost(100_000, 300, 2.0)
    double_docs = cc.estimate_cost(200_000, 300, 2.0)
    double_price = cc.estimate_cost(100_000, 300, 4.0)
    assert double_docs.total_cost == pytest.approx(base.total_cost * 2)
    assert double_price.total_cost == pytest.approx(base.total_cost * 2)


def test_cost_handles_zero_documents() -> None:
    est = cc.estimate_cost(0, 300, 2.0)
    assert est.total_cost == pytest.approx(0.0)
    assert est.cost_per_document == pytest.approx(0.0)


def test_cost_rejects_negative_inputs() -> None:
    with pytest.raises(ValueError):
        cc.estimate_cost(-1, 300, 2.0)
    with pytest.raises(ValueError):
        cc.estimate_cost(100, -300, 2.0)
    with pytest.raises(ValueError):
        cc.estimate_cost(100, 300, -2.0)


def test_cost_workings_are_shown_in_order() -> None:
    steps = cc.benchmark_default_estimate().workings()
    assert len(steps) == 3
    assert "84,000,000" in steps[0]
    assert "84.00 million" in steps[1]
    assert "168.00" in steps[2]


# --------------------------------------------------------------------------
# Re-embedding requirement — the reasoning half of Task 127.2(b)
# --------------------------------------------------------------------------


def test_setup_b_requires_document_reembedding() -> None:
    req = cc.reembedding_requirement("B")
    assert req.documents_must_be_reembedded is True
    assert req.queries_must_be_reembedded is True


def test_setup_d_requires_document_reembedding_for_the_title_too() -> None:
    req = cc.reembedding_requirement("D")
    assert req.documents_must_be_reembedded is True
    assert "title" in req.reason.lower()


def test_moving_from_b_to_d_still_requires_reembedding() -> None:
    """Only the title changes, but it is document-side text, so vectors die."""
    req = cc.reembedding_requirement("D", baseline="B")
    assert req.documents_must_be_reembedded is True


def test_query_only_change_does_not_require_document_reembedding() -> None:
    """A to C changes the query prefix AND the document prefix, so compare B to D-less.

    Setup B and Setup C share the same document prefix, differing only on the
    query side — that must not trigger corpus re-embedding.
    """
    req = cc.reembedding_requirement("C", baseline="B")
    assert req.documents_must_be_reembedded is False
    assert req.queries_must_be_reembedded is True


def test_identical_setup_requires_nothing() -> None:
    req = cc.reembedding_requirement("A", baseline="A")
    assert req.documents_must_be_reembedded is False
    assert req.queries_must_be_reembedded is False


# --------------------------------------------------------------------------
# Prefix configuration engine
# --------------------------------------------------------------------------


def test_setup_a_applies_no_prefixes() -> None:
    cfg = rc.get_config("A")
    assert cfg.format_query("salt tolerant rice") == "salt tolerant rice"
    assert cfg.format_document("An abstract.") == "An abstract."


def test_setup_b_applies_model_card_prefixes() -> None:
    cfg = rc.get_config("B")
    assert cfg.format_query("salt tolerant rice") == "query: salt tolerant rice"
    assert cfg.format_document("An abstract.") == "passage: An abstract."
    assert cfg.is_model_card_correct


def test_setup_c_uses_passage_prefix_on_both_sides() -> None:
    cfg = rc.get_config("C")
    assert cfg.format_query("salt tolerant rice") == "passage: salt tolerant rice"
    assert cfg.format_document("An abstract.") == "passage: An abstract."
    assert not cfg.is_model_card_correct


def test_setup_d_prepends_title_inside_the_passage() -> None:
    cfg = rc.get_config("D")
    out = cfg.format_document("An abstract.", title="Salt Tolerant Rice")
    assert out == "passage: Salt Tolerant Rice. An abstract."
    assert cfg.is_model_card_correct


def test_setup_d_without_a_title_degrades_to_setup_b_format() -> None:
    cfg = rc.get_config("D")
    assert cfg.format_document("An abstract.", title=None) == "passage: An abstract."


def test_only_setup_d_prepends_titles() -> None:
    assert [c.setup for c in rc.all_configs() if c.prepend_title] == ["D"]


def test_query_and_document_text_are_stripped() -> None:
    cfg = rc.get_config("B")
    assert cfg.format_query("  spaced query  ") == "query: spaced query"
    assert cfg.format_document("  spaced doc  ") == "passage: spaced doc"


def test_unknown_setup_raises() -> None:
    with pytest.raises(KeyError):
        rc.get_config("Z")


def test_setup_lookup_is_case_insensitive() -> None:
    assert rc.get_config("b").setup == "B"


# --------------------------------------------------------------------------
# Honesty guard
# --------------------------------------------------------------------------


def test_e5_models_are_recognised_as_prefix_aware() -> None:
    assert rc.is_prefix_aware_model("intfloat/e5-base-v2")
    assert rc.is_prefix_aware_model("intfloat/multilingual-e5-large")
    assert rc.describe_limitations("intfloat/e5-base-v2") is None


def test_non_prefix_models_produce_a_stated_limitation() -> None:
    assert not rc.is_prefix_aware_model("sentence-transformers/all-MiniLM-L6-v2")
    warning = rc.describe_limitations("sentence-transformers/all-MiniLM-L6-v2")
    assert warning is not None
    assert "not a known prefix-aware" in warning


# --------------------------------------------------------------------------
# Short-query analysis
# --------------------------------------------------------------------------


def test_benchmark_profile_queries_are_recognised() -> None:
    shape = rc.analyse_query("salt tolerant rice varieties")
    assert shape.word_count == 4
    assert shape.is_short
    assert shape.matches_benchmark_profile


def test_long_queries_are_flagged_as_drifting_toward_symmetric() -> None:
    shape = rc.analyse_query(
        "what are the documented effects of soil salinity on rice grain yield in coastal systems"
    )
    assert not shape.matches_benchmark_profile
    assert "symmetric" in shape.note


def test_empty_query_is_handled() -> None:
    shape = rc.analyse_query("   ")
    assert shape.word_count == 0
    assert not shape.is_short


# --------------------------------------------------------------------------
# Benchmark data integrity
# --------------------------------------------------------------------------


def test_benchmark_table_matches_problem_statement_exactly() -> None:
    expected = {
        "A": (0.61, 0.48),
        "B": (0.72, 0.58),
        "C": (0.64, 0.50),
        "D": (0.75, 0.61),
    }
    for name, (recall, ndcg) in expected.items():
        s = bd.setup(name)
        assert s.recall_at_10 == recall
        assert s.ndcg_at_10 == ndcg


def test_benchmark_length_table_matches_problem_statement() -> None:
    assert bd.AVG_LENGTH_ALL_ABSTRACTS == 205
    assert bd.AVG_LENGTH_RELEVANT_ABSTRACTS == 201
    assert bd.AVG_LENGTH_SETUP_A_TOP10 == 268
    assert bd.SHORT_RELEVANT_FOUND_SETUP_A == 0.38
    assert bd.SHORT_RELEVANT_FOUND_SETUP_B == 0.61
    assert bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE == 300
    assert bd.HOSTED_EMBEDDING_PRICE_INR_PER_MILLION == 2.0
    assert bd.ORIGINAL_CORPUS_SIZE == 280_000
    assert bd.ORIGINAL_BENCHMARK_QUERIES == 300


def test_benchmark_setups_are_immutable() -> None:
    """The supplied benchmark must not be editable at runtime."""
    with pytest.raises(TypeError):
        bd.SETUPS["A"] = bd.setup("B")  # type: ignore[index]
    with pytest.raises(Exception):
        bd.setup("A").recall_at_10 = 0.99  # type: ignore[misc]
