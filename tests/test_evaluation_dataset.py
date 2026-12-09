"""Tests for the 30-query graded evaluation dataset.

These tests check the labels themselves, not retrieval. They run without an
index or an embedding model, so a broken evaluation dataset is caught before
any experiment is attempted.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from config import settings
from src import corpus_spec
from src.experiment_engine import RECALL_MIN_GRADE

JSON_PATH = settings.GROUND_TRUTH_PATH
CSV_PATH = JSON_PATH.with_suffix(".csv")

requires_dataset = pytest.mark.skipif(
    not JSON_PATH.exists(),
    reason="Evaluation dataset not built; run scripts/build_relevance_judgements.py",
)


def load() -> dict:
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# The authoring module itself
# --------------------------------------------------------------------------


def _builder_source() -> str:
    path = Path(settings.PROJECT_ROOT) / "scripts" / "build_relevance_judgements.py"
    return path.read_text(encoding="utf-8")


def test_labels_are_authored_independently_of_retrieval() -> None:
    """The brief requires relevance to be assigned without consulting retrieval.

    A structural guarantee is stronger than a promise: the authoring module
    must not import the embedding engine, the vector store or the retrieval
    engine, so no label can be derived from what a configuration returned.
    """
    source = _builder_source()
    for forbidden in (
        "embedding_engine",
        "vector_store",
        "retrieval_engine",
        "experiment_engine",
        "reranking_engine",
    ):
        assert forbidden not in source, (
            f"scripts/build_relevance_judgements.py references {forbidden!r}; "
            "relevance labels must not depend on retrieval output"
        )


def test_builder_declares_the_recall_threshold_used_elsewhere() -> None:
    spec = importlib.util.spec_from_file_location(
        "_builder", Path(settings.PROJECT_ROOT) / "scripts" / "build_relevance_judgements.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.RECALL_MIN_GRADE == RECALL_MIN_GRADE
    assert len(module.JUDGEMENTS) == 30
    problems = module.validate()
    assert problems == [], "\n".join(problems)


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------


@requires_dataset
def test_dataset_has_exactly_thirty_queries() -> None:
    payload = load()
    assert payload["n_queries"] == 30
    assert len(payload["queries"]) == 30


@requires_dataset
def test_queries_are_unique() -> None:
    queries = [q["query"] for q in load()["queries"]]
    duplicates = sorted(q for q, c in Counter(queries).items() if c > 1)
    assert not duplicates, f"duplicate queries: {duplicates}"


@requires_dataset
def test_every_query_is_three_to_six_words() -> None:
    """Matches the problem statement's description of user behaviour."""
    for entry in load()["queries"]:
        n = len(entry["query"].split())
        assert 3 <= n <= 6, f"{entry['query']!r} has {n} words"
        assert entry["word_count"] == n


@requires_dataset
def test_every_subtopic_is_covered() -> None:
    topics = {q["topic"] for q in load()["queries"]}
    for key in settings.TOPIC_BY_KEY:
        assert key in topics, f"no query covers {key}"


@requires_dataset
def test_cross_topic_queries_are_present() -> None:
    """Boundary queries are what stop the task being trivially topic-separable."""
    topics = [q["topic"] for q in load()["queries"]]
    assert topics.count("cross_topic") >= 3


# --------------------------------------------------------------------------
# Grades
# --------------------------------------------------------------------------


@requires_dataset
def test_grades_are_within_the_declared_scale() -> None:
    payload = load()
    assert set(payload["grade_scale"]) == {"0", "1", "2", "3"}
    for entry in payload["queries"]:
        for doc_id, grade in entry["relevance"].items():
            assert grade in (0, 1, 2, 3), f"{entry['query']!r}/{doc_id} = {grade}"


@requires_dataset
def test_every_labelled_document_exists_in_the_corpus() -> None:
    known = set(corpus_spec.DOCUMENTS_BY_ID)
    for entry in load()["queries"]:
        unknown = set(entry["relevance"]) - known
        assert not unknown, f"{entry['query']!r} references {sorted(unknown)}"


@requires_dataset
def test_recall_threshold_is_two_and_is_recorded() -> None:
    payload = load()
    assert payload["recall_min_grade"] == 2
    assert RECALL_MIN_GRADE == 2


@requires_dataset
def test_every_query_has_enough_relevant_documents_for_recall_at_ten() -> None:
    """Recall@10 is meaningless if a query has only one or two relevant documents."""
    for entry in load()["queries"]:
        n = sum(1 for g in entry["relevance"].values() if g >= RECALL_MIN_GRADE)
        assert n >= 4, f"{entry['query']!r} has only {n} documents at grade >= 2"
        assert entry["n_relevant"] == n


@requires_dataset
def test_every_query_has_at_least_one_highly_relevant_document() -> None:
    for entry in load()["queries"]:
        assert entry["highly_relevant_doc_ids"], entry["query"]
        for doc_id in entry["highly_relevant_doc_ids"]:
            assert entry["relevance"][doc_id] == 3


@requires_dataset
def test_relevant_set_sizes_are_varied_so_recall_at_ten_can_discriminate() -> None:
    """Narrow and broad queries must both be present.

    If every query had fewer than ten relevant documents, Recall@10 would be
    attainable at 1.0 for all four setups and would stop separating them.
    """
    sizes = [e["n_relevant"] for e in load()["queries"]]
    assert min(sizes) >= 4
    assert max(sizes) >= 10, "no query has a relevant set larger than K=10"
    assert any(s < 10 for s in sizes), "no narrow queries present"


@requires_dataset
def test_broad_and_narrow_labels_agree_with_the_counts() -> None:
    for entry in load()["queries"]:
        expected = "broad" if entry["n_relevant"] >= 10 else "narrow"
        assert entry["breadth"] == expected, entry["query"]


@requires_dataset
def test_explicit_zero_grades_are_recorded_as_negative_anchors() -> None:
    """Grade 0 must be storable explicitly, not only by omission.

    The length-bias correlation selects documents at grade 0; if zeros were
    representable only by absence, an explicitly-labelled irrelevant document
    would be silently excluded from that population.
    """
    payload = load()
    assert payload["unlabelled_documents_are"] == 0
    with_zeros = [e for e in payload["queries"] if e["explicit_zero_doc_ids"]]
    assert len(with_zeros) >= 25, "most queries should carry negative anchors"
    for entry in with_zeros:
        for doc_id in entry["explicit_zero_doc_ids"]:
            assert entry["relevance"][doc_id] == 0


# --------------------------------------------------------------------------
# Derived statistics and provenance
# --------------------------------------------------------------------------


@requires_dataset
def test_dataset_is_labelled_local_and_not_benchmark() -> None:
    payload = load()
    assert payload["provenance"] == "LOCAL_DEMO"
    assert "hand-authored" in payload["authored_by"].lower()
    assert "do not reproduce" in payload["description"].lower()


@requires_dataset
def test_relevant_length_basis_is_documented() -> None:
    """The pair-weighted basis must be stated, not left implicit."""
    stats = load()["corpus_statistics"]
    assert "pair-weighted" in stats["relevant_length_basis"]
    assert stats["mean_abstract_words_relevant_pair_weighted"] > 0


@requires_dataset
def test_local_short_definition_is_stated_and_differs_from_the_benchmark() -> None:
    payload = load()
    assert payload["local_short_abstract_max_words"] == 175
    definition = payload["short_abstract_definition"].lower()
    assert "150" in definition and "separately" in definition


@requires_dataset
def test_corpus_statistics_match_the_corpus() -> None:
    stats = load()["corpus_statistics"]
    summary = corpus_spec.abstract_length_summary()
    assert stats["n_documents"] == summary["n_documents"] == 100
    assert stats["mean_abstract_words_all"] == summary["mean_words"]
    assert stats["n_local_short_abstracts"] == summary["n_local_short"]


@requires_dataset
def test_most_of_the_corpus_is_relevant_to_something() -> None:
    """A document relevant to no query contributes nothing to the evaluation."""
    stats = load()["corpus_statistics"]
    assert stats["n_documents_ever_relevant"] >= 60


# --------------------------------------------------------------------------
# CSV export
# --------------------------------------------------------------------------


@requires_dataset
def test_csv_export_exists_and_matches_the_json() -> None:
    assert CSV_PATH.exists(), "CSV export missing; rerun the builder"
    with CSV_PATH.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    payload = load()
    expected_pairs = sum(len(e["relevance"]) for e in payload["queries"])
    assert len(rows) == expected_pairs

    by_query: dict[str, dict[str, int]] = {}
    for row in rows:
        by_query.setdefault(row["query"], {})[row["doc_id"]] = int(row["grade"])
    for entry in payload["queries"]:
        assert by_query[entry["query"]] == entry["relevance"], entry["query"]


@requires_dataset
def test_csv_records_whether_each_pair_counts_for_recall() -> None:
    with CSV_PATH.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            expected = "yes" if int(row["grade"]) >= RECALL_MIN_GRADE else "no"
            assert row["counts_for_recall"] == expected
