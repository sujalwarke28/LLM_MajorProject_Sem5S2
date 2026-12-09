"""Tests for the persisted experiment results and their freshness guarantee.

The stored results file is a cache of a real measurement. What makes it a
cache rather than a hardcoded number is that it is refused when its inputs
change and that nothing falls back to a written-in figure when it is absent.
These tests pin both properties, because a regression in either would turn
the application's headline metrics into fiction without any visible symptom.
"""

from __future__ import annotations

import json

import pytest

from config import settings
from src import corpus_spec, experiment_store
from src import experiment_engine as ee

requires_results = pytest.mark.skipif(
    not experiment_store.RESULTS_PATH.exists(),
    reason="Experiment not run; run scripts/run_experiments.py",
)


def _payload() -> dict:
    return json.loads(experiment_store.RESULTS_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# One definition of the fingerprint
# --------------------------------------------------------------------------


def test_writer_and_reader_share_one_fingerprint_definition() -> None:
    """Two copies of this function could drift and silently disagree.

    The writing script must not define its own: it has to be the same object,
    so a change to the inputs covered by one is a change to both.
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_runner", Path(settings.PROJECT_ROOT) / "scripts" / "run_experiments.py"
    )
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner.corpus_fingerprint is experiment_store.fingerprint


def test_fingerprint_is_stable_across_calls() -> None:
    assert experiment_store.fingerprint() == experiment_store.fingerprint()


def test_fingerprint_covers_the_k_values() -> None:
    assert experiment_store.fingerprint((1, 3, 5, 10)) != experiment_store.fingerprint(
        (1, 3, 5, 20)
    )


def test_fingerprint_covers_the_corpus_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Editing an abstract must invalidate results measured before the edit."""
    before = experiment_store.fingerprint()
    original = corpus_spec.DOCUMENTS[0]
    edited = (
        type(original)(
            **{
                **{f: getattr(original, f) for f in original.__dataclass_fields__},
                "abstract": original.abstract + " One extra sentence.",
            }
        ),
        *corpus_spec.DOCUMENTS[1:],
    )
    monkeypatch.setattr(corpus_spec, "DOCUMENTS", edited)
    assert experiment_store.fingerprint() != before


def test_fingerprint_covers_the_recall_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = experiment_store.fingerprint()
    monkeypatch.setattr(ee, "RECALL_MIN_GRADE", 3)
    assert experiment_store.fingerprint() != before


def test_fingerprint_covers_which_evaluation_documents_are_indexed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieval can only return what is indexed, so that set is an input.

    Deleting an evaluation document from the index changes what the
    experiment would measure, and the application must notice.
    """
    before = experiment_store.fingerprint()
    monkeypatch.setattr(
        experiment_store, "indexed_evaluation_ids", lambda: ("AGRI-001",)
    )
    assert experiment_store.fingerprint() != before


def test_indexed_evaluation_ids_excludes_uploads() -> None:
    """An uploaded PDF must not invalidate a stored result.

    Uploads are searchable but are not part of the evaluation corpus, so
    adding one changes nothing the experiment measures.
    """
    ids = set(experiment_store.indexed_evaluation_ids())
    assert ids <= corpus_spec.EVALUATION_CORPUS_IDS


# --------------------------------------------------------------------------
# Refusing to display what it cannot vouch for
# --------------------------------------------------------------------------


def test_missing_results_are_reported_without_a_fallback_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(
        experiment_store, "RESULTS_PATH", tmp_path / "nothing-here.json"
    )
    stored = experiment_store.load()
    assert stored.status == experiment_store.STATUS_MISSING
    assert not stored.available
    assert stored.payload is None
    assert experiment_store.RUN_COMMAND in stored.message


def test_stale_results_are_withheld_and_named_as_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    path = tmp_path / "experiment_results.json"
    path.write_text(
        json.dumps({"fingerprint": "not-the-real-one", "k_values": [1, 3, 5, 10]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(experiment_store, "RESULTS_PATH", path)
    stored = experiment_store.load()
    assert stored.status == experiment_store.STATUS_STALE
    assert not stored.available, "stale results must never be displayed"
    assert experiment_store.RUN_COMMAND in stored.message


def test_unreadable_results_are_reported_rather_than_crashing(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    path = tmp_path / "experiment_results.json"
    path.write_text("{ not json", encoding="utf-8")
    monkeypatch.setattr(experiment_store, "RESULTS_PATH", path)
    stored = experiment_store.load()
    assert stored.status == experiment_store.STATUS_UNREADABLE
    assert not stored.available


def test_accessors_return_zero_rather_than_raising_on_an_empty_store() -> None:
    """Pages read the store before checking it in some code paths."""
    empty = experiment_store.StoredExperiment(experiment_store.STATUS_MISSING)
    assert empty.setups() == []
    assert empty.k_values() == []
    assert empty.metric("A", "recall", 10) == 0.0
    assert empty.rho("A") == 0.0
    assert empty.query_texts() == []
    assert empty.agreements() == []


# --------------------------------------------------------------------------
# The stored file itself
# --------------------------------------------------------------------------


@requires_results
def test_stored_results_are_currently_fresh() -> None:
    stored = experiment_store.load()
    assert stored.status == experiment_store.STATUS_OK, stored.message


@requires_results
def test_stored_results_record_their_provenance_and_timestamp() -> None:
    payload = _payload()
    assert payload["provenance"] == "LOCAL_DEMO"
    assert payload["computed_at"]
    assert payload["embedding_model"] == settings.EMBEDDING_MODEL
    assert payload["n_documents"] == 100
    assert payload["n_queries"] == 30


@requires_results
def test_every_setup_has_every_k_for_both_metrics() -> None:
    stored = experiment_store.load()
    assert stored.setups() == ["A", "B", "C", "D"]
    assert stored.k_values() == [1, 3, 5, 10]
    for setup in stored.setups():
        for k in stored.k_values():
            assert 0.0 <= stored.metric(setup, "recall", k) <= 1.0
            assert 0.0 <= stored.metric(setup, "ndcg", k) <= 1.0


@requires_results
def test_recall_increases_with_k_for_every_setup() -> None:
    """Recall is monotonic in K by construction; a violation means a bug."""
    stored = experiment_store.load()
    for setup in stored.setups():
        values = [stored.metric(setup, "recall", k) for k in stored.k_values()]
        assert values == sorted(values), f"Setup {setup}: {values}"


@requires_results
def test_per_query_results_are_stored_for_inspection() -> None:
    """The Experiment Lab lets an examiner open an individual query."""
    stored = experiment_store.load()
    for setup in stored.setups():
        queries = stored.queries(setup)
        assert len(queries) == 30
        for entry in queries:
            assert entry["top_doc_ids"], entry["query"]
            assert len(entry["top_doc_ids"]) == len(entry["top_similarities"])
            assert len(entry["top_doc_ids"]) == len(entry["top_grades"])
            assert entry["n_relevant"] >= 4


@requires_results
def test_stored_queries_are_formatted_per_setup() -> None:
    """Proof the setups were really run differently, not relabelled.

    Setup A embeds the bare query, B and D prefix it with "query: ", and C
    wrongly prefixes it with "passage: ". If these were equal, the whole
    experiment would be measuring one configuration four times.
    """
    stored = experiment_store.load()
    shapes = {
        setup: stored.queries(setup)[0]["formatted_query"]
        for setup in stored.setups()
    }
    assert not shapes["A"].startswith(("query:", "passage:"))
    assert shapes["B"].startswith("query: ")
    assert shapes["C"].startswith("passage: ")
    assert shapes["D"].startswith("query: ")


@requires_results
def test_length_bias_detail_documents_method_variables_and_sample_size() -> None:
    """Required by the brief: variables, method and sample size must be stated."""
    detail = _payload()["length_bias_detail"]
    assert "spearman" in detail["method"].lower()
    assert "length" in detail["variable_x"].lower()
    assert "similarity" in detail["variable_y"].lower()
    assert "not relevant" in detail["population"].lower()
    assert detail["n_queries"] == 30
    assert detail["n_pairs"] > 1000
    assert detail["min_pairs_per_query"] > 0
    assert "does not establish" in detail["causation_note"].lower()


@requires_results
def test_length_statistics_are_present_for_every_setup_and_k() -> None:
    """The six statistics Task 127.3 asks for must all be stored."""
    stored = experiment_store.load()
    for setup in stored.setups():
        for k in stored.k_values():
            assert stored.length_value(setup, "retrieved_mean", k) > 0
            assert stored.length_value(setup, "relevant_retrieved_mean", k) > 0
            counts = stored.band_counts(setup, k)
            assert sum(counts.values()) == 30 * k
            found, total = stored.short_relevant_counts(setup, k)
            assert 0 <= found <= total


@requires_results
def test_improvement_rows_are_relative_to_setup_a() -> None:
    stored = experiment_store.load()
    rows = stored.improvements(10)
    assert [r["setup"] for r in rows] == ["B", "C", "D"]
    for row in rows:
        assert row["recall_original"] == pytest.approx(
            stored.metric("A", "recall", 10)
        )
        assert row["ndcg_original"] == pytest.approx(stored.metric("A", "ndcg", 10))


@requires_results
def test_ranking_agreement_is_recorded_for_every_non_baseline_setup() -> None:
    """The diagnostic that explains why the four setups barely separate."""
    agreements = experiment_store.load().agreements()
    assert [a["setup"] for a in agreements] == ["B", "C", "D"]
    for entry in agreements:
        assert entry["baseline"] == "A"
        assert entry["n_queries"] == 30
        assert -1.0 <= entry["spearman_full"] <= 1.0
        for k in (1, 3, 10):
            assert 0.0 <= entry[f"overlap_top_{k}"] <= 1.0


@requires_results
def test_ranking_agreement_explains_the_small_metric_differences() -> None:
    """The finding this diagnostic exists to support.

    The four configurations differ by under one percentage point locally. The
    reason is that prefixing shifts every document vector in a similar
    direction, so the *order* barely changes. If agreement with Setup A were
    low while the metrics stayed equal, the explanation in the report would be
    wrong and would need revisiting rather than restating.
    """
    agreements = {a["setup"]: a for a in experiment_store.load().agreements()}
    for setup, entry in agreements.items():
        assert entry["spearman_full"] > 0.9, (
            f"Setup {setup} reorders the ranking more than the report claims "
            f"(Spearman {entry['spearman_full']:.4f}); the explanation of the "
            "small metric differences needs re-examining, not restating."
        )
