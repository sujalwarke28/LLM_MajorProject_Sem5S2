"""Load the persisted local experiment results, and refuse stale ones.

``scripts/run_experiments.py`` writes measured results to
``data/_corpus/experiment_results.json`` together with a fingerprint of the
inputs they depend on: the corpus abstracts, the evaluation dataset, the
embedding model, the K values and the recall threshold.

This module recomputes that fingerprint on load. If it differs, the stored
results describe a different experiment and are reported as stale rather than
displayed. Nothing here ever supplies a fallback number: when results are
missing or stale the caller is told to re-run the experiment.

``fingerprint`` is defined here and used by the writing script too, so the two
cannot drift apart.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from config import settings
from src import corpus_spec
from src import experiment_engine as ee

RESULTS_PATH = settings.DATA_DIR / "_corpus" / "experiment_results.json"

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_STALE = "stale"
STATUS_UNREADABLE = "unreadable"

RUN_COMMAND = "python scripts/run_experiments.py"


def indexed_evaluation_ids() -> tuple[str, ...]:
    """Which evaluation-corpus documents are currently in the index.

    Retrieval can only return what is indexed, so this is an input to the
    measurement. Uploads are excluded deliberately: they are searchable but are
    not part of the evaluation corpus, so adding one must not invalidate a
    stored result.
    """
    from src import indexing_pipeline as pipeline

    return tuple(
        sorted(set(pipeline.load_registry()) & corpus_spec.EVALUATION_CORPUS_IDS)
    )


def fingerprint(k_values: tuple[int, ...] = ee.DEFAULT_K_VALUES) -> str:
    """Identify every input the measurement depends on.

    Covers the corpus text, the relevance labels, the embedding model, the K
    values, the recall threshold and which evaluation documents are indexed.
    Changing any of them makes a stored result describe a different experiment,
    and the fingerprint makes that detectable rather than silent.
    """
    hasher = hashlib.sha256()
    for doc in corpus_spec.DOCUMENTS:
        hasher.update(doc.doc_id.encode())
        hasher.update(doc.abstract.encode())
    if settings.GROUND_TRUTH_PATH.exists():
        hasher.update(settings.GROUND_TRUTH_PATH.read_bytes())
    hasher.update(settings.EMBEDDING_MODEL.encode())
    hasher.update(str(sorted(k_values)).encode())
    hasher.update(str(ee.RECALL_MIN_GRADE).encode())
    hasher.update("|".join(indexed_evaluation_ids()).encode())
    return hasher.hexdigest()[:16]


@dataclass(frozen=True)
class StoredExperiment:
    status: str
    payload: dict[str, Any] | None = None
    message: str = ""

    @property
    def available(self) -> bool:
        return self.status == STATUS_OK and self.payload is not None

    @property
    def computed_at(self) -> str:
        return str((self.payload or {}).get("computed_at", ""))

    def setups(self) -> list[str]:
        return sorted((self.payload or {}).get("setups", {}))

    def k_values(self) -> list[int]:
        return [int(k) for k in (self.payload or {}).get("k_values", [])]

    def metric(self, setup: str, metric: str, k: int) -> float:
        """``metric`` is "recall" or "ndcg"."""
        key = "recall_at_k" if metric == "recall" else "ndcg_at_k"
        block = (self.payload or {}).get("setups", {}).get(setup, {})
        return float(block.get(key, {}).get(str(k), 0.0))

    def rho(self, setup: str) -> float:
        block = (self.payload or {}).get("setups", {}).get(setup, {})
        return float(block.get("length_bias_rho", 0.0))

    def length(self, setup: str) -> dict[str, Any]:
        return (self.payload or {}).get("setups", {}).get(setup, {}).get("length", {})

    def length_value(self, setup: str, field: str, k: int) -> float:
        return float(self.length(setup).get(field, {}).get(str(k), 0.0))

    def band_counts(self, setup: str, k: int) -> dict[str, int]:
        raw = self.length(setup).get("band_counts_top_k", {}).get(str(k), {})
        return {band: int(raw.get(band, 0)) for band in corpus_spec.BAND_ORDER}

    def band_share(self, setup: str, k: int) -> dict[str, float]:
        counts = self.band_counts(setup, k)
        total = sum(counts.values())
        if not total:
            return {band: 0.0 for band in corpus_spec.BAND_ORDER}
        return {band: (n / total) * 100.0 for band, n in counts.items()}

    def short_relevant_counts(self, setup: str, k: int) -> tuple[int, int]:
        raw = self.length(setup).get("short_relevant_counts", {}).get(str(k), [0, 0])
        return int(raw[0]), int(raw[1])

    def improvements(self, k: int) -> list[dict[str, Any]]:
        return list(
            (self.payload or {}).get("improvement_over_A", {}).get(str(k), [])
        )

    def queries(self, setup: str) -> list[dict[str, Any]]:
        return list(
            (self.payload or {}).get("setups", {}).get(setup, {}).get("queries", [])
        )

    def query_texts(self) -> list[str]:
        for setup in self.setups():
            return [q["query"] for q in self.queries(setup)]
        return []

    def query_for(self, setup: str, query: str) -> dict[str, Any] | None:
        for entry in self.queries(setup):
            if entry["query"] == query:
                return entry
        return None

    def agreements(self) -> list[dict[str, Any]]:
        return list((self.payload or {}).get("ranking_agreement", []))


def load() -> StoredExperiment:
    """Load persisted results, validating freshness."""
    if not RESULTS_PATH.exists():
        return StoredExperiment(
            STATUS_MISSING,
            message=(
                "The local experiment has not been run yet. Run "
                f"`{RUN_COMMAND}` to measure Recall@K and nDCG@10 for all four "
                "configurations. No figures are shown until it has run - none "
                "are stored in the application."
            ),
        )
    try:
        payload = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return StoredExperiment(
            STATUS_UNREADABLE,
            message=f"Stored experiment results could not be read ({exc}). Re-run `{RUN_COMMAND}`.",
        )

    expected = fingerprint(tuple(int(k) for k in payload.get("k_values", [])))
    if payload.get("fingerprint") != expected:
        return StoredExperiment(
            STATUS_STALE,
            payload=payload,
            message=(
                "The stored results were measured on different inputs - the corpus, "
                "the evaluation labels, the embedding model, the K values, or the set "
                "of evaluation documents present in the index have changed since. "
                f"They are not displayed. Re-run `{RUN_COMMAND}`."
            ),
        )
    return StoredExperiment(STATUS_OK, payload=payload)
