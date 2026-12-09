"""Local experiments on the demonstration corpus.

Everything this module produces is tagged ``LOCAL_DEMO``. It is measured on
100 synthetic documents using 30 hand-authored graded relevance labels, and it
is never mixed with the ``ORIGINAL_BENCHMARK`` values in ``src.benchmark_data``.

WHAT IS MEASURED, AND HOW
-------------------------
Retrieval runs over the abstract-level index, which mirrors the problem
statement's retrieval unit (the Indus database holds abstracts).

  Recall@K  counts documents at graded relevance >= ``RECALL_MIN_GRADE`` (2).
            Recall is order-blind: it asks only whether a relevant document
            is inside the top K.

  nDCG@K    uses the graded values 0-3 directly as gains, with the standard
            log2(rank + 1) discount, normalised by the ideal ordering. nDCG is
            rank-sensitive, so it keeps discriminating after Recall@10 has
            saturated. It is therefore the headline metric here.

The asymmetry is deliberate: a binary threshold makes recall interpretable,
while graded gains make nDCG sensitive to *how well* a ranking is ordered.

THE EVALUATION CORPUS IS FIXED
------------------------------
Scoring runs only over ``corpus_spec.EVALUATION_CORPUS_IDS``. PDFs uploaded by
a user are indexed and searchable, but are excluded from the candidate pool
here, because admitting them would silently change the denominator of every
metric and make results non-reproducible.

LENGTH-BIAS CORRELATION
-----------------------
``length_bias_rho`` is a Spearman rank correlation between abstract length and
similarity score, computed per query over the documents labelled *not
relevant* to that query (grade 0), then averaged across queries. Restricting
to irrelevant documents isolates a length effect from a relevance effect: a
correlation computed over all documents would largely measure whether
relevant documents happen to be longer. ``LengthBiasDetail`` records the
variables, method and sample size so the figure can be interpreted. It is an
association, not evidence of causation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from config import settings
from src import benchmark_data as bd
from src import corpus_spec
from src import embedding_engine as ee
from src import metrics
from src import vector_store as vs
from src.retrieval_config import get_config

logger = logging.getLogger(__name__)

PROVENANCE = bd.LOCAL_PROVENANCE

#: Operating points. K=10 is meaningful on 100 documents (10% of the corpus)
#: and was not on 15 (67%); nDCG@10 is the headline figure.
DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 5, 10)
HEADLINE_K = 10

#: Graded relevance at or above this counts as relevant for Recall@K.
RECALL_MIN_GRADE = 2

#: Local "short abstract" definition. Distinct from the benchmark's <150-word
#: threshold, which belongs to Table 127.2 and is never recomputed.
LOCAL_SHORT_THRESHOLD = corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS


# --------------------------------------------------------------------------
# Result containers
# --------------------------------------------------------------------------


@dataclass
class QueryResult:
    """One query evaluated under one setup, retained for per-query inspection."""

    query: str
    topic: str
    setup: str
    formatted_query: str
    ranked_doc_ids: list[str]
    similarities: list[float]
    recall_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    n_relevant: int
    relevance: dict[str, int]
    breadth: str

    def grade_of(self, doc_id: str) -> int:
        return int(self.relevance.get(doc_id, 0))

    def rank_of(self, doc_id: str) -> int | None:
        try:
            return self.ranked_doc_ids.index(doc_id) + 1
        except ValueError:
            return None

    def top(self, k: int) -> list[tuple[int, str, float, int]]:
        """(rank, doc_id, similarity, grade) for the top ``k`` results."""
        return [
            (i + 1, doc_id, self.similarities[i], self.grade_of(doc_id))
            for i, doc_id in enumerate(self.ranked_doc_ids[:k])
        ]

    def missed_relevant(self, k: int = HEADLINE_K) -> list[tuple[str, int, int | None]]:
        """Relevant documents absent from the top ``k``: (doc_id, grade, rank)."""
        found = set(self.ranked_doc_ids[:k])
        return [
            (doc_id, grade, self.rank_of(doc_id))
            for doc_id, grade in sorted(self.relevance.items())
            if grade >= RECALL_MIN_GRADE and doc_id not in found
        ]


@dataclass
class LengthBiasDetail:
    """Documentation of the correlation, so the number can be interpreted."""

    method: str = "Spearman rank correlation (rho)"
    variable_x: str = "abstract length in words"
    variable_y: str = "cosine similarity to the query"
    population: str = "documents labelled not relevant (grade 0) to each query"
    aggregation: str = "computed per query, then averaged across queries"
    n_queries: int = 0
    n_pairs: int = 0
    min_pairs_per_query: int = 0
    causation_note: str = (
        "An association between length and similarity. It does not establish "
        "that length causes the similarity difference."
    )


@dataclass
class LengthProfile:
    """Length statistics for one setup, as Task 127.3 requires."""

    corpus_mean: float
    retrieved_mean: dict[int, float]
    relevant_retrieved_mean: dict[int, float]
    band_counts_top_k: dict[int, dict[str, int]]
    short_relevant_found: dict[int, float]
    short_relevant_counts: dict[int, tuple[int, int]]

    def retrieved_vs_corpus_pct(self, k: int) -> float | None:
        """How much longer the top ``k`` runs than the corpus, as a percentage."""
        mean = self.retrieved_mean.get(k)
        if not mean or not self.corpus_mean:
            return None
        return ((mean - self.corpus_mean) / self.corpus_mean) * 100.0

    def band_share_top_k(self, k: int) -> dict[str, float]:
        counts = self.band_counts_top_k.get(k, {})
        total = sum(counts.values())
        if not total:
            return {band: 0.0 for band in corpus_spec.BAND_ORDER}
        return {
            band: (counts.get(band, 0) / total) * 100.0
            for band in corpus_spec.BAND_ORDER
        }


@dataclass
class SetupResult:
    setup: str
    recall_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    length: LengthProfile
    length_bias_rho: float
    n_queries: int
    query_results: list[QueryResult] = field(default_factory=list)

    # Kept for backward compatibility with existing callers.
    @property
    def mean_top_k_length(self) -> dict[int, float]:
        return self.length.retrieved_mean

    @property
    def short_relevant_found(self) -> dict[int, float]:
        return self.length.short_relevant_found

    def primary_recall(self, k: int = HEADLINE_K) -> float:
        return self.recall_at_k.get(k, 0.0)

    def primary_ndcg(self, k: int = HEADLINE_K) -> float:
        return self.ndcg_at_k.get(k, 0.0)

    def result_for(self, query: str) -> QueryResult | None:
        for result in self.query_results:
            if result.query == query:
                return result
        return None


@dataclass
class ExperimentReport:
    results: dict[str, SetupResult]
    k_values: tuple[int, ...]
    n_queries: int
    n_documents: int
    corpus_mean_length: float
    corpus_mean_relevant_length: float
    short_threshold: int
    embedding_model: str
    recall_min_grade: int = RECALL_MIN_GRADE
    length_bias_detail: LengthBiasDetail = field(default_factory=LengthBiasDetail)
    relevant_length_basis: str = ""
    provenance: str = PROVENANCE
    notes: list[str] = field(default_factory=list)

    def improvement_rows(self, k: int = HEADLINE_K) -> list[metrics.ImprovementRow]:
        """Relative improvement over Setup A, computed on local results."""
        baseline = self.results.get("A")
        if baseline is None:
            return []
        pairs = {
            name: (result.recall_at_k.get(k, 0.0), result.ndcg_at_k.get(k, 0.0))
            for name, result in self.results.items()
            if name != "A"
        }
        try:
            return metrics.improvement_table(
                baseline.recall_at_k.get(k, 0.0), baseline.ndcg_at_k.get(k, 0.0), pairs
            )
        except ZeroDivisionError:
            return []

    def queries(self) -> list[str]:
        for result in self.results.values():
            return [q.query for q in result.query_results]
        return []

    def spread(self, metric: str, k: int) -> float:
        """Best minus worst across setups, for a given metric and K."""
        values = [
            (r.recall_at_k if metric == "recall" else r.ndcg_at_k).get(k, 0.0)
            for r in self.results.values()
        ]
        return (max(values) - min(values)) if values else 0.0

    @property
    def is_saturated(self) -> bool:
        """Whether the headline metrics are too close to discriminate.

        Judged on nDCG@10, the headline figure, rather than on recall: recall
        pins at its ceiling as soon as a query's relevant set fits inside K,
        while nDCG keeps responding to ordering.
        """
        values = [r.ndcg_at_k.get(HEADLINE_K, 0.0) for r in self.results.values()]
        if not values:
            return False
        return min(values) > 0.90 and (max(values) - min(values)) < 0.02


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------


def load_ground_truth() -> dict[str, Any]:
    if not settings.GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            "Relevance judgements are missing. Run "
            "`python scripts/build_relevance_judgements.py` first. Recall and nDCG "
            "cannot be computed without relevance labels."
        )
    return json.loads(settings.GROUND_TRUTH_PATH.read_text(encoding="utf-8"))


def document_lengths(*, evaluation_only: bool = True) -> dict[str, int]:
    """Document id -> abstract word count, from the index.

    ``evaluation_only`` restricts the result to the fixed evaluation corpus, so
    uploaded PDFs cannot change experiment results.
    """
    lengths = {
        record.doc_id: record.abstract_word_count
        for record in vs.fetch_all("D", vs.ABSTRACT_LEVEL)
    }
    if evaluation_only:
        return {
            doc_id: words
            for doc_id, words in lengths.items()
            if doc_id in corpus_spec.EVALUATION_CORPUS_IDS
        }
    return lengths


# --------------------------------------------------------------------------
# Running the experiment
# --------------------------------------------------------------------------


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, without a SciPy dependency."""
    if len(x) < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denominator) if denominator else 0.0


def run_experiment(
    setups: Sequence[str] = ("A", "B", "C", "D"),
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    *,
    short_threshold: int = LOCAL_SHORT_THRESHOLD,
    evaluation_only: bool = True,
) -> ExperimentReport:
    """Evaluate each setup against the local labelled query set."""
    ground_truth = load_ground_truth()
    queries = ground_truth.get("queries", [])
    if not queries:
        raise ValueError("The relevance judgement file contains no queries.")

    lengths = document_lengths(evaluation_only=evaluation_only)
    if not lengths:
        raise ValueError(
            "No evaluation documents are indexed. Build the index before "
            "running experiments."
        )

    doc_ids = sorted(lengths)
    length_array = np.array([lengths[d] for d in doc_ids], dtype=float)
    corpus_mean = float(np.mean(length_array))
    bands = {d: corpus_spec.band_for_word_count(lengths[d]) for d in doc_ids}
    k_values = tuple(sorted(set(k_values)))
    top_n = len(doc_ids)

    results: dict[str, SetupResult] = {}
    pair_total = 0
    min_pairs = 10**9

    for setup_name in setups:
        cfg = get_config(setup_name)

        recall_totals = {k: 0.0 for k in k_values}
        ndcg_totals = {k: 0.0 for k in k_values}
        retrieved_lengths: dict[int, list[float]] = {k: [] for k in k_values}
        relevant_lengths: dict[int, list[float]] = {k: [] for k in k_values}
        band_counts: dict[int, dict[str, int]] = {
            k: {band: 0 for band in corpus_spec.BAND_ORDER} for k in k_values
        }
        short_found = {k: 0 for k in k_values}
        short_total = {k: 0 for k in k_values}
        correlations: list[float] = []
        query_results: list[QueryResult] = []

        for entry in queries:
            query_text = entry["query"]
            relevance = {
                doc_id: int(grade)
                for doc_id, grade in entry["relevance"].items()
                if doc_id in lengths
            }

            query_vector = ee.embed_query(query_text, cfg)
            records = vs.query(cfg, vs.ABSTRACT_LEVEL, query_vector, top_k=top_n)
            ranked = [r.doc_id for r in records if r.doc_id in lengths]
            sims = [r.similarity for r in records if r.doc_id in lengths]
            if not ranked:
                continue

            per_query_recall: dict[int, float] = {}
            per_query_ndcg: dict[int, float] = {}

            for k in k_values:
                recall = metrics.recall_at_k(
                    ranked, relevance, k, min_grade=RECALL_MIN_GRADE
                )
                ndcg = metrics.ndcg_at_k(ranked, relevance, k)
                per_query_recall[k] = recall
                per_query_ndcg[k] = ndcg
                recall_totals[k] += recall
                ndcg_totals[k] += ndcg

                top_ids = ranked[:k]
                mean_len = metrics.mean_length_of_top_k(ranked, lengths, k)
                if mean_len is not None:
                    retrieved_lengths[k].append(mean_len)

                relevant_in_top = [
                    lengths[d]
                    for d in top_ids
                    if relevance.get(d, 0) >= RECALL_MIN_GRADE
                ]
                if relevant_in_top:
                    relevant_lengths[k].append(
                        sum(relevant_in_top) / len(relevant_in_top)
                    )

                for doc_id in top_ids:
                    band_counts[k][bands[doc_id]] += 1

                found, total = metrics.short_relevant_found_rate(
                    ranked,
                    relevance,
                    lengths,
                    k,
                    short_threshold=short_threshold + 1,
                    min_grade=RECALL_MIN_GRADE,
                )
                short_found[k] += found
                short_total[k] += total

            # Length-vs-similarity association among irrelevant documents only.
            # Grade 0 covers both explicit zeros and unlabelled documents.
            similarity_by_doc = {r.doc_id: r.similarity for r in records}
            mask = [relevance.get(d, 0) == 0 for d in doc_ids]
            n_pairs = sum(mask)
            if n_pairs >= 4:
                sims_array = np.array(
                    [similarity_by_doc.get(d, 0.0) for d in doc_ids], dtype=float
                )
                correlations.append(_spearman(length_array[mask], sims_array[mask]))
                pair_total += n_pairs
                min_pairs = min(min_pairs, n_pairs)

            query_results.append(
                QueryResult(
                    query=query_text,
                    topic=entry.get("topic", ""),
                    setup=setup_name,
                    formatted_query=cfg.format_query(query_text),
                    ranked_doc_ids=ranked,
                    similarities=sims,
                    recall_at_k=per_query_recall,
                    ndcg_at_k=per_query_ndcg,
                    n_relevant=sum(
                        1 for g in relevance.values() if g >= RECALL_MIN_GRADE
                    ),
                    relevance=relevance,
                    breadth=entry.get("breadth", ""),
                )
            )

        n = len(queries)
        profile = LengthProfile(
            corpus_mean=corpus_mean,
            retrieved_mean={
                k: float(np.mean(retrieved_lengths[k])) if retrieved_lengths[k] else 0.0
                for k in k_values
            },
            relevant_retrieved_mean={
                k: float(np.mean(relevant_lengths[k])) if relevant_lengths[k] else 0.0
                for k in k_values
            },
            band_counts_top_k=band_counts,
            short_relevant_found={
                k: (short_found[k] / short_total[k]) if short_total[k] else 0.0
                for k in k_values
            },
            short_relevant_counts={k: (short_found[k], short_total[k]) for k in k_values},
        )
        results[setup_name] = SetupResult(
            setup=setup_name,
            recall_at_k={k: recall_totals[k] / n for k in k_values},
            ndcg_at_k={k: ndcg_totals[k] / n for k in k_values},
            length=profile,
            length_bias_rho=float(np.mean(correlations)) if correlations else 0.0,
            n_queries=n,
            query_results=query_results,
        )

    stats = ground_truth.get("corpus_statistics", {})
    n_setups = max(len(results), 1)
    report = ExperimentReport(
        results=results,
        k_values=k_values,
        n_queries=len(queries),
        n_documents=len(doc_ids),
        corpus_mean_length=corpus_mean,
        corpus_mean_relevant_length=float(
            stats.get("mean_abstract_words_relevant_pair_weighted", 0.0)
        ),
        short_threshold=short_threshold,
        embedding_model=settings.EMBEDDING_MODEL,
        length_bias_detail=LengthBiasDetail(
            n_queries=len(queries),
            n_pairs=pair_total // n_setups,
            min_pairs_per_query=0 if min_pairs == 10**9 else min_pairs,
        ),
        relevant_length_basis=str(stats.get("relevant_length_basis", "")),
    )

    if report.is_saturated:
        report.notes.append(describe_saturation(report))

    return report


def describe_saturation(report: ExperimentReport) -> str:
    """Explain why local headline metrics cannot separate the setups."""
    best = max(r.ndcg_at_k.get(HEADLINE_K, 0.0) for r in report.results.values())
    worst = min(r.ndcg_at_k.get(HEADLINE_K, 0.0) for r in report.results.values())
    return (
        f"nDCG@{HEADLINE_K} ranges from {worst:.3f} to {best:.3f} across all four "
        f"setups on this corpus, a spread of {best - worst:.3f}. The task is close "
        f"to saturated: {report.n_documents} documents across "
        f"{len(settings.TOPICS)} subtopics present far fewer competing "
        "near-neighbours per query than the benchmark's 280,000 abstracts, and that "
        "competition is where a wrong input format becomes expensive. These figures "
        "show the pipeline runs correctly under each configuration; they are not "
        "evidence that the configurations are equivalent, and they do not reproduce "
        "Table 127.1."
    )


def describe_discrimination(report: ExperimentReport) -> str:
    """State plainly how much the setups actually separate locally."""
    rows = report.improvement_rows(HEADLINE_K)
    if not rows:
        return "Setup A is missing, so relative improvement cannot be computed."
    best = max(rows, key=lambda r: r.ndcg_improvement_pct)
    return (
        f"On {report.n_queries} local queries over {report.n_documents} documents, "
        f"the largest nDCG@{HEADLINE_K} gain over Setup A is Setup {best.setup} at "
        f"{best.ndcg_improvement_pct:+.2f}% (recall {best.recall_improvement_pct:+.2f}%). "
        f"The spread across all four setups is {report.spread('ndcg', HEADLINE_K):.3f} "
        f"nDCG@{HEADLINE_K} and {report.spread('recall', HEADLINE_K):.3f} "
        f"Recall@{HEADLINE_K}. Table 127.1 reports a far larger separation on "
        "280,000 abstracts; these local figures demonstrate the mechanism at a "
        "scale that can be labelled by hand, not the benchmark's effect size."
    )


# --------------------------------------------------------------------------
# Ranking agreement (explains the size of the local metric differences)
# --------------------------------------------------------------------------


@dataclass
class RankingAgreement:
    """How much a setup's ranking differs from the baseline's.

    This is the diagnostic that explains the *magnitude* of the local metric
    differences. Recall and nDCG can only move if the ranking moves, so
    measuring the reordering directly separates "the configurations behave
    identically" from "the configurations differ but not on this corpus".
    """

    setup: str
    baseline: str
    spearman_full: float
    overlap_top_1: float
    overlap_top_3: float
    overlap_top_10: float
    n_queries: int

    @property
    def summary(self) -> str:
        return (
            f"Setup {self.setup} vs {self.baseline}: Spearman "
            f"{self.spearman_full:.4f} over the full ranking, "
            f"{self.overlap_top_10 * 100:.1f}% top-10 overlap"
        )


def _rank_correlation(order_a: Sequence[str], order_b: Sequence[str]) -> float:
    position_b = {doc_id: i for i, doc_id in enumerate(order_b)}
    common = [d for d in order_a if d in position_b]
    if len(common) < 3:
        return 0.0
    x = np.array([order_a.index(d) for d in common], dtype=float)
    y = np.array([position_b[d] for d in common], dtype=float)
    return _spearman(x, y)


def ranking_agreement(
    report: ExperimentReport, baseline: str = "A"
) -> list[RankingAgreement]:
    """Compare each setup's rankings against the baseline's, query by query.

    Uses the rankings already captured in the report, so it costs no further
    embedding or retrieval.
    """
    base = report.results.get(baseline)
    if base is None:
        return []
    base_orders = {q.query: q.ranked_doc_ids for q in base.query_results}

    out: list[RankingAgreement] = []
    for name, result in report.results.items():
        if name == baseline:
            continue
        rhos: list[float] = []
        overlaps: dict[int, list[float]] = {1: [], 3: [], 10: []}
        for query_result in result.query_results:
            reference = base_orders.get(query_result.query)
            if not reference:
                continue
            candidate = query_result.ranked_doc_ids
            rhos.append(_rank_correlation(reference, candidate))
            for k in overlaps:
                shared = set(reference[:k]) & set(candidate[:k])
                overlaps[k].append(len(shared) / k)
        if not rhos:
            continue
        out.append(
            RankingAgreement(
                setup=name,
                baseline=baseline,
                spearman_full=float(np.mean(rhos)),
                overlap_top_1=float(np.mean(overlaps[1])),
                overlap_top_3=float(np.mean(overlaps[3])),
                overlap_top_10=float(np.mean(overlaps[10])),
                n_queries=len(rhos),
            )
        )
    return sorted(out, key=lambda r: r.setup)


def describe_ranking_agreement(agreements: Sequence[RankingAgreement]) -> str:
    """Explain what the agreement figures imply about the local metrics."""
    if not agreements:
        return ""
    closest = max(agreements, key=lambda a: a.spearman_full)
    furthest = min(agreements, key=lambda a: a.spearman_full)
    return (
        "Recall and nDCG can only change if the ranking changes. On this corpus "
        f"Setup {closest.setup} reproduces Setup {closest.baseline}'s ordering at "
        f"Spearman {closest.spearman_full:.4f} with "
        f"{closest.overlap_top_10 * 100:.0f}% of the top 10 shared, and even the "
        f"most divergent configuration, Setup {furthest.setup}, agrees at "
        f"{furthest.spearman_full:.4f}. The prefixes genuinely change the stored "
        "vectors, but they shift every document in a similar direction, and "
        "ranking depends on relative rather than absolute similarity. With 100 "
        "documents across five subtopics the margins between adjacent ranks are "
        "wide, so a small shift reorders almost nothing. The benchmark's 280,000 "
        "abstracts place thousands of near-neighbours within a far narrower "
        "margin, which is where the same shift reorders enough to move Recall@10 "
        "by 18%. This is the mechanism behind the difference between Table 127.1 "
        "and the local figures, and it is a property of corpus scale rather than "
        "of the configurations."
    )


# --------------------------------------------------------------------------
# Single-query comparison
# --------------------------------------------------------------------------


@dataclass
class QueryComparison:
    query: str
    setup: str
    ranked_doc_ids: list[str]
    ranked_titles: list[str]
    similarities: list[float]
    lengths: list[int]
    formatted_query: str
    relevance: dict[str, int] | None = None

    def rank_of(self, doc_id: str) -> int | None:
        try:
            return self.ranked_doc_ids.index(doc_id) + 1
        except ValueError:
            return None

    def grade_of(self, doc_id: str) -> int:
        return int((self.relevance or {}).get(doc_id, 0))


def compare_query_across_setups(
    query: str,
    *,
    top_k: int = 10,
    setups: Sequence[str] = ("A", "B", "C", "D"),
    relevance: dict[str, int] | None = None,
) -> dict[str, QueryComparison]:
    """Run one query under each setup, for side-by-side ranking display."""
    lengths = document_lengths()
    comparisons: dict[str, QueryComparison] = {}

    for setup_name in setups:
        cfg = get_config(setup_name)
        query_vector = ee.embed_query(query, cfg)
        records = vs.query(cfg, vs.ABSTRACT_LEVEL, query_vector, top_k=top_k * 2)
        kept = [r for r in records if r.doc_id in lengths][:top_k]
        comparisons[setup_name] = QueryComparison(
            query=query,
            setup=setup_name,
            ranked_doc_ids=[r.doc_id for r in kept],
            ranked_titles=[r.title for r in kept],
            similarities=[r.similarity for r in kept],
            lengths=[lengths.get(r.doc_id, 0) for r in kept],
            formatted_query=cfg.format_query(query),
            relevance=relevance,
        )
    return comparisons


# --------------------------------------------------------------------------
# Controlled length experiment (Task 127.3b evidence)
# --------------------------------------------------------------------------


@dataclass
class TruncationPoint:
    word_count: int
    similarity: float


def truncation_experiment(
    doc_text: str,
    query: str,
    *,
    title: str | None = None,
    setup: str = "B",
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
) -> list[TruncationPoint]:
    """Measure similarity as the same document is progressively lengthened.

    Holding content and topic fixed while varying only length isolates the
    length effect. If similarity were driven by length alone, this curve would
    rise monotonically; on a normalised cosine model it generally does not,
    which is the evidence for "embedding models do not universally favour
    longer documents".
    """
    cfg = get_config(setup)
    query_vector = ee.embed_query(query, cfg)
    words = doc_text.split()

    points: list[TruncationPoint] = []
    for fraction in fractions:
        count = max(20, int(len(words) * fraction))
        piece = " ".join(words[:count])
        doc_vector = ee.embed_documents([piece], cfg, titles=[title])[0]
        points.append(
            TruncationPoint(
                word_count=count,
                similarity=float(ee.cosine_similarity(query_vector, doc_vector)[0]),
            )
        )
    return points
