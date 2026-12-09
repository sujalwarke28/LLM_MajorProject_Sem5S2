"""Run the local A/B/C/D experiment and persist the measured results.

WHY PERSIST
-----------
Evaluating four configurations over 30 queries and 100 documents takes long
enough that re-running it on every Streamlit rerun would make the Experiment
Lab unusable. This script runs it once and writes the measured output to
``data/_corpus/experiment_results.json``.

This is a cache of a real measurement, not a hardcoded result. Three things
keep it honest:

  * The file records a fingerprint of the corpus, the evaluation dataset, the
    embedding model and the K values. The application recomputes the
    fingerprint on load and refuses to display stale results, offering a
    re-run instead.
  * The file records when it was computed, and the page shows that timestamp.
  * Nothing in the application falls back to a written-in number if the file
    is missing. The page says the experiment has not been run and offers to
    run it.

Usage:
    python scripts/run_experiments.py           # run and write results
    python scripts/run_experiments.py --print   # also print the tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src import corpus_spec, experiment_store
from src import experiment_engine as ee

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
logger = logging.getLogger("run_experiments")

RESULTS_PATH = settings.DATA_DIR / "_corpus" / "experiment_results.json"


#: The writer and the reader share one definition of the fingerprint, so the
#: two cannot drift apart and silently disagree about whether a stored result
#: is still valid.
corpus_fingerprint = experiment_store.fingerprint


def serialise(report: ee.ExperimentReport) -> dict:
    agreements = ee.ranking_agreement(report)
    return {
        "provenance": report.provenance,
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fingerprint": corpus_fingerprint(report.k_values),
        "embedding_model": report.embedding_model,
        "k_values": list(report.k_values),
        "headline_k": ee.HEADLINE_K,
        "recall_min_grade": report.recall_min_grade,
        "n_queries": report.n_queries,
        "n_documents": report.n_documents,
        "corpus_mean_length": round(report.corpus_mean_length, 2),
        "corpus_mean_relevant_length": report.corpus_mean_relevant_length,
        "relevant_length_basis": report.relevant_length_basis,
        "short_threshold": report.short_threshold,
        "is_saturated": report.is_saturated,
        "notes": list(report.notes),
        "length_bias_detail": asdict(report.length_bias_detail),
        "ranking_agreement": [asdict(a) for a in agreements],
        "ranking_agreement_note": ee.describe_ranking_agreement(agreements),
        "discrimination_note": ee.describe_discrimination(report),
        "setups": {
            name: {
                "recall_at_k": {str(k): v for k, v in result.recall_at_k.items()},
                "ndcg_at_k": {str(k): v for k, v in result.ndcg_at_k.items()},
                "length_bias_rho": result.length_bias_rho,
                "length": {
                    "corpus_mean": result.length.corpus_mean,
                    "retrieved_mean": {
                        str(k): v for k, v in result.length.retrieved_mean.items()
                    },
                    "relevant_retrieved_mean": {
                        str(k): v
                        for k, v in result.length.relevant_retrieved_mean.items()
                    },
                    "band_counts_top_k": {
                        str(k): v for k, v in result.length.band_counts_top_k.items()
                    },
                    "short_relevant_found": {
                        str(k): v for k, v in result.length.short_relevant_found.items()
                    },
                    "short_relevant_counts": {
                        str(k): list(v)
                        for k, v in result.length.short_relevant_counts.items()
                    },
                },
                "queries": [
                    {
                        "query": q.query,
                        "topic": q.topic,
                        "breadth": q.breadth,
                        "formatted_query": q.formatted_query,
                        "n_relevant": q.n_relevant,
                        "recall_at_k": {str(k): v for k, v in q.recall_at_k.items()},
                        "ndcg_at_k": {str(k): v for k, v in q.ndcg_at_k.items()},
                        "top_doc_ids": q.ranked_doc_ids[: ee.HEADLINE_K],
                        "top_similarities": [
                            round(s, 6) for s in q.similarities[: ee.HEADLINE_K]
                        ],
                        "top_grades": [
                            q.grade_of(d) for d in q.ranked_doc_ids[: ee.HEADLINE_K]
                        ],
                        "missed_relevant": [
                            {"doc_id": d, "grade": g, "rank": r}
                            for d, g, r in q.missed_relevant()
                        ],
                    }
                    for q in result.query_results
                ],
            }
            for name, result in report.results.items()
        },
        "improvement_over_A": {
            str(k): [
                {
                    "setup": row.setup,
                    "recall_original": row.recall_original,
                    "recall_new": row.recall_new,
                    "recall_improvement_pct": row.recall_improvement_pct,
                    "ndcg_original": row.ndcg_original,
                    "ndcg_new": row.ndcg_new,
                    "ndcg_improvement_pct": row.ndcg_improvement_pct,
                    "improvement_gap_pct_points": row.improvement_gap_pct_points,
                    "ndcg_gains_more": row.ndcg_gains_more,
                }
                for row in report.improvement_rows(k)
            ]
            for k in report.k_values
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local A/B/C/D experiment.")
    parser.add_argument("--print", action="store_true", help="Print the result tables.")
    args = parser.parse_args()

    problems = corpus_spec.validate_corpus()
    if problems:
        for problem in problems:
            logger.error("corpus: %s", problem)
        logger.error("Corpus out of specification; experiment not run.")
        return 1

    started = time.time()
    logger.info("Running A/B/C/D over the labelled query set...")
    report = ee.run_experiment()
    payload = serialise(report)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "%d queries x %d documents x %d setups in %.1fs",
        report.n_queries,
        report.n_documents,
        len(report.results),
        time.time() - started,
    )
    logger.info("wrote %s", RESULTS_PATH.relative_to(settings.PROJECT_ROOT))
    logger.info("fingerprint %s", payload["fingerprint"])

    if args.print:
        k = ee.HEADLINE_K
        print()
        header = f"{'setup':<7}" + "".join(f"R@{kk:<6}" for kk in report.k_values)
        print(header + f"nDCG@{k}   rho")
        for name in sorted(report.results):
            result = report.results[name]
            row = f"{name:<7}"
            for kk in report.k_values:
                row += f"{result.recall_at_k[kk]:<8.3f}"
            row += f"{result.ndcg_at_k[k]:<10.4f}{result.length_bias_rho:+.4f}"
            print(row)
        print()
        for row in report.improvement_rows(k):
            print(
                f"  vs A @{k}  {row.setup}: recall {row.recall_improvement_pct:+6.2f}%"
                f"   nDCG {row.ndcg_improvement_pct:+6.2f}%"
            )
        print()
        for agreement in ee.ranking_agreement(report):
            print("  " + agreement.summary)
        print()
        print("  saturated:", report.is_saturated)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
