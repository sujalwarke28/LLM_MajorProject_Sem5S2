"""Author the evaluation dataset for the local demonstration corpus.

WHY THIS FILE EXISTS
--------------------
Recall@K and nDCG@K are defined only against known relevance labels. Problem
Statement 127 reports metrics over 300 benchmark queries whose judgements we
do not possess, so those numbers cannot be recomputed here. To report *any*
retrieval metric on the local 100-document corpus, we must supply our own
labels - and say plainly that we did.

These judgements are HAND-AUTHORED by the project. They are an input to local
evaluation, never a reproduction of the original benchmark.

INDEPENDENCE FROM THE RETRIEVAL CONFIGURATIONS
----------------------------------------------
Labels were assigned by reading each document's title, abstract and keywords
and judging topical relevance to the query. No retrieval was run while
labelling, and this module imports neither the embedding engine nor the
vector store - a property the test suite asserts, so the independence cannot
quietly lapse. Assigning relevance from what a configuration retrieves would
make the comparison between configurations circular and meaningless.

GRADED RELEVANCE SCALE
    3 = highly relevant   - the document is squarely about the query
    2 = relevant          - substantively addresses the query
    1 = partially relevant- touches the query or supplies related context
    0 = not relevant

    Recall counts documents at grade >= 2 (RECALL_MIN_GRADE).
    nDCG uses the graded values 0-3 directly as gains.

A document absent from a query's mapping is grade 0. Some zeros are recorded
explicitly as deliberate negative anchors - documents a keyword-matching
system might plausibly surface and that a reader would reject.

RELEVANT-SET SIZE IS DELIBERATELY VARIED
----------------------------------------
Recall@10 saturates at 1.0 for every configuration if each query has few
relevant documents, because a competent retriever puts all of them in the top
ten and the metric stops discriminating. The query set therefore mixes narrow
queries (4-6 documents at grade >= 2, where Recall@10 = 1.0 is attainable)
with broad queries (10-13 at grade >= 2, where Recall@10 is structurally
capped below 1.0 and must discriminate). nDCG@10 remains rank-sensitive in
both cases, which is why it is the headline metric.

Usage:
    python scripts/build_relevance_judgements.py
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src import corpus_spec

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger("build_relevance_judgements")

RECALL_MIN_GRADE = 2
QUERY_WORD_RANGE = (3, 6)
MIN_RELEVANT_PER_QUERY = 4
GRADE_SCALE = {
    "3": "highly relevant - squarely about the query",
    "2": "relevant - substantively addresses the query",
    "1": "partially relevant - touches the query or gives related context",
    "0": "not relevant",
}

# (query, topic, {doc_id: grade})
JUDGEMENTS: tuple[tuple[str, str, dict[str, int]], ...] = (
    # ------------------------------------------------ soil salinity
    (
        "salt tolerant rice varieties",
        "soil_salinity",
        {
            "AGRI-002": 3, "AGRI-029": 3,
            "AGRI-017": 2, "AGRI-021": 2, "AGRI-030": 2,
            "AGRI-001": 1, "AGRI-024": 1, "AGRI-013": 1,
            "AGRI-018": 0, "AGRI-061": 0,
        },
    ),
    (
        "soil salinity measurement and mapping",
        "soil_salinity",
        {
            "AGRI-016": 3, "AGRI-020": 3,
            "AGRI-032": 2, "AGRI-003": 2, "AGRI-064": 2,
            "AGRI-001": 1, "AGRI-026": 1, "AGRI-031": 1,
            "AGRI-086": 0, "AGRI-074": 0,
        },
    ),
    (
        "sodic soil reclamation gypsum",
        "soil_salinity",
        {
            "AGRI-018": 3, "AGRI-032": 3,
            "AGRI-023": 2, "AGRI-003": 2, "AGRI-028": 2,
            "AGRI-027": 1, "AGRI-031": 1, "AGRI-020": 1,
            "AGRI-035": 0,
        },
    ),
    (
        "salinity effects on crop yield",
        "soil_salinity",
        {
            "AGRI-001": 3, "AGRI-025": 3,
            "AGRI-019": 2, "AGRI-030": 2, "AGRI-024": 2, "AGRI-002": 2,
            "AGRI-003": 2, "AGRI-022": 2, "AGRI-026": 2, "AGRI-028": 2,
            "AGRI-032": 2, "AGRI-021": 2,
            "AGRI-016": 1, "AGRI-020": 1, "AGRI-027": 1, "AGRI-031": 1,
            "AGRI-017": 1, "AGRI-029": 1, "AGRI-064": 1,
            "AGRI-086": 0, "AGRI-092": 0,
        },
    ),
    (
        "drainage of waterlogged saline land",
        "soil_salinity",
        {
            "AGRI-027": 3,
            "AGRI-031": 2, "AGRI-003": 2, "AGRI-022": 2, "AGRI-032": 2,
            "AGRI-018": 1, "AGRI-026": 1, "AGRI-061": 1, "AGRI-060": 1,
            "AGRI-035": 0,
        },
    ),
    # ------------------------------------------------ drought resistance
    (
        "drought resistant wheat breeding",
        "drought_resistance",
        {
            "AGRI-004": 3, "AGRI-048": 3,
            "AGRI-046": 2, "AGRI-043": 2, "AGRI-035": 2,
            "AGRI-033": 1, "AGRI-041": 1, "AGRI-038": 1, "AGRI-019": 1,
            "AGRI-057": 0,
        },
    ),
    (
        "stomatal response to water deficit",
        "drought_resistance",
        {
            "AGRI-034": 3, "AGRI-047": 3,
            "AGRI-042": 2, "AGRI-005": 2, "AGRI-024": 2,
            "AGRI-041": 1, "AGRI-033": 1, "AGRI-035": 1,
            "AGRI-061": 0,
        },
    ),
    (
        "drought phenotyping and screening methods",
        "drought_resistance",
        {
            "AGRI-043": 3, "AGRI-035": 3,
            "AGRI-046": 2, "AGRI-042": 2, "AGRI-041": 2,
            "AGRI-034": 1, "AGRI-004": 1, "AGRI-017": 1,
            "AGRI-052": 0,
        },
    ),
    (
        "water stress and crop productivity",
        "drought_resistance",
        {
            "AGRI-005": 3, "AGRI-040": 3,
            "AGRI-034": 2, "AGRI-037": 2, "AGRI-036": 2, "AGRI-044": 2,
            "AGRI-048": 2, "AGRI-033": 2, "AGRI-042": 2, "AGRI-047": 2,
            "AGRI-049": 2, "AGRI-080": 2,
            "AGRI-004": 1, "AGRI-038": 1, "AGRI-041": 1, "AGRI-043": 1,
            "AGRI-006": 1, "AGRI-012": 1, "AGRI-081": 1,
            "AGRI-086": 0, "AGRI-089": 0,
        },
    ),
    (
        "rainfed farming adaptation strategies",
        "drought_resistance",
        {
            "AGRI-049": 3, "AGRI-006": 3,
            "AGRI-036": 2, "AGRI-038": 2, "AGRI-039": 2, "AGRI-044": 2,
            "AGRI-045": 2, "AGRI-040": 2, "AGRI-080": 2, "AGRI-012": 2,
            "AGRI-005": 1, "AGRI-033": 1, "AGRI-046": 1, "AGRI-083": 1,
            "AGRI-070": 1,
            "AGRI-050": 0, "AGRI-058": 0,
        },
    ),
    # ------------------------------------------------ irrigation
    (
        "drip irrigation water saving",
        "irrigation",
        {
            "AGRI-007": 3, "AGRI-050": 3,
            "AGRI-058": 2, "AGRI-065": 2, "AGRI-066": 2,
            "AGRI-053": 1, "AGRI-054": 1, "AGRI-008": 1, "AGRI-051": 1,
            "AGRI-087": 0,
        },
    ),
    (
        "smart irrigation sensors scheduling",
        "irrigation",
        {
            "AGRI-008": 3, "AGRI-062": 3,
            "AGRI-051": 2, "AGRI-055": 2, "AGRI-059": 2, "AGRI-058": 2,
            "AGRI-007": 1, "AGRI-050": 1, "AGRI-037": 1,
            "AGRI-018": 0,
        },
    ),
    (
        "groundwater depletion management",
        "irrigation",
        {
            "AGRI-009": 3, "AGRI-052": 3,
            "AGRI-056": 2, "AGRI-063": 2, "AGRI-060": 2,
            "AGRI-026": 1, "AGRI-031": 1, "AGRI-066": 1,
            "AGRI-086": 0,
        },
    ),
    (
        "canal water distribution equity",
        "irrigation",
        {
            "AGRI-061": 3,
            "AGRI-060": 2, "AGRI-031": 2, "AGRI-056": 2,
            "AGRI-063": 1, "AGRI-009": 1, "AGRI-065": 1,
            "AGRI-035": 0,
        },
    ),
    (
        "irrigation water quality and salinity",
        "irrigation",
        {
            "AGRI-064": 3, "AGRI-022": 3,
            "AGRI-057": 2, "AGRI-060": 2, "AGRI-032": 2, "AGRI-003": 2,
            "AGRI-026": 1, "AGRI-031": 1, "AGRI-053": 1,
            "AGRI-089": 0,
        },
    ),
    # ------------------------------------------------ crop productivity
    (
        "nitrogen use efficiency",
        "crop_productivity",
        {
            "AGRI-067": 3, "AGRI-071": 3,
            "AGRI-011": 2, "AGRI-053": 2, "AGRI-082": 2,
            "AGRI-073": 1, "AGRI-075": 1, "AGRI-078": 1, "AGRI-074": 1,
            "AGRI-086": 0,
        },
    ),
    (
        "yield gap analysis",
        "crop_productivity",
        {
            "AGRI-072": 3, "AGRI-068": 3,
            "AGRI-076": 2, "AGRI-025": 2, "AGRI-010": 2, "AGRI-083": 2,
            "AGRI-081": 1, "AGRI-082": 1, "AGRI-040": 1,
            "AGRI-050": 0,
        },
    ),
    (
        "micronutrient deficiency in crops",
        "crop_productivity",
        {
            "AGRI-075": 3,
            "AGRI-011": 2, "AGRI-078": 2, "AGRI-071": 2,
            "AGRI-079": 1, "AGRI-082": 1, "AGRI-073": 1,
            "AGRI-061": 0,
        },
    ),
    (
        "factors affecting crop productivity",
        "crop_productivity",
        {
            "AGRI-010": 3, "AGRI-083": 3,
            "AGRI-072": 2, "AGRI-076": 2, "AGRI-011": 2, "AGRI-071": 2,
            "AGRI-078": 2, "AGRI-082": 2, "AGRI-068": 2, "AGRI-081": 2,
            "AGRI-080": 2, "AGRI-012": 2, "AGRI-025": 2,
            "AGRI-005": 1, "AGRI-049": 1, "AGRI-070": 1, "AGRI-074": 1,
            "AGRI-079": 1,
            "AGRI-086": 0, "AGRI-050": 0,
        },
    ),
    (
        "heat stress and grain filling",
        "crop_productivity",
        {
            "AGRI-077": 3, "AGRI-069": 3,
            "AGRI-012": 2, "AGRI-048": 2, "AGRI-073": 2,
            "AGRI-080": 1, "AGRI-005": 1,
            "AGRI-052": 0,
        },
    ),
    # ------------------------------------------------ pest resistance
    (
        "pest resistant rice varieties",
        "pest_resistance",
        {
            "AGRI-013": 3, "AGRI-084": 3,
            "AGRI-088": 2, "AGRI-091": 2, "AGRI-098": 2,
            "AGRI-093": 1, "AGRI-096": 1, "AGRI-002": 1,
            "AGRI-050": 0,
        },
    ),
    (
        "biological control natural enemies",
        "pest_resistance",
        {
            "AGRI-015": 3, "AGRI-090": 3,
            "AGRI-086": 2, "AGRI-095": 2, "AGRI-099": 2,
            "AGRI-014": 1, "AGRI-100": 1, "AGRI-085": 1,
            "AGRI-018": 0,
        },
    ),
    (
        "resistance durability and gene pyramiding",
        "pest_resistance",
        {
            "AGRI-091": 3, "AGRI-088": 3,
            "AGRI-096": 2, "AGRI-013": 2, "AGRI-098": 2, "AGRI-093": 2,
            "AGRI-084": 1, "AGRI-087": 1, "AGRI-029": 1,
            "AGRI-051": 0,
        },
    ),
    (
        "integrated pest management adoption",
        "pest_resistance",
        {
            "AGRI-014": 3, "AGRI-094": 3,
            "AGRI-100": 2, "AGRI-085": 2, "AGRI-089": 2, "AGRI-090": 2,
            "AGRI-015": 2, "AGRI-098": 2, "AGRI-092": 2, "AGRI-099": 2,
            "AGRI-013": 1, "AGRI-086": 1, "AGRI-087": 1, "AGRI-096": 1,
            "AGRI-097": 1,
            "AGRI-018": 0, "AGRI-050": 0,
        },
    ),
    (
        "pest monitoring and surveillance",
        "pest_resistance",
        {
            "AGRI-092": 3, "AGRI-097": 3,
            "AGRI-089": 2, "AGRI-087": 2, "AGRI-085": 2, "AGRI-014": 2,
            "AGRI-086": 1, "AGRI-098": 1, "AGRI-094": 1,
            "AGRI-018": 0,
        },
    ),
    # ------------------------------------------------ cross-topic
    (
        "water use efficiency",
        "cross_topic",
        {
            "AGRI-042": 3, "AGRI-040": 3,
            "AGRI-007": 2, "AGRI-037": 2, "AGRI-005": 2, "AGRI-066": 2,
            "AGRI-054": 2, "AGRI-055": 2, "AGRI-044": 2, "AGRI-036": 2,
            "AGRI-004": 2,
            "AGRI-050": 1, "AGRI-008": 1, "AGRI-051": 1, "AGRI-049": 1,
            "AGRI-058": 1, "AGRI-065": 1,
            "AGRI-086": 0, "AGRI-018": 0,
        },
    ),
    (
        "sustainable farming practices",
        "cross_topic",
        {
            "AGRI-006": 3,
            "AGRI-015": 2, "AGRI-049": 2, "AGRI-044": 2, "AGRI-009": 2,
            "AGRI-078": 2, "AGRI-082": 2, "AGRI-003": 2, "AGRI-100": 2,
            "AGRI-090": 2, "AGRI-070": 2, "AGRI-074": 2, "AGRI-066": 2,
            "AGRI-014": 1, "AGRI-028": 1, "AGRI-023": 1, "AGRI-056": 1,
            "AGRI-083": 1, "AGRI-012": 1,
            "AGRI-069": 0, "AGRI-087": 0,
        },
    ),
    (
        "deficit irrigation scheduling",
        "cross_topic",
        {
            "AGRI-037": 3,
            "AGRI-055": 2, "AGRI-051": 2, "AGRI-005": 2, "AGRI-048": 2,
            "AGRI-008": 1, "AGRI-062": 1, "AGRI-040": 1, "AGRI-044": 1,
            "AGRI-086": 0,
        },
    ),
    (
        "soil organic matter and fertility",
        "cross_topic",
        {
            "AGRI-082": 3, "AGRI-078": 3,
            "AGRI-023": 2, "AGRI-044": 2, "AGRI-070": 2, "AGRI-011": 2,
            "AGRI-028": 1, "AGRI-071": 1, "AGRI-079": 1, "AGRI-032": 1,
            "AGRI-086": 0,
        },
    ),
    (
        "climate change impact on agriculture",
        "cross_topic",
        {
            "AGRI-012": 3,
            "AGRI-006": 2, "AGRI-080": 2, "AGRI-073": 2, "AGRI-069": 2,
            "AGRI-077": 2, "AGRI-026": 2, "AGRI-045": 2, "AGRI-039": 2,
            "AGRI-049": 2,
            "AGRI-005": 1, "AGRI-048": 1, "AGRI-040": 1, "AGRI-083": 1,
            "AGRI-100": 1,
            "AGRI-050": 0, "AGRI-018": 0,
        },
    ),
)


def validate() -> list[str]:
    """Fail loudly on malformed judgements rather than scoring against bad labels."""
    problems: list[str] = []
    known = set(corpus_spec.DOCUMENTS_BY_ID)
    seen: set[str] = set()
    low, high = QUERY_WORD_RANGE

    if len(JUDGEMENTS) != 30:
        problems.append(f"expected 30 evaluation queries, found {len(JUDGEMENTS)}")

    topics_seen: set[str] = set()
    for query, topic, grades in JUDGEMENTS:
        topics_seen.add(topic)

        if query in seen:
            problems.append(f"duplicate query: {query!r}")
        seen.add(query)

        n_words = len(query.split())
        if not low <= n_words <= high:
            problems.append(
                f"query {query!r} has {n_words} words, outside the problem "
                f"statement's {low}-{high} word profile"
            )

        for doc_id, grade in grades.items():
            if doc_id not in known:
                problems.append(f"query {query!r} references unknown document {doc_id}")
            if grade not in (0, 1, 2, 3):
                problems.append(
                    f"query {query!r} gives {doc_id} grade {grade}; expected 0-3"
                )

        n_relevant = sum(1 for g in grades.values() if g >= RECALL_MIN_GRADE)
        if n_relevant < MIN_RELEVANT_PER_QUERY:
            problems.append(
                f"query {query!r} has only {n_relevant} documents at grade "
                f">= {RECALL_MIN_GRADE}; Recall@10 needs at least "
                f"{MIN_RELEVANT_PER_QUERY} to be meaningful"
            )
        if not any(g == 3 for g in grades.values()):
            problems.append(f"query {query!r} has no grade-3 document")

        if topic != "cross_topic" and topic not in settings.TOPIC_BY_KEY:
            problems.append(f"query {query!r} has unknown topic {topic!r}")

    for topic in settings.TOPIC_BY_KEY:
        if topic not in topics_seen:
            problems.append(f"no evaluation query covers topic {topic!r}")

    return problems


def main() -> int:
    corpus_problems = corpus_spec.validate_corpus()
    if corpus_problems:
        for problem in corpus_problems:
            logger.error("corpus: %s", problem)
        logger.error("The corpus is out of specification; labels not written.")
        return 1

    problems = validate()
    if problems:
        for problem in problems:
            logger.error(problem)
        logger.error("%d problem(s) found; nothing written.", len(problems))
        return 1

    docs = corpus_spec.DOCUMENTS_BY_ID
    short_max = corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS

    records = []
    for query, topic, grades in JUDGEMENTS:
        relevant = {d: g for d, g in grades.items() if g >= RECALL_MIN_GRADE}
        records.append(
            {
                "query": query,
                "topic": topic,
                "word_count": len(query.split()),
                "relevance": grades,
                "highly_relevant_doc_ids": sorted(d for d, g in grades.items() if g == 3),
                "relevant_doc_ids": sorted(relevant),
                "partially_relevant_doc_ids": sorted(
                    d for d, g in grades.items() if g == 1
                ),
                "explicit_zero_doc_ids": sorted(d for d, g in grades.items() if g == 0),
                "short_relevant_doc_ids": sorted(
                    d for d in relevant if docs[d].abstract_word_count <= short_max
                ),
                "n_labelled": len(grades),
                "n_relevant": len(relevant),
                "breadth": "broad" if len(relevant) >= 10 else "narrow",
            }
        )

    # Corpus-level statistics mirroring the SHAPE of Table 127.2, computed from
    # our own labels and never copied from the benchmark.
    all_counts = [d.abstract_word_count for d in corpus_spec.DOCUMENTS]

    # Pair-weighted: each (query, relevant-document) pair contributes once.
    # This is the reading of "average length of relevant abstracts" that
    # preserves the benchmark's shape on a corpus where nearly every document
    # is relevant to some query; a de-duplicated set would collapse to the
    # corpus mean. The benchmark's own 201-word figure is never recomputed.
    relevant_counts = [
        docs[doc_id].abstract_word_count
        for r in records
        for doc_id in r["relevant_doc_ids"]
    ]
    highly_counts = [
        docs[doc_id].abstract_word_count
        for r in records
        for doc_id in r["highly_relevant_doc_ids"]
    ]
    n_relevant_per_query = [r["n_relevant"] for r in records]

    payload = {
        "provenance": "LOCAL_DEMO",
        "authored_by": "AgriSearch Intelligence project (hand-authored)",
        "description": (
            "Hand-authored graded relevance judgements for the 100-document synthetic "
            "demonstration corpus. These are NOT the 300 benchmark queries of Problem "
            "Statement 127 and do not reproduce its results. They exist so that local "
            "Recall@K and nDCG@K can be computed against known labels."
        ),
        "independence_note": (
            "Labels were assigned from each document's title, abstract and keywords "
            "without running retrieval. No retrieval configuration influenced any "
            "grade."
        ),
        "grade_scale": GRADE_SCALE,
        "recall_min_grade": RECALL_MIN_GRADE,
        "ndcg_gain": "graded relevance 0-3 used directly as gain",
        "unlabelled_documents_are": 0,
        "query_word_range": list(QUERY_WORD_RANGE),
        "local_short_abstract_max_words": short_max,
        "short_abstract_definition": (
            f"Local statistic: abstracts of at most {short_max} words (the top of the "
            "short band). The benchmark's own short-abstract figures use its <150-word "
            "definition and are reported separately and unchanged."
        ),
        "n_queries": len(records),
        "corpus_statistics": {
            "n_documents": len(all_counts),
            "mean_abstract_words_all": round(sum(all_counts) / len(all_counts), 1),
            "mean_abstract_words_relevant_pair_weighted": round(
                sum(relevant_counts) / len(relevant_counts), 1
            ),
            "mean_abstract_words_highly_relevant_pair_weighted": round(
                sum(highly_counts) / len(highly_counts), 1
            ),
            "relevant_length_basis": (
                "pair-weighted over (query, document) pairs at grade >= "
                f"{RECALL_MIN_GRADE}"
            ),
            "n_local_short_abstracts": sum(1 for c in all_counts if c <= short_max),
            "n_documents_ever_relevant": len(
                {d for r in records for d in r["relevant_doc_ids"]}
            ),
            "n_query_document_relevant_pairs": len(relevant_counts),
            "n_relevant_per_query_min": min(n_relevant_per_query),
            "n_relevant_per_query_max": max(n_relevant_per_query),
            "n_relevant_per_query_mean": round(
                sum(n_relevant_per_query) / len(n_relevant_per_query), 1
            ),
            "n_broad_queries": sum(1 for r in records if r["breadth"] == "broad"),
            "n_narrow_queries": sum(1 for r in records if r["breadth"] == "narrow"),
        },
        "queries": records,
    }

    settings.GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    settings.GROUND_TRUTH_PATH.write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Flat CSV of every labelled (query, document) pair, for inspection and
    # for reproducing the evaluation outside this application.
    csv_path = settings.GROUND_TRUTH_PATH.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "query", "query_topic", "query_word_count", "doc_id", "grade",
                "doc_title", "doc_topic", "abstract_word_count", "length_band",
                "counts_for_recall",
            ]
        )
        for record in records:
            for doc_id, grade in sorted(record["relevance"].items()):
                doc = docs[doc_id]
                writer.writerow(
                    [
                        record["query"], record["topic"], record["word_count"],
                        doc_id, grade, doc.title, doc.topic,
                        doc.abstract_word_count, doc.intended_length_band,
                        "yes" if grade >= RECALL_MIN_GRADE else "no",
                    ]
                )

    stats = payload["corpus_statistics"]
    rel = settings.GROUND_TRUTH_PATH.relative_to(settings.PROJECT_ROOT)
    logger.info("wrote %s", rel)
    logger.info("wrote %s", csv_path.relative_to(settings.PROJECT_ROOT))
    logger.info(
        "%d queries over %d documents; %d labelled (query, document) pairs",
        len(records),
        stats["n_documents"],
        sum(r["n_labelled"] for r in records),
    )
    logger.info(
        "relevant per query (grade >= %d): min %d, max %d, mean %s  (%d broad / %d narrow)",
        RECALL_MIN_GRADE,
        stats["n_relevant_per_query_min"],
        stats["n_relevant_per_query_max"],
        stats["n_relevant_per_query_mean"],
        stats["n_broad_queries"],
        stats["n_narrow_queries"],
    )
    logger.info(
        "mean abstract words: all=%s  relevant(pair-weighted)=%s  highly-relevant=%s",
        stats["mean_abstract_words_all"],
        stats["mean_abstract_words_relevant_pair_weighted"],
        stats["mean_abstract_words_highly_relevant_pair_weighted"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
