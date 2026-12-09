"""Specification of the 100 synthetic demonstration research documents.

The document content itself lives in ``src/corpus_data/abstracts.json``; this
module loads it, exposes it as frozen dataclasses, and validates it. Keeping
the prose in a data file rather than in Python literals makes the corpus
diffable and inspectable, and keeps this module small enough to read.

AUTHENTICITY
------------
Every document is SYNTHETIC. Each was written to exercise a retrieval
pipeline, not to report real experimental science. Accordingly:

  * No real authors, institutions, journals, DOIs or citations are invented.
  * Each generated PDF carries a visible banner marking it synthetic.
  * Numeric values inside the text are illustrative, not measured results,
    and are described in-document as illustrative.

CORPUS DESIGN
-------------
Problem Statement 127 describes 280,000 abstracts of 150-300 words across
agricultural research topics, queried with 3-6 word queries. The local corpus
mirrors that shape at a scale that can be built and labelled by hand:

  * 100 documents, 20 in each of the five subtopics.
  * Every abstract within the problem statement's 150-300 word range.
  * Four length bands, distributed evenly across subtopics so that no topic
    monopolises a band:

        band        words      count    per topic
        short       150-175       25        5
        medium      176-225       35        7
        long        226-265       25        5
        very long   266-300       15        3

Two further design choices matter for what the corpus can demonstrate.

*Intra-topic competition.* Within each subtopic the 20 documents cluster into
several sub-themes (for soil salinity: measurement, breeding, reclamation,
coastal salinisation, stress physiology). A query therefore competes against
genuine near-neighbours rather than against one obviously-correct document
and 19 unrelated ones, which is what makes ranking metrics able to separate
the retrieval configurations at all. Several documents sit deliberately at
topic boundaries — saline irrigation water, deficit irrigation, yield loss
attribution — because real queries do not respect a topic taxonomy.

*Length is not correlated with relevance by construction.* Highly relevant
documents appear in every band, including the shortest. This mirrors Table
127.2, where relevant abstracts are slightly *shorter* than the corpus
average, and it is what allows length bias to be measured rather than
assumed. ``AGRI-083`` is intentionally long and semantically broad, so an
unprefixed configuration tends to over-retrieve it across unrelated queries.

A NOTE ON "SHORT"
-----------------
Table 127.2 defines short abstracts as those under 150 words. No abstract in
this corpus is under 150 words, because the problem statement also specifies
a 150-300 word range and the range takes precedence. The local short-abstract
statistic therefore uses ``LOCAL_SHORT_ABSTRACT_MAX_WORDS`` (the top of the
short band) and is labelled with that definition wherever it is reported. The
benchmark's own 38%/61% figures keep the benchmark's <150 definition and are
never recomputed. See ``src.benchmark_data``.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "corpus_data" / "abstracts.json"

SYNTHETIC_BANNER = "SYNTHETIC DEMONSTRATION DOCUMENT - NOT A PUBLISHED RESEARCH PAPER"

SYNTHETIC_NOTICE = (
    "This document was generated programmatically for the AgriSearch Intelligence "
    "demonstration corpus. It is not a published research paper. No real authors, "
    "institutions, journals or DOIs are associated with it, and the quantitative "
    "values it contains are illustrative rather than measured. It must not be "
    "cited as scientific evidence."
)

# --------------------------------------------------------------------------
# Length bands
# --------------------------------------------------------------------------

LENGTH_BAND_SHORT = "short"
LENGTH_BAND_MEDIUM = "medium"
LENGTH_BAND_LONG = "long"
LENGTH_BAND_VERY_LONG = "very_long"

#: band -> (min_words, max_words), inclusive.
LENGTH_BANDS: dict[str, tuple[int, int]] = {
    LENGTH_BAND_SHORT: (150, 175),
    LENGTH_BAND_MEDIUM: (176, 225),
    LENGTH_BAND_LONG: (226, 265),
    LENGTH_BAND_VERY_LONG: (266, 300),
}

BAND_ORDER: tuple[str, ...] = (
    LENGTH_BAND_SHORT,
    LENGTH_BAND_MEDIUM,
    LENGTH_BAND_LONG,
    LENGTH_BAND_VERY_LONG,
)

BAND_LABELS: dict[str, str] = {
    LENGTH_BAND_SHORT: "Short (150-175)",
    LENGTH_BAND_MEDIUM: "Medium (176-225)",
    LENGTH_BAND_LONG: "Long (226-265)",
    LENGTH_BAND_VERY_LONG: "Very long (266-300)",
}

#: Expected corpus composition. ``validate_corpus`` enforces these.
EXPECTED_DOCUMENT_COUNT = 100
EXPECTED_DOCUMENTS_PER_TOPIC = 20
EXPECTED_BAND_COUNTS: dict[str, int] = {
    LENGTH_BAND_SHORT: 25,
    LENGTH_BAND_MEDIUM: 35,
    LENGTH_BAND_LONG: 25,
    LENGTH_BAND_VERY_LONG: 15,
}

#: Local definition of a "short" abstract, for the length-bias statistic.
#: Deliberately distinct from ``benchmark_data.SHORT_ABSTRACT_WORD_THRESHOLD``
#: (150), which belongs to the original benchmark and is never recomputed.
LOCAL_SHORT_ABSTRACT_MAX_WORDS = LENGTH_BANDS[LENGTH_BAND_SHORT][1]


def band_for_word_count(words: int) -> str:
    """The band a given abstract length falls in, or "out_of_range"."""
    for band, (lo, hi) in LENGTH_BANDS.items():
        if lo <= words <= hi:
            return band
    return "out_of_range"


# --------------------------------------------------------------------------
# Document model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ResearchDocument:
    """One synthetic demonstration document.

    Only ``abstract`` is guaranteed present. The 15 original documents also
    carry ``introduction`` through ``conclusion``, which drive the
    section-level citations the Research Copilot displays; the remaining 85
    are abstract-only, which is the retrieval unit Problem Statement 127
    actually describes (the Indus database holds abstracts, not full papers).
    """

    doc_id: str
    title: str
    topic: str
    abstract: str
    keywords: tuple[str, ...]
    intended_length_band: str
    introduction: str = ""
    objectives: tuple[str, ...] = ()
    methodology: str = ""
    findings: tuple[str, ...] = ()
    conclusion: str = ""
    filename: str = field(default="")

    @property
    def pdf_filename(self) -> str:
        if self.filename:
            return self.filename
        slug = (
            self.title.lower()
            .replace("&", "and")
            .replace(",", "")
            .replace(":", "")
            .replace("'", "")
            .replace("-", " ")
        )
        slug = "_".join(slug.split())
        return f"{self.doc_id}_{slug}.pdf"

    @property
    def abstract_word_count(self) -> int:
        return len([w for w in self.abstract.split() if w])

    @property
    def has_full_sections(self) -> bool:
        """Whether this document carries sections beyond the abstract."""
        return bool(self.introduction and self.methodology and self.conclusion)

    def sections(self) -> list[tuple[str, str]]:
        """(heading, body) pairs for the sections this document actually has."""
        out: list[tuple[str, str]] = [("Abstract", self.abstract)]
        if self.introduction:
            out.append(("Introduction", self.introduction))
        if self.objectives:
            out.append(
                (
                    "Research Objectives",
                    "\n".join(f"{i}. {o}" for i, o in enumerate(self.objectives, 1)),
                )
            )
        if self.methodology:
            out.append(("Methodology", self.methodology))
        if self.findings:
            out.append(
                (
                    "Key Findings",
                    "\n".join(f"{i}. {f}" for i, f in enumerate(self.findings, 1)),
                )
            )
        if self.conclusion:
            out.append(("Conclusion", self.conclusion))
        out.append(("Keywords", ", ".join(self.keywords)))
        return out

    def full_text(self) -> str:
        parts = [self.title]
        for heading, body in self.sections():
            parts.extend([heading, body])
        return "\n\n".join(parts)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


class CorpusDataError(RuntimeError):
    """Raised when the corpus data file is missing or malformed."""


@lru_cache(maxsize=1)
def _load() -> tuple[ResearchDocument, ...]:
    if not DATA_PATH.exists():
        raise CorpusDataError(
            f"Corpus data file not found at {DATA_PATH}. It ships with the "
            "project; restore it from version control."
        )
    try:
        payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - data ships valid
        raise CorpusDataError(f"{DATA_PATH} is not valid JSON: {exc}") from exc

    docs: list[ResearchDocument] = []
    for raw in payload.get("documents", []):
        try:
            docs.append(
                ResearchDocument(
                    doc_id=raw["doc_id"],
                    title=raw["title"],
                    topic=raw["topic"],
                    abstract=raw["abstract"],
                    keywords=tuple(raw.get("keywords", ())),
                    intended_length_band=raw["length_band"],
                    introduction=raw.get("introduction", ""),
                    objectives=tuple(raw.get("objectives", ())),
                    methodology=raw.get("methodology", ""),
                    findings=tuple(raw.get("findings", ())),
                    conclusion=raw.get("conclusion", ""),
                )
            )
        except KeyError as exc:  # pragma: no cover - data ships valid
            raise CorpusDataError(
                f"Document entry missing required field {exc} in {DATA_PATH}"
            ) from exc

    if not docs:
        raise CorpusDataError(f"{DATA_PATH} contains no documents.")
    return tuple(sorted(docs, key=lambda d: d.doc_id))


DOCUMENTS: tuple[ResearchDocument, ...] = _load()
DOCUMENTS_BY_ID: dict[str, ResearchDocument] = {d.doc_id: d for d in DOCUMENTS}

#: The fixed evaluation corpus. Uploaded PDFs are searchable but are never
#: added to this set, so they cannot alter local experiment results.
EVALUATION_CORPUS_IDS: frozenset[str] = frozenset(DOCUMENTS_BY_ID)


def documents_for_topic(topic: str) -> tuple[ResearchDocument, ...]:
    return tuple(d for d in DOCUMENTS if d.topic == topic)


def documents_in_band(band: str) -> tuple[ResearchDocument, ...]:
    return tuple(d for d in DOCUMENTS if d.intended_length_band == band)


# --------------------------------------------------------------------------
# Summaries and validation
# --------------------------------------------------------------------------


def abstract_length_summary() -> dict[str, float | int]:
    """Corpus-level abstract length statistics, computed from the documents."""
    counts = [d.abstract_word_count for d in DOCUMENTS]
    return {
        "n_documents": len(counts),
        "min_words": min(counts),
        "max_words": max(counts),
        "mean_words": round(sum(counts) / len(counts), 1),
        "n_short_under_150": sum(1 for c in counts if c < 150),
        "n_local_short": sum(1 for c in counts if c <= LOCAL_SHORT_ABSTRACT_MAX_WORDS),
    }


def band_distribution() -> dict[str, int]:
    """Band -> document count, in band order."""
    counts = Counter(d.intended_length_band for d in DOCUMENTS)
    return {band: counts.get(band, 0) for band in BAND_ORDER}


def band_distribution_by_topic() -> dict[str, dict[str, int]]:
    """Topic -> band -> document count, for the distribution table."""
    out: dict[str, dict[str, int]] = {}
    for doc in DOCUMENTS:
        out.setdefault(doc.topic, {b: 0 for b in BAND_ORDER})
        out[doc.topic][doc.intended_length_band] += 1
    return out


def validate_corpus() -> list[str]:
    """Check the corpus against its specification.

    Returns a list of problems; empty means the corpus is as specified. Used
    by the test suite and by ``scripts/generate_corpus_pdfs.py``, so a corpus
    that drifts out of spec fails loudly rather than quietly producing
    experiments on the wrong data.
    """
    problems: list[str] = []

    if len(DOCUMENTS) != EXPECTED_DOCUMENT_COUNT:
        problems.append(
            f"expected {EXPECTED_DOCUMENT_COUNT} documents, found {len(DOCUMENTS)}"
        )

    topics = Counter(d.topic for d in DOCUMENTS)
    for topic, n in sorted(topics.items()):
        if n != EXPECTED_DOCUMENTS_PER_TOPIC:
            problems.append(
                f"topic {topic!r} has {n} documents, expected "
                f"{EXPECTED_DOCUMENTS_PER_TOPIC}"
            )

    bands = band_distribution()
    for band, want in EXPECTED_BAND_COUNTS.items():
        if bands[band] != want:
            problems.append(f"band {band!r} has {bands[band]} documents, expected {want}")

    for doc in DOCUMENTS:
        words = doc.abstract_word_count
        band = doc.intended_length_band
        if band not in LENGTH_BANDS:
            problems.append(f"{doc.doc_id} declares unknown band {band!r}")
            continue
        lo, hi = LENGTH_BANDS[band]
        if not lo <= words <= hi:
            problems.append(
                f"{doc.doc_id} abstract is {words} words, outside its declared "
                f"{band} band ({lo}-{hi})"
            )
        if len(doc.keywords) < 3:
            problems.append(f"{doc.doc_id} has {len(doc.keywords)} keywords, expected 3+")
        if not doc.title.strip():
            problems.append(f"{doc.doc_id} has an empty title")

    for label, values in (
        ("doc_id", [d.doc_id for d in DOCUMENTS]),
        ("title", [d.title for d in DOCUMENTS]),
        ("abstract", [d.abstract for d in DOCUMENTS]),
    ):
        duplicates = sorted(v for v, c in Counter(values).items() if c > 1)
        if duplicates:
            problems.append(f"duplicate {label}: {duplicates[:3]}")

    return problems
