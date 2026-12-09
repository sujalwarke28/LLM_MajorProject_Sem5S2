"""The A/B/C/D prefix configuration engine (Problem Statement 127, Task 127.2).

This module owns the single question "what exact string is handed to the
embedding model?" — for queries and for documents, under each of the four
experimental setups.

Why literal ``"query: "`` / ``"passage: "`` strings are legitimate here
-----------------------------------------------------------------------
Prefixes are *not* a universal embedding convention; many models ignore or are
harmed by them. They are legitimate in this project because the problem
statement specifies a model whose card mandates exactly these two prefixes,
and we pin such a model (E5 family, see ``config.settings.EMBEDDING_MODEL``).
E5 was contrastively trained with these tokens present, so omitting them
(Setup A) or using the wrong one (Setup C) pushes inputs off the training
distribution — which is the defect being diagnosed.

``describe_limitations()`` reports honestly if the configured model is *not*
prefix-aware, rather than pretending the experiment still reproduces.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config import settings
from src import benchmark_data

logger = logging.getLogger(__name__)

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Model families whose cards mandate the literal query:/passage: prefixes.
PREFIX_AWARE_MODEL_MARKERS: tuple[str, ...] = ("e5", "multilingual-e5")


@dataclass(frozen=True)
class SetupConfig:
    """Input-format rules for one experimental setup."""

    setup: str
    description: str
    query_prefix: str
    doc_prefix: str
    prepend_title: bool
    correctness: str

    # -- formatting ------------------------------------------------------

    def format_query(self, query: str) -> str:
        """Build the exact string embedded on the query side."""
        return f"{self.query_prefix}{query.strip()}"

    def format_document(self, text: str, title: str | None = None) -> str:
        """Build the exact string embedded on the document side.

        Setup D prepends the paper title *inside* the prefixed passage, which
        is what "the paper title added before the abstract" means: the title
        becomes part of the passage text, not a second prefix.
        """
        body = text.strip()
        if self.prepend_title and title:
            body = f"{title.strip()}. {body}"
        return f"{self.doc_prefix}{body}"

    # -- display ---------------------------------------------------------

    @property
    def query_prefix_display(self) -> str:
        return repr(self.query_prefix) if self.query_prefix else "(no prefix)"

    @property
    def doc_prefix_display(self) -> str:
        return repr(self.doc_prefix) if self.doc_prefix else "(no prefix)"

    @property
    def is_model_card_correct(self) -> bool:
        return self.query_prefix == QUERY_PREFIX and self.doc_prefix == PASSAGE_PREFIX

    @property
    def requires_document_reembedding_vs_A(self) -> bool:
        """Does moving from Setup A to this setup change document-side text?"""
        baseline = get_config(benchmark_data.BASELINE_SETUP)
        return (
            self.doc_prefix != baseline.doc_prefix
            or self.prepend_title != baseline.prepend_title
        )

    @property
    def short_label(self) -> str:
        q = self.query_prefix.strip() or "none"
        d = self.doc_prefix.strip() or "none"
        title = " + title" if self.prepend_title else ""
        return f"Setup {self.setup} (q={q}, d={d}{title})"


def _build_configs() -> dict[str, SetupConfig]:
    configs: dict[str, SetupConfig] = {}
    for bench in benchmark_data.all_setups():
        configs[bench.setup] = SetupConfig(
            setup=bench.setup,
            description=bench.description,
            query_prefix=bench.query_prefix,
            doc_prefix=bench.doc_prefix,
            prepend_title=bench.prepend_title,
            correctness=bench.correctness,
        )
    return configs


_CONFIGS: dict[str, SetupConfig] = _build_configs()
SETUP_NAMES: tuple[str, ...] = benchmark_data.SETUP_ORDER


def get_config(setup: str) -> SetupConfig:
    key = setup.strip().upper()
    try:
        return _CONFIGS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown setup {setup!r}; expected one of {SETUP_NAMES}") from exc


def all_configs() -> tuple[SetupConfig, ...]:
    return tuple(_CONFIGS[name] for name in SETUP_NAMES)


# --------------------------------------------------------------------------
# Honesty guard: is the configured model actually prefix-aware?
# --------------------------------------------------------------------------


def is_prefix_aware_model(model_name: str | None = None) -> bool:
    name = (model_name or settings.EMBEDDING_MODEL).lower()
    return any(marker in name for marker in PREFIX_AWARE_MODEL_MARKERS)


def describe_limitations(model_name: str | None = None) -> str | None:
    """Return a warning string when the experiment cannot be taken at face value.

    Returns ``None`` when the configured model genuinely expects the prefixes.
    """
    name = model_name or settings.EMBEDDING_MODEL
    if is_prefix_aware_model(name):
        return None
    return (
        f"The configured embedding model `{name}` is not a known prefix-aware "
        "model family. Problem Statement 127 describes a model whose card "
        'mandates the literal prefixes "query: " and "passage: " (the E5 '
        "family). With a model that was not trained on those tokens, Setups "
        "A-D still change the input text, but the measured differences do not "
        "reflect the prefix mechanism the problem statement is about - they "
        "only reflect incidental token noise. Local A-D results should not be "
        "read as a demonstration of asymmetric prefixing under this model."
    )


# --------------------------------------------------------------------------
# Query shape analysis (Problem Statement 127: "short queries")
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryShape:
    text: str
    word_count: int
    is_short: bool
    matches_benchmark_profile: bool
    note: str


def analyse_query(query: str) -> QueryShape:
    """Characterise a query against the problem statement's 3-6 word profile.

    The asymmetry that makes query/passage prefixes matter is precisely that
    the query is short and the passage is long. A long query drifts toward the
    symmetric case, where the asymmetric setup matters less.
    """
    words = [w for w in query.strip().split() if w]
    n = len(words)
    low, high = benchmark_data.ORIGINAL_QUERY_WORD_RANGE
    matches = low <= n <= high

    if n == 0:
        note = "Empty query."
    elif matches:
        note = (
            f"{n} words - matches the benchmark query profile "
            f"({low}-{high} words). This is the strongly asymmetric case."
        )
    elif n < low:
        note = (
            f"{n} word(s) - even shorter than the benchmark profile "
            f"({low}-{high} words). Very little lexical signal; retrieval "
            "leans heavily on the model's query-side behaviour."
        )
    else:
        note = (
            f"{n} words - longer than the benchmark profile ({low}-{high} "
            "words). As a query lengthens it approaches a passage in shape, "
            "so the task drifts from asymmetric toward symmetric search and "
            "the prefix choice has less leverage."
        )

    return QueryShape(
        text=query.strip(),
        word_count=n,
        is_short=n <= settings.SHORT_QUERY_MAX_WORDS and n > 0,
        matches_benchmark_profile=matches,
        note=note,
    )
