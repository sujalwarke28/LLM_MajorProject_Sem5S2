"""Problem Statement 127 supplied benchmark data — READ ONLY.

Everything in this module was *given* by Problem Statement 127 ("Indus
Agricultural Research Abstracts Database"). It describes experiments run on
280,000 abstracts with 300 benchmark queries. We do not have that corpus or
its vectors.

Nothing produced by our local demonstration corpus may be written into this
module, and no value here may be relabelled or adjusted. Local experimental
output lives in ``src.experiment_engine`` and is always presented separately.

Provenance tag used throughout the UI: ``ORIGINAL_BENCHMARK``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Mapping

PROVENANCE: Final[str] = "ORIGINAL_BENCHMARK"
PROVENANCE_LABEL: Final[str] = "Original benchmark (supplied by Problem Statement 127)"
LOCAL_PROVENANCE: Final[str] = "LOCAL_DEMO"
LOCAL_PROVENANCE_LABEL: Final[str] = "Local demonstration corpus (measured in this app)"

# --------------------------------------------------------------------------
# Corpus facts (problem statement narrative)
# --------------------------------------------------------------------------

ORIGINAL_CORPUS_SIZE: Final[int] = 280_000
ORIGINAL_ABSTRACT_WORD_RANGE: Final[tuple[int, int]] = (150, 300)
ORIGINAL_BENCHMARK_QUERIES: Final[int] = 300
ORIGINAL_QUERY_WORD_RANGE: Final[tuple[int, int]] = (3, 6)
INDUSTRY: Final[str] = "Agricultural Research and Information Services"
DATABASE_NAME: Final[str] = "Indus Agricultural Research Abstracts Database"
EXAMPLE_QUERY: Final[str] = "salt tolerant rice varieties"


# --------------------------------------------------------------------------
# Table 127.1 — Experiments on 300 queries
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SetupBenchmark:
    """One row of Table 127.1, plus the setup's input-format definition."""

    setup: str
    description: str
    query_prefix: str
    doc_prefix: str
    prepend_title: bool
    recall_at_10: float
    ndcg_at_10: float
    correctness: str  # "incorrect" | "correct" | "best"

    @property
    def query_prefix_display(self) -> str:
        return self.query_prefix if self.query_prefix else "(none)"

    @property
    def doc_prefix_display(self) -> str:
        return self.doc_prefix if self.doc_prefix else "(none)"


_SETUPS: Final[tuple[SetupBenchmark, ...]] = (
    SetupBenchmark(
        setup="A",
        description="No prefixes (as built)",
        query_prefix="",
        doc_prefix="",
        prepend_title=False,
        recall_at_10=0.61,
        ndcg_at_10=0.48,
        correctness="incorrect",
    ),
    SetupBenchmark(
        setup="B",
        description='"passage: " on documents and "query: " on queries (as the model card says)',
        query_prefix="query: ",
        doc_prefix="passage: ",
        prepend_title=False,
        recall_at_10=0.72,
        ndcg_at_10=0.58,
        correctness="correct",
    ),
    SetupBenchmark(
        setup="C",
        description='"passage: " on both documents and queries',
        query_prefix="passage: ",
        doc_prefix="passage: ",
        prepend_title=False,
        recall_at_10=0.64,
        ndcg_at_10=0.50,
        correctness="incorrect",
    ),
    SetupBenchmark(
        setup="D",
        description="Setup B with the paper title added before the abstract",
        query_prefix="query: ",
        doc_prefix="passage: ",
        prepend_title=True,
        recall_at_10=0.75,
        ndcg_at_10=0.61,
        correctness="best",
    ),
)

SETUPS: Final[Mapping[str, SetupBenchmark]] = MappingProxyType({s.setup: s for s in _SETUPS})
SETUP_ORDER: Final[tuple[str, ...]] = tuple(s.setup for s in _SETUPS)
BASELINE_SETUP: Final[str] = "A"
BEST_SETUP: Final[str] = "D"


def setup(name: str) -> SetupBenchmark:
    try:
        return SETUPS[name.strip().upper()]
    except KeyError as exc:
        raise KeyError(f"Unknown setup {name!r}; expected one of {SETUP_ORDER}") from exc


def all_setups() -> tuple[SetupBenchmark, ...]:
    return _SETUPS


# --------------------------------------------------------------------------
# Table 127.2 — Length analysis
# --------------------------------------------------------------------------

AVG_LENGTH_ALL_ABSTRACTS: Final[int] = 205
AVG_LENGTH_RELEVANT_ABSTRACTS: Final[int] = 201
AVG_LENGTH_SETUP_A_TOP10: Final[int] = 268
SHORT_ABSTRACT_WORD_THRESHOLD: Final[int] = 150
SHORT_RELEVANT_FOUND_SETUP_A: Final[float] = 0.38
SHORT_RELEVANT_FOUND_SETUP_B: Final[float] = 0.61
AVG_TOKENS_PER_ABSTRACT_WITH_TITLE: Final[int] = 300
HOSTED_EMBEDDING_PRICE_INR_PER_MILLION: Final[float] = 2.0
CURRENCY_SYMBOL: Final[str] = "₹"  # Indian Rupee


LENGTH_ANALYSIS_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("Average length of all abstracts", f"{AVG_LENGTH_ALL_ABSTRACTS} words"),
    ("Average length of relevant abstracts", f"{AVG_LENGTH_RELEVANT_ABSTRACTS} words"),
    ("Average length of abstracts in Setup A's top 10", f"{AVG_LENGTH_SETUP_A_TOP10} words"),
    (
        f"Share of relevant short abstracts (under {SHORT_ABSTRACT_WORD_THRESHOLD} words) "
        "found in the top 10: Setup A / Setup B",
        f"{SHORT_RELEVANT_FOUND_SETUP_A:.0%} / {SHORT_RELEVANT_FOUND_SETUP_B:.0%}",
    ),
    ("Average tokens per abstract with title", f"{AVG_TOKENS_PER_ABSTRACT_WITH_TITLE} tokens"),
    (
        "Hosted embedding price",
        f"{CURRENCY_SYMBOL}{HOSTED_EMBEDDING_PRICE_INR_PER_MILLION:g} per million tokens",
    ),
)
