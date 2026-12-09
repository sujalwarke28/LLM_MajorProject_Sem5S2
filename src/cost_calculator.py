"""Re-embedding cost model (Problem Statement 127, Task 127.2b).

Task 127.2(b) asks two things: *does* Setup B require re-embedding the whole
corpus, and what does it cost. The first is a reasoning question answered by
``reembedding_requirement``; the second is arithmetic answered by
``estimate_cost``.

A note on the 300-token assumption
----------------------------------
Table 127.2 supplies "average tokens per abstract with title = 300". Strictly,
*with title* describes the Setup D document format; Setup B embeds the
abstract without a prepended title and would therefore average slightly fewer
tokens. The problem statement supplies only the with-title figure, so the
headline answer uses it — and the UI labels it as a supplied assumption rather
than a measurement. We do not silently substitute a different number.
"""

from __future__ import annotations

from dataclasses import dataclass

from src import benchmark_data
from src.retrieval_config import get_config


@dataclass(frozen=True)
class CostEstimate:
    n_documents: int
    avg_tokens_per_document: int
    price_per_million_tokens: float
    currency: str = benchmark_data.CURRENCY_SYMBOL

    @property
    def total_tokens(self) -> int:
        return self.n_documents * self.avg_tokens_per_document

    @property
    def millions_of_tokens(self) -> float:
        return self.total_tokens / 1_000_000

    @property
    def total_cost(self) -> float:
        return self.millions_of_tokens * self.price_per_million_tokens

    @property
    def cost_per_document(self) -> float:
        return self.total_cost / self.n_documents if self.n_documents else 0.0

    def formatted_cost(self, places: int = 2) -> str:
        return f"{self.currency}{self.total_cost:,.{places}f}"

    def workings(self) -> list[str]:
        """Step-by-step arithmetic, so the figure is auditable in the UI."""
        return [
            f"{self.n_documents:,} documents x {self.avg_tokens_per_document:,} "
            f"tokens = {self.total_tokens:,} tokens",
            f"{self.total_tokens:,} / 1,000,000 = {self.millions_of_tokens:,.2f} million tokens",
            f"{self.millions_of_tokens:,.2f} x {self.currency}"
            f"{self.price_per_million_tokens:g} = {self.formatted_cost()}",
        ]


def estimate_cost(
    n_documents: int,
    avg_tokens_per_document: int,
    price_per_million_tokens: float,
) -> CostEstimate:
    if n_documents < 0 or avg_tokens_per_document < 0 or price_per_million_tokens < 0:
        raise ValueError("Cost inputs must be non-negative.")
    return CostEstimate(
        n_documents=n_documents,
        avg_tokens_per_document=avg_tokens_per_document,
        price_per_million_tokens=price_per_million_tokens,
    )


def benchmark_default_estimate() -> CostEstimate:
    """The problem statement's own figures: 280,000 x 300 tokens at Rs.2/M."""
    return estimate_cost(
        n_documents=benchmark_data.ORIGINAL_CORPUS_SIZE,
        avg_tokens_per_document=benchmark_data.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE,
        price_per_million_tokens=benchmark_data.HOSTED_EMBEDDING_PRICE_INR_PER_MILLION,
    )


# --------------------------------------------------------------------------
# Does a setup change require re-embedding? (Task 127.2b, reasoning half)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReembeddingRequirement:
    setup: str
    documents_must_be_reembedded: bool
    queries_must_be_reembedded: bool
    reason: str


def reembedding_requirement(
    setup: str, baseline: str = benchmark_data.BASELINE_SETUP
) -> ReembeddingRequirement:
    """Determine whether moving ``baseline`` -> ``setup`` requires re-embedding.

    The asymmetry is the point: document vectors are stored, so changing the
    document-side input text invalidates all of them. Query vectors are
    computed per request, so changing the query prefix costs nothing beyond
    the query itself.
    """
    target = get_config(setup)
    base = get_config(baseline)

    doc_text_changed = (
        target.doc_prefix != base.doc_prefix or target.prepend_title != base.prepend_title
    )
    query_text_changed = target.query_prefix != base.query_prefix

    parts: list[str] = []
    if doc_text_changed:
        changes = []
        if target.doc_prefix != base.doc_prefix:
            changes.append(
                f"the document prefix changes from {base.doc_prefix_display} to "
                f"{target.doc_prefix_display}"
            )
        if target.prepend_title != base.prepend_title:
            changes.append(
                "the paper title is now prepended to the abstract"
                if target.prepend_title
                else "the prepended paper title is removed"
            )
        parts.append(
            f"Yes for documents: {' and '.join(changes)}, so the text that was "
            "embedded is no longer the text the configuration specifies. Stored "
            "vectors encode the old text and cannot be patched, so every document "
            "vector must be regenerated."
        )
    else:
        parts.append(
            "No for documents: the document-side input text is unchanged, so the "
            "stored document vectors remain valid."
        )

    if query_text_changed:
        parts.append(
            f"Queries change too ({base.query_prefix_display} to "
            f"{target.query_prefix_display}), but queries are embedded at request "
            "time rather than stored, so this adds no corpus-wide cost."
        )
    else:
        parts.append("The query-side input text is unchanged.")

    return ReembeddingRequirement(
        setup=target.setup,
        documents_must_be_reembedded=doc_text_changed,
        queries_must_be_reembedded=query_text_changed,
        reason=" ".join(parts),
    )


def setup_b_answer() -> tuple[ReembeddingRequirement, CostEstimate]:
    """The specific pair Task 127.2(b) asks for."""
    return reembedding_requirement("B"), benchmark_default_estimate()
