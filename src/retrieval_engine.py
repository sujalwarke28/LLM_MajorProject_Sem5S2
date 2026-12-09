"""Semantic retrieval over the indexed corpus.

Every score this module returns comes from an actual embedding comparison
performed by ChromaDB. Nothing is synthesised, estimated or hardcoded.

A ``SearchResponse`` deliberately carries the exact strings that were handed
to the embedding model, so the UI can display the query and document input
formatting a configuration produced rather than describing it in prose.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from config import settings
from src import embedding_engine as ee
from src import vector_store as vs
from src.retrieval_config import QueryShape, SetupConfig, analyse_query, get_config

logger = logging.getLogger(__name__)


class EmptyQueryError(ValueError):
    """Raised when a query contains no searchable text."""


@dataclass(frozen=True)
class SearchHit:
    rank: int
    record_id: str
    doc_id: str
    title: str
    text: str
    similarity: float
    metadata: dict[str, Any]

    # Present only when reranking ran.
    rerank_score: float | None = None
    original_rank: int | None = None

    @property
    def section(self) -> str:
        return str(self.metadata.get("section_label") or self.metadata.get("section") or "")

    @property
    def page_number(self) -> int:
        return int(self.metadata.get("page_number", 1))

    @property
    def topic(self) -> str:
        return str(self.metadata.get("topic", ""))

    @property
    def source_filename(self) -> str:
        return str(self.metadata.get("source_filename", ""))

    @property
    def source_path(self) -> str:
        return str(self.metadata.get("source_path", ""))

    @property
    def abstract_word_count(self) -> int:
        return int(self.metadata.get("abstract_word_count", 0))

    @property
    def word_count(self) -> int:
        return int(
            self.metadata.get("chunk_word_count")
            or self.metadata.get("abstract_word_count")
            or len(self.text.split())
        )

    @property
    def rank_change(self) -> int | None:
        """Positions gained by reranking; positive means promoted."""
        if self.original_rank is None:
            return None
        return self.original_rank - self.rank

    def preview(self, chars: int = 260) -> str:
        if len(self.text) <= chars:
            return self.text
        return self.text[:chars].rsplit(" ", 1)[0] + "..."


@dataclass
class SearchResponse:
    query: str
    setup: str
    level: str
    hits: list[SearchHit]
    query_shape: QueryShape
    formatted_query: str
    document_format_example: str
    elapsed_ms: float
    reranked: bool = False
    candidates_considered: int = 0
    topic_filter: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.hits

    @property
    def mean_result_length(self) -> float | None:
        if not self.hits:
            return None
        return sum(h.word_count for h in self.hits) / len(self.hits)

    def doc_ids(self) -> list[str]:
        """Ranked document ids, de-duplicated for chunk-level results."""
        seen: list[str] = []
        for hit in self.hits:
            if hit.doc_id not in seen:
                seen.append(hit.doc_id)
        return seen


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------


def search(
    query: str,
    setup: str | SetupConfig = settings.DEFAULT_SETUP,
    *,
    top_k: int = settings.DEFAULT_TOP_K,
    level: str = vs.ABSTRACT_LEVEL,
    topic: str | None = None,
    rerank: bool = False,
    model_name: str | None = None,
) -> SearchResponse:
    """Retrieve the ``top_k`` best records for ``query`` under ``setup``.

    When ``rerank`` is set, a wider candidate pool is retrieved and reordered
    by a cross-encoder — the second length-bias remedy from Task 127.3(c).
    """
    cleaned = query.strip()
    if not cleaned:
        raise EmptyQueryError("Enter a search query.")

    cfg = setup if isinstance(setup, SetupConfig) else get_config(setup)
    top_k = max(1, min(top_k, settings.MAX_TOP_K))
    started = time.perf_counter()
    notes: list[str] = []

    fetch_k = top_k * settings.RERANK_CANDIDATE_MULTIPLIER if rerank else top_k

    query_vector = ee.embed_query(cleaned, cfg, model_name=model_name)
    where = {"topic": topic} if topic else None

    records = vs.query(cfg, level, query_vector, top_k=fetch_k, where=where)

    if not records:
        notes.append(
            "No results. The index may be empty - build it from the Knowledge Base "
            "page or with `python scripts/build_index.py`."
            if not topic
            else f"No results within the '{topic}' topic filter."
        )

    hits = [
        SearchHit(
            rank=position,
            record_id=record.record_id,
            doc_id=record.doc_id,
            title=record.title,
            text=record.text,
            similarity=record.similarity,
            metadata=record.metadata,
        )
        for position, record in enumerate(records, start=1)
    ]

    candidates = len(hits)
    reranked = False

    if rerank and hits:
        from src.reranking_engine import rerank_hits

        hits = rerank_hits(cleaned, hits, top_k=top_k)
        reranked = True
    else:
        hits = hits[:top_k]

    elapsed_ms = (time.perf_counter() - started) * 1000

    shape = analyse_query(cleaned)
    if not shape.matches_benchmark_profile and shape.word_count > 0:
        notes.append(shape.note)

    example_doc = hits[0].text if hits else "Research abstract text..."
    example_title = hits[0].title if hits else "Paper Title"

    return SearchResponse(
        query=cleaned,
        setup=cfg.setup,
        level=level,
        hits=hits,
        query_shape=shape,
        formatted_query=cfg.format_query(cleaned),
        document_format_example=cfg.format_document(example_doc[:150], example_title),
        elapsed_ms=elapsed_ms,
        reranked=reranked,
        candidates_considered=candidates,
        topic_filter=topic,
        notes=notes,
    )


def search_all_setups(
    query: str,
    *,
    top_k: int = settings.DEFAULT_TOP_K,
    level: str = vs.ABSTRACT_LEVEL,
    topic: str | None = None,
    setups: Sequence[str] = ("A", "B", "C", "D"),
) -> dict[str, SearchResponse]:
    """Run the same query under several configurations, for side-by-side display."""
    return {
        name: search(query, name, top_k=top_k, level=level, topic=topic)
        for name in setups
    }


def rank_positions(response: SearchResponse) -> dict[str, int]:
    """Document id -> 1-based rank, for comparing orderings between setups."""
    positions: dict[str, int] = {}
    for doc_id in response.doc_ids():
        positions.setdefault(doc_id, len(positions) + 1)
    return positions


def compare_rankings(
    left: SearchResponse, right: SearchResponse
) -> list[dict[str, Any]]:
    """Per-document rank movement between two configurations."""
    left_ranks = rank_positions(left)
    right_ranks = rank_positions(right)

    titles: dict[str, str] = {}
    for response in (left, right):
        for hit in response.hits:
            titles.setdefault(hit.doc_id, hit.title)

    rows: list[dict[str, Any]] = []
    for doc_id in sorted(set(left_ranks) | set(right_ranks)):
        lhs = left_ranks.get(doc_id)
        rhs = right_ranks.get(doc_id)
        rows.append(
            {
                "doc_id": doc_id,
                "title": titles.get(doc_id, doc_id),
                f"rank_{left.setup}": lhs,
                f"rank_{right.setup}": rhs,
                "movement": (lhs - rhs) if (lhs and rhs) else None,
                "only_in": left.setup if rhs is None else (right.setup if lhs is None else None),
            }
        )

    rows.sort(key=lambda r: (r[f"rank_{left.setup}"] is None, r[f"rank_{left.setup}"] or 99))
    return rows
