"""Retrieval-augmented generation over the indexed research corpus.

Pipeline, as specified for the Research Copilot:

    1. receive the user's question
    2. maintain conversation context
    3. apply the correct query instruction for the active setup
    4. generate the query embedding
    5. retrieve relevant document chunks
    6. optionally rerank the retrieved results
    7. construct context from the retrieved documents
    8. pass context and question to the LLM
    9. generate a grounded response
    10. display source citations

Two guarantees hold regardless of configuration:

* Retrieval is always real. Steps 3-7 run whether or not an LLM is available.
* An answer is never invented. With no provider configured, the pipeline
  returns the retrieved evidence and says plainly that no model wrote an
  answer, rather than composing one itself.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field, replace

from config import settings
from src import llm_provider, retrieval_engine as rengine
from src import vector_store as vs
from src.conversation_manager import Citation, Conversation

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_CHUNKS = 6
MAX_CONTEXT_CHARS = 9000

# A single highly relevant document can otherwise fill every context slot with
# its own chunks, which gives the model one source to cite and hides the rest
# of the corpus. Capping per document trades a little top-rank similarity for
# evidence that actually spans sources.
MAX_CHUNKS_PER_DOCUMENT = 2
DIVERSITY_CANDIDATE_MULTIPLIER = 3

SYSTEM_PROMPT = """\
You are a research assistant for an agricultural research database. You answer \
strictly from the numbered research extracts supplied with each question.

Rules you must follow:

1. Use only the supplied extracts. Do not add facts from your own knowledge, \
even if you are confident they are correct.
2. Cite every factual claim with the bracketed number of the extract that \
supports it, like [1] or [2][3]. Place the citation immediately after the claim.
3. Never invent a citation number. Only use numbers that appear in the extracts.
4. If the extracts do not contain enough information to answer, say so \
explicitly and state what is missing. Do not fill the gap with plausible \
general knowledge.
5. Distinguish evidence from interpretation. When you reason beyond what an \
extract states, mark it clearly, for example "the extracts do not say directly, \
but ...".
6. These documents are synthetic demonstration material. Describe what they \
report; never present their contents as established scientific fact or cite \
them as real published research.
7. Be concise and specific. Prefer the concrete detail in an extract over a \
general statement.

Write in clear prose. Use short paragraphs, and a bulleted list only when \
comparing several items."""


@dataclass
class RAGResponse:
    question: str
    answer: str
    citations: list[Citation]
    retrieved: list[rengine.SearchHit]
    setup: str
    generated: bool
    provider: str = "none"
    model: str = ""
    error: str | None = None
    retrieval_query: str = ""
    query_was_expanded: bool = False
    reranked: bool = False
    elapsed_ms: float = 0.0
    usage: dict = field(default_factory=dict)

    @property
    def evidence_only(self) -> bool:
        """True when retrieval ran but no model produced the answer."""
        return not self.generated

    @property
    def cited_markers(self) -> set[int]:
        return {int(m) for m in re.findall(r"\[(\d+)\]", self.answer)}

    @property
    def uncited_citations(self) -> list[Citation]:
        """Retrieved sources the answer did not actually reference."""
        used = self.cited_markers
        return [c for c in self.citations if c.marker not in used]

    @property
    def invalid_markers(self) -> set[int]:
        """Citation numbers in the answer with no matching source.

        A non-empty set means the model fabricated a citation; the UI surfaces
        this rather than letting it pass.
        """
        valid = {c.marker for c in self.citations}
        return self.cited_markers - valid


def diversify_by_document(
    hits: list[rengine.SearchHit],
    *,
    limit: int,
    max_per_document: int = MAX_CHUNKS_PER_DOCUMENT,
) -> list[rengine.SearchHit]:
    """Cap how many chunks any one document contributes, preserving order.

    Ranking order is otherwise untouched: this removes surplus chunks from
    over-represented documents rather than reordering by score. If the cap
    leaves too few results, the dropped chunks are added back by rank so the
    model is never starved of context.
    """
    kept: list[rengine.SearchHit] = []
    overflow: list[rengine.SearchHit] = []
    per_doc: dict[str, int] = {}

    for hit in hits:
        count = per_doc.get(hit.doc_id, 0)
        if count < max_per_document:
            kept.append(hit)
            per_doc[hit.doc_id] = count + 1
        else:
            overflow.append(hit)
        if len(kept) >= limit:
            break

    if len(kept) < limit:
        kept.extend(overflow[: limit - len(kept)])

    return [replace(hit, rank=position) for position, hit in enumerate(kept, start=1)]


def build_context(hits: list[rengine.SearchHit]) -> tuple[str, list[Citation]]:
    """Render retrieved chunks as numbered extracts, with matching citations."""
    blocks: list[str] = []
    citations: list[Citation] = []
    used = 0

    for marker, hit in enumerate(hits, start=1):
        block = (
            f"[{marker}] {hit.title}"
            f" ({hit.section}, page {hit.page_number})\n{hit.text}"
        )
        if used + len(block) > MAX_CONTEXT_CHARS:
            logger.info("Context budget reached; using %d of %d extracts.", marker - 1, len(hits))
            break
        used += len(block)
        blocks.append(block)
        citations.append(
            Citation(
                marker=marker,
                doc_id=hit.doc_id,
                title=hit.title,
                section=hit.section,
                page_number=hit.page_number,
                source_filename=hit.source_filename,
                source_path=hit.source_path,
                snippet=hit.preview(300),
                similarity=hit.similarity,
            )
        )

    return "\n\n".join(blocks), citations


def build_user_prompt(question: str, context: str, history: str = "") -> str:
    parts: list[str] = []
    if history:
        parts.append(f"Earlier in this conversation:\n{history}\n")
    parts.append(f"Research extracts:\n\n{context}\n")
    parts.append(f"Researcher's question: {question}")
    parts.append(
        "\nAnswer using only the extracts above, citing each claim by its "
        "bracketed number."
    )
    return "\n".join(parts)


def _evidence_only_answer(
    hits: list[rengine.SearchHit], reason: str, *, call_failed: bool = False
) -> str:
    """Text used when no model generated an answer.

    Deliberately a description of the evidence, not an answer to the question:
    the application must never pass its own composition off as a model response.

    ``call_failed`` distinguishes "no provider configured" from "a provider is
    configured but the request failed", which need different wording and lead
    the reader to different fixes.
    """
    headline = (
        "**The language model request failed, so no answer has been generated.**"
        if call_failed
        else "**No language model is configured, so no answer has been generated.**"
    )

    if not hits:
        return (
            "No passages in the indexed corpus matched this question closely enough "
            "to serve as evidence, and no answer was generated.\n\n"
            f"_{reason}_"
        )

    lines = [
        headline,
        "",
        "Retrieval ran normally. The passages below are the evidence the Copilot "
        "would have been given, ranked by relevance to the question:",
        "",
    ]
    for marker, hit in enumerate(hits, start=1):
        lines.append(
            f"**[{marker}] {hit.title}** — {hit.section}, p.{hit.page_number} "
            f"(similarity {hit.similarity:.3f})"
        )
        lines.append(f"> {hit.preview(320)}")
        lines.append("")

    suffix = (
        "Retry, or see SETUP.md to check the provider configuration."
        if call_failed
        else "See SETUP.md to enable generated answers."
    )
    lines.append(f"_{reason} {suffix}_")
    return "\n".join(lines)


def answer_question(
    question: str,
    conversation: Conversation | None = None,
    *,
    setup: str = settings.DEFAULT_SETUP,
    top_k: int = DEFAULT_CONTEXT_CHUNKS,
    topic: str | None = None,
    rerank: bool = True,
    level: str = vs.CHUNK_LEVEL,
) -> RAGResponse:
    """Run the full RAG pipeline for one question."""
    started = time.perf_counter()
    question = question.strip()

    if not question:
        return RAGResponse(
            question="", answer="Ask a question to begin.", citations=[], retrieved=[],
            setup=setup, generated=False, error="Empty question.",
        )

    # Steps 2-3: conversation context shapes the retrieval query.
    retrieval_query, expanded = (
        conversation.build_retrieval_query(question) if conversation else (question, False)
    )

    # Steps 4-6: real embedding, real vector search, optional reranking.
    try:
        search_response = rengine.search(
            retrieval_query,
            setup,
            top_k=top_k * DIVERSITY_CANDIDATE_MULTIPLIER,
            level=level,
            topic=topic,
            rerank=rerank,
        )
        hits = diversify_by_document(search_response.hits, limit=top_k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Retrieval failed")
        return RAGResponse(
            question=question,
            answer=f"Retrieval failed: {exc}",
            citations=[], retrieved=[], setup=setup, generated=False,
            error=str(exc),
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    # Step 7: assemble numbered context.
    context, citations = build_context(hits)

    status = llm_provider.provider_status()
    if not status.configured:
        return RAGResponse(
            question=question,
            answer=_evidence_only_answer(hits, status.reason),
            citations=citations,
            retrieved=hits,
            setup=setup,
            generated=False,
            provider=status.provider,
            error=status.reason,
            retrieval_query=retrieval_query,
            query_was_expanded=expanded,
            reranked=search_response.reranked,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    if not hits:
        return RAGResponse(
            question=question,
            answer=(
                "Nothing in the indexed corpus matches this question closely enough "
                "to answer it from the available evidence."
            ),
            citations=[], retrieved=[], setup=setup, generated=False,
            provider=status.provider, model=status.model,
            error="No passages retrieved.",
            retrieval_query=retrieval_query,
            query_was_expanded=expanded,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    # Steps 8-9: grounded generation.
    history = conversation.build_history_prompt() if conversation else ""
    llm_response = llm_provider.generate(
        SYSTEM_PROMPT, build_user_prompt(question, context, history)
    )

    if llm_response.failed:
        reason = llm_response.error or "The language model did not return an answer."
        return RAGResponse(
            question=question,
            answer=_evidence_only_answer(hits, reason, call_failed=True),
            citations=citations,
            retrieved=hits,
            setup=setup,
            generated=False,
            provider=llm_response.provider,
            model=llm_response.model,
            error=reason,
            retrieval_query=retrieval_query,
            query_was_expanded=expanded,
            reranked=search_response.reranked,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    return RAGResponse(
        question=question,
        answer=llm_response.text,
        citations=citations,
        retrieved=hits,
        setup=setup,
        generated=True,
        provider=llm_response.provider,
        model=llm_response.model,
        retrieval_query=retrieval_query,
        query_was_expanded=expanded,
        reranked=search_response.reranked,
        elapsed_ms=(time.perf_counter() - started) * 1000,
        usage=llm_response.usage,
    )


# --------------------------------------------------------------------------
# Prepared capabilities (architecture hooks)
# --------------------------------------------------------------------------

TASK_PROMPTS: dict[str, str] = {
    "summarise": (
        "Summarise what the supplied extracts report, in under 180 words. "
        "Cover only what the extracts actually state."
    ),
    "compare": (
        "Compare the approaches described in the supplied extracts. Identify where "
        "they agree, where they differ, and on what basis each is recommended. "
        "Present the comparison as a short bulleted list."
    ),
    "discover": (
        "List the distinct research themes present in the supplied extracts, with "
        "one sentence of description each, citing the extract that supports each theme."
    ),
    "gaps": (
        "Identify questions that the supplied extracts raise but do not answer. "
        "Present these as exploratory observations about THIS small corpus only. "
        "Begin with a sentence making clear that these are gaps in the retrieved "
        "extracts, not gaps in agricultural research as a field. Do not claim that "
        "any topic is under-researched generally."
    ),
}


def run_task(
    task: str,
    question: str,
    conversation: Conversation | None = None,
    **kwargs,
) -> RAGResponse:
    """Run a prepared analytical task over retrieved context.

    Supports the advanced capabilities the Copilot is specified to prepare for:
    summarisation, comparison, discovery and research-gap identification. The
    gap prompt is deliberately constrained to the retrieved corpus, since this
    is a 15-document synthetic set and any broader claim would be unfounded.
    """
    instruction = TASK_PROMPTS.get(task)
    if instruction is None:
        raise KeyError(f"Unknown task {task!r}; expected one of {sorted(TASK_PROMPTS)}")
    return answer_question(f"{question}\n\n{instruction}", conversation, **kwargs)
