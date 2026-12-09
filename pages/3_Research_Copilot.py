"""Research Copilot — conversational RAG over the indexed research corpus.

Retrieval is always real. Generation happens only when a language model is
configured; otherwise the page shows the retrieved evidence and states
plainly that no model produced an answer.
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from config import settings
from src import app_cache, llm_provider, rag_pipeline, ui
from src import vector_store as vs
from src.conversation_manager import Conversation

ui.page_header(
    "Research Copilot",
    "Ask questions about the indexed agricultural research. Each answer is grounded "
    "in retrieved passages and cites the documents that support it.",
    eyebrow="Discover",
)

if not app_cache.require_index():
    st.stop()

if app_cache.ensure_model_ready() is None:
    st.stop()

# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------

if "conversation" not in st.session_state:
    st.session_state["conversation"] = Conversation()
st.session_state.setdefault("pending_question", None)
st.session_state.setdefault("pending_task", None)

conversation: Conversation = st.session_state["conversation"]
status = llm_provider.provider_status()

SUGGESTED = [
    "What are the effects of soil salinity on rice productivity?",
    "What are the major challenges in drought-resistant crop development?",
    "Compare different irrigation techniques.",
    "Explain the relationship between soil nutrients and crop productivity.",
    "What are the advantages of pest-resistant crop varieties?",
]

TASKS = {
    "summarise": ("Summarise", "Condense what the retrieved extracts report"),
    "compare": ("Compare", "Contrast the approaches the extracts describe"),
    "discover": ("Find themes", "List the research themes present in the corpus"),
    "gaps": ("Research gaps", "Questions the retrieved extracts raise but do not answer"),
}

# --------------------------------------------------------------------------
# Mode banner
# --------------------------------------------------------------------------

if status.configured:
    st.markdown(
        f"""<div class="as-provenance-bar as-provenance-local">
{ui.pill("Generated answers enabled", "good")}
<div>Answers are written by <strong>{html.escape(status.provider)}</strong>
({html.escape(status.model)}) using only the retrieved passages as evidence.</div>
</div>""",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""<div class="as-provenance-bar as-provenance-assumption">
{ui.pill("Evidence-only mode", "warn")}
<div><strong>No language model is configured, so no answers are generated.</strong>
Retrieval, ranking and citation all run normally, and the Copilot shows the
passages an answer would have been written from. It does not compose an answer
itself and present it as a model response. {html.escape(status.reason)}
See <code>SETUP.md</code> to enable generation.</div></div>""",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------

with st.expander("Retrieval settings", expanded=False):
    c1, c2, c3, c4 = st.columns([1.3, 1.5, 1, 1.2], gap="medium")
    with c1:
        setup_choice = st.selectbox(
            "Configuration",
            options=["A", "B", "C", "D"],
            index=["A", "B", "C", "D"].index(settings.DEFAULT_SETUP),
            format_func=lambda s: f"Setup {s}",
            help="Which embedding input format to retrieve with.",
        )
    with c2:
        topic_choice = st.selectbox(
            "Topic filter",
            options=["All topics"] + [t.key for t in settings.TOPICS],
            format_func=lambda k: "All topics" if k == "All topics" else settings.topic_label(k),
        )
    with c3:
        context_k = st.number_input(
            "Context passages", min_value=2, max_value=12,
            value=rag_pipeline.DEFAULT_CONTEXT_CHUNKS, step=1,
        )
    with c4:
        use_rerank = st.toggle("Rerank", value=True, help="Cross-encoder reranking of candidates.")

    st.caption(
        f"At most {rag_pipeline.MAX_CHUNKS_PER_DOCUMENT} passages are taken from any "
        "single document, so the evidence spans sources rather than quoting one "
        "document repeatedly."
    )

# --------------------------------------------------------------------------
# Suggested questions and conversation controls
# --------------------------------------------------------------------------

if conversation.is_empty:
    ui.section_label("Suggested questions")
    cols = st.columns(len(SUGGESTED[:3]), gap="small")
    for col, question in zip(cols, SUGGESTED[:3]):
        with col:
            if st.button(question, key=f"sug_{question[:24]}", width="stretch"):
                st.session_state["pending_question"] = question
                st.rerun()
    cols2 = st.columns(len(SUGGESTED[3:]), gap="small")
    for col, question in zip(cols2, SUGGESTED[3:]):
        with col:
            if st.button(question, key=f"sug_{question[:24]}", width="stretch"):
                st.session_state["pending_question"] = question
                st.rerun()
else:
    left, right = st.columns([3, 1], gap="medium")
    with left:
        ui.section_label(f"Conversation — {len(conversation.user_turns)} question(s)")
    with right:
        if st.button("Clear conversation", width="stretch", icon=":material/delete_sweep:"):
            conversation.clear()
            st.rerun()

# --------------------------------------------------------------------------
# Render history
# --------------------------------------------------------------------------


def _render_citations(turn) -> None:
    if not turn.citations:
        return
    with st.expander(f"Sources — {len(turn.citations)} passage(s) cited", expanded=False):
        for citation in turn.citations:
            st.markdown(
                f"""<div class="as-citation">
<span class="as-citation-ref">[{citation.marker}]</span>
<strong>{html.escape(citation.title)}</strong>
<div class="as-citation-src">
{html.escape(citation.location)} &nbsp;·&nbsp;
{html.escape(citation.doc_id)} &nbsp;·&nbsp;
similarity {citation.similarity:.3f} &nbsp;·&nbsp;{html.escape(citation.source_filename)}
</div>
<div style="margin-top:0.4rem;font-size:0.8rem;color:#475569;
line-height:1.55">{html.escape(citation.snippet)}</div>
</div>""",
                unsafe_allow_html=True,
            )
            source = Path(citation.source_path)
            if source.exists():
                try:
                    st.download_button(
                        f"Open source PDF — {source.name}",
                        data=source.read_bytes(),
                        file_name=source.name,
                        mime="application/pdf",
                        key=f"cite_dl_{id(turn)}_{citation.marker}",
                    )
                except OSError:
                    st.caption("Source PDF could not be read.")


for turn in conversation.turns:
    with st.chat_message("user" if turn.role == "user" else "assistant"):
        if turn.role == "user":
            st.markdown(turn.content)
            continue

        if turn.error and not turn.generated:
            st.markdown(turn.content)
        else:
            st.markdown(turn.content)

        meta_bits = []
        if turn.setup:
            meta_bits.append(f"Setup {turn.setup}")
        if turn.metadata.get("provider") and turn.generated:
            meta_bits.append(f"{turn.metadata['provider']} · {turn.metadata.get('model','')}")
        if turn.metadata.get("elapsed_ms"):
            meta_bits.append(f"{turn.metadata['elapsed_ms']:.0f} ms")
        if turn.metadata.get("reranked"):
            meta_bits.append("reranked")
        if not turn.generated:
            meta_bits.append("not model-generated")
        if meta_bits:
            st.caption(" · ".join(meta_bits))

        invalid = turn.metadata.get("invalid_markers")
        if invalid:
            st.error(
                "The answer referenced citation "
                f"{', '.join(f'[{m}]' for m in sorted(invalid))}, which does not match "
                "any retrieved source. Treat that claim as unsupported.",
                icon=":material/report:",
            )

        _render_citations(turn)

# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

typed = st.chat_input("Ask about the indexed agricultural research...")

if not conversation.is_empty:
    ui.section_label("Analytical tasks")
    task_cols = st.columns(len(TASKS), gap="small")
    for col, (key, (label, helptext)) in zip(task_cols, TASKS.items()):
        with col:
            if st.button(label, key=f"task_{key}", help=helptext, width="stretch"):
                st.session_state["pending_task"] = key
                st.rerun()

question = typed or st.session_state.pop("pending_question", None)
task = st.session_state.pop("pending_task", None)

if task and not question:
    question = conversation.last_user_message or "Summarise the indexed research."

if question:
    conversation.add_user(question)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        spinner_text = (
            "Retrieving evidence and generating an answer..."
            if status.configured
            else "Retrieving evidence..."
        )
        with st.spinner(spinner_text):
            try:
                if task:
                    response = rag_pipeline.run_task(
                        task,
                        question,
                        conversation,
                        setup=setup_choice,
                        top_k=int(context_k),
                        topic=None if topic_choice == "All topics" else topic_choice,
                        rerank=use_rerank,
                    )
                else:
                    response = rag_pipeline.answer_question(
                        question,
                        conversation,
                        setup=setup_choice,
                        top_k=int(context_k),
                        topic=None if topic_choice == "All topics" else topic_choice,
                        rerank=use_rerank,
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"The Copilot failed: {exc}", icon=":material/error:")
                st.stop()

        conversation.add_assistant(
            response.answer,
            citations=response.citations,
            retrieved_ids=[h.doc_id for h in response.retrieved],
            setup=response.setup,
            generated=response.generated,
            error=response.error,
            metadata={
                "provider": response.provider,
                "model": response.model,
                "elapsed_ms": response.elapsed_ms,
                "reranked": response.reranked,
                "query_was_expanded": response.query_was_expanded,
                "retrieval_query": response.retrieval_query,
                "invalid_markers": sorted(response.invalid_markers),
            },
        )
    st.rerun()

# --------------------------------------------------------------------------
# Retrieved context panel
# --------------------------------------------------------------------------

if not conversation.is_empty:
    last_assistant = next(
        (t for t in reversed(conversation.turns) if t.role == "assistant"), None
    )
    if last_assistant and last_assistant.retrieved_ids:
        ui.section_label("Retrieved context for the most recent answer")

        registry = app_cache.cached_registry()
        unique_ids: list[str] = []
        for doc_id in last_assistant.retrieved_ids:
            if doc_id not in unique_ids:
                unique_ids.append(doc_id)

        meta = last_assistant.metadata
        if meta.get("query_was_expanded"):
            st.caption(
                "This was treated as a follow-up, so earlier turns were folded into the "
                f"retrieval query: `{meta.get('retrieval_query','')}`"
            )

        cols = st.columns(min(4, len(unique_ids)) or 1, gap="medium")
        for position, doc_id in enumerate(unique_ids[:4]):
            info = registry.get(doc_id, {})
            with cols[position % len(cols)]:
                ui.metric_card(
                    info.get("topic_label") or settings.topic_label(info.get("topic", "")),
                    info.get("title", doc_id)[:38],
                    f"{info.get('abstract_word_count', 0)} word abstract · "
                    f"{info.get('chunk_count', 0)} chunks",
                    accent="violet",
                )

st.caption(
    "Passages are retrieved from the chunk-level index. Citations identify the document "
    "title, section, page number and source filename, and the source PDF can be opened "
    "from each citation."
)
