"""Research Search — live semantic retrieval over the indexed corpus.

Every similarity score shown here is produced by embedding the query and
comparing it against stored document vectors in ChromaDB. No score on this
page is estimated or hardcoded.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from config import settings
from src import app_cache, benchmark_data as bd, retrieval_config, ui
from src import retrieval_engine as rengine
from src import vector_store as vs

ui.page_header(
    "Research Search",
    "Search the indexed agricultural research corpus. Choose an embedding "
    "configuration to see how the query and document input formatting changes what "
    "is retrieved and how it is scored.",
    eyebrow="Discover",
)

if not app_cache.require_index():
    st.stop()

model_info = app_cache.ensure_model_ready()
if model_info is None:
    st.stop()

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

st.session_state.setdefault("search_query", "")
st.session_state.setdefault("search_response", None)

_SETUP_SHORT_LABEL = {
    "A": "no prefixes",
    "B": "model-card prefixes",
    "C": "passage: on both",
    "D": "prefixes + title",
}


def _setup_option_label(setup: str) -> str:
    return f"Setup {setup} - {_SETUP_SHORT_LABEL.get(setup, '')}"


SUGGESTIONS = [
    "salt tolerant rice varieties",
    "drip irrigation water saving",
    "drought resistant wheat",
    "nitrogen use efficiency",
    "integrated pest management",
    "groundwater depletion management",
]

# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------

with st.form("search_form", border=False):
    query_col, button_col = st.columns([5, 1], vertical_alignment="bottom")
    with query_col:
        query = st.text_input(
            "Search query",
            value=st.session_state["search_query"],
            placeholder=f'e.g. "{bd.EXAMPLE_QUERY}"',
            help=(
                "Problem Statement 127 describes researchers typing short queries of "
                "3-6 words. Short queries are the asymmetric case the prefixes exist for."
            ),
        )
    with button_col:
        submitted = st.form_submit_button("Search", type="primary", width="stretch")

    opt1, opt2, opt3, opt4 = st.columns([1.5, 1.6, 1, 1.4], gap="medium")

    with opt1:
        setup_choice = st.selectbox(
            "Configuration",
            options=list(bd.SETUP_ORDER),
            index=list(bd.SETUP_ORDER).index(settings.DEFAULT_SETUP),
            format_func=_setup_option_label,
        )
    with opt2:
        topic_choice = st.selectbox(
            "Topic filter",
            options=["All topics"] + [t.key for t in settings.TOPICS],
            format_func=lambda k: "All topics" if k == "All topics" else settings.topic_label(k),
        )
    with opt3:
        top_k = st.number_input(
            "Top-K", min_value=1, max_value=settings.MAX_TOP_K, value=settings.DEFAULT_TOP_K, step=1
        )
    with opt4:
        granularity = st.selectbox(
            "Retrieval unit",
            options=[vs.ABSTRACT_LEVEL, vs.CHUNK_LEVEL],
            format_func=lambda v: "Abstract (benchmark unit)" if v == vs.ABSTRACT_LEVEL else "Passage chunk",
            help=(
                "Abstract level mirrors the problem statement, whose retrieval unit is a "
                "150-300 word abstract. Passage chunks are what the Research Copilot cites."
            ),
        )

    rerank = st.toggle(
        "Apply cross-encoder reranking",
        value=False,
        help=(
            "Retrieves a wider candidate pool, then rescores each candidate against the "
            "query with a cross-encoder. One of the two length-bias remedies in Task 127.3(c)."
        ),
    )

st.caption("Try: " + "  ·  ".join(f"`{s}`" for s in SUGGESTIONS))

# --------------------------------------------------------------------------
# Configuration explainer
# --------------------------------------------------------------------------

cfg = retrieval_config.get_config(setup_choice)
bench = bd.setup(setup_choice)

st.markdown(
    f"""<div class="as-card as-card-tight" style="display:flex;gap:1rem;
align-items:center;flex-wrap:wrap;margin-top:0.4rem">
<div style="font-size:0.95rem;font-weight:650">Setup {cfg.setup}</div>
{ui.correctness_pill(cfg.correctness)}
<div style="font-size:0.83rem;color:#475569;flex:1;min-width:16rem">
{html.escape(bench.description)}</div>
<div style="font-size:0.78rem;color:#64748B">
Query prefix <code>{html.escape(cfg.query_prefix_display)}</code> &nbsp;·&nbsp;
Document prefix <code>{html.escape(cfg.doc_prefix_display)}</code>{' &nbsp;·&nbsp; title prepended' if cfg.prepend_title else ''}
</div></div>""",
    unsafe_allow_html=True,
)

limitation = retrieval_config.describe_limitations()
if limitation:
    st.warning(limitation, icon=":material/warning:")

# --------------------------------------------------------------------------
# Execute
# --------------------------------------------------------------------------

if submitted and query.strip():
    st.session_state["search_query"] = query
    try:
        with st.spinner("Embedding query and searching..."):
            st.session_state["search_response"] = app_cache.run_search(
                query=query,
                setup=setup_choice,
                top_k=int(top_k),
                level=granularity,
                topic=None if topic_choice == "All topics" else topic_choice,
                rerank=rerank,
            )
    except rengine.EmptyQueryError as exc:
        st.warning(str(exc), icon=":material/info:")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Search failed: {exc}", icon=":material/error:")
elif submitted:
    st.warning("Enter a search query.", icon=":material/info:")

response: rengine.SearchResponse | None = st.session_state.get("search_response")

if response is None:
    st.info(
        "Enter a query above to run a live search against the indexed corpus.",
        icon=":material/search:",
    )
    st.stop()

# --------------------------------------------------------------------------
# What was actually embedded
# --------------------------------------------------------------------------

ui.section_label("Embedding input for this configuration")

fmt_left, fmt_right = st.columns(2, gap="medium")

with fmt_left:
    wrong_query_prefix = cfg.query_prefix == retrieval_config.PASSAGE_PREFIX
    ui.io_block(
        "Query, as embedded",
        cfg.query_prefix,
        response.query,
        prefix_is_wrong=wrong_query_prefix,
    )
    if wrong_query_prefix:
        st.caption(
            "This setup labels the question as a passage. The model was trained to "
            "treat the two roles differently, so this misstates what the text is."
        )
    elif not cfg.query_prefix:
        st.caption(
            "No prefix is applied. The model was trained with one present, so this "
            "input is outside its training distribution."
        )
    else:
        st.caption("This matches the format specified by the model card.")

with fmt_right:
    top_hit = response.hits[0] if response.hits else None
    ui.io_block(
        "Document, as embedded",
        cfg.doc_prefix,
        top_hit.text if top_hit else "Research abstract text...",
        title=top_hit.title if (cfg.prepend_title and top_hit) else None,
    )
    if cfg.prepend_title:
        st.caption(
            "Setup D prepends the paper title inside the passage, adding a dense, "
            "query-like statement of the document's subject."
        )
    elif cfg.doc_prefix:
        st.caption("Documents carry the `passage: ` prefix the model card specifies.")
    else:
        st.caption("Documents carry no prefix, as in the system as originally built.")

# --------------------------------------------------------------------------
# Query shape
# --------------------------------------------------------------------------

shape = response.query_shape
shape_kind = "good" if shape.matches_benchmark_profile else "warn"
st.markdown(
    f"""<div class="as-card as-card-tight" style="display:flex;gap:0.75rem;
align-items:center;flex-wrap:wrap">
{ui.pill(f"{shape.word_count} words", shape_kind)}
<div style="font-size:0.82rem;color:#475569;flex:1;min-width:20rem">
{html.escape(shape.note)}</div></div>""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

for note in response.notes:
    if "No results" in note:
        st.warning(note, icon=":material/search_off:")

ui.section_label(
    f"Results — {len(response.hits)} shown"
    + (f" of {response.candidates_considered} candidates" if response.reranked else "")
)

meta_a, meta_b, meta_c, meta_d = st.columns(4, gap="medium")
with meta_a:
    ui.metric_card("Results", str(len(response.hits)), accent="blue")
with meta_b:
    ui.metric_card("Search time", f"{response.elapsed_ms:.0f} ms", accent="blue")
with meta_c:
    mean_len = response.mean_result_length
    ui.metric_card(
        "Mean result length",
        f"{mean_len:.0f} words" if mean_len else "-",
        "Compare against the corpus average on the Length Bias page",
        accent="violet",
    )
with meta_d:
    ui.metric_card(
        "Reranking",
        "Applied" if response.reranked else "Off",
        "Cross-encoder" if response.reranked else "Bi-encoder order",
        accent="green" if response.reranked else "blue",
    )

st.markdown("")

if response.is_empty:
    st.info("No documents matched. Try a broader query or clear the topic filter.")
    st.stop()


def _pdf_download(path_str: str, label: str) -> None:
    path = Path(path_str)
    if not path.exists():
        st.caption("Source PDF not found on disk.")
        return
    try:
        data = path.read_bytes()
    except OSError as exc:
        st.caption(f"Could not read source PDF: {exc}")
        return
    st.download_button(
        label,
        data=data,
        file_name=path.name,
        mime="application/pdf",
        key=f"dl_{label}_{path.name}",
        width="stretch",
    )


for hit in response.hits:
    rerank_note = ""
    if hit.rerank_score is not None and hit.rank_change:
        direction = "up" if hit.rank_change > 0 else "down"
        colour = settings.Theme.GREEN if hit.rank_change > 0 else settings.Theme.AMBER
        rerank_note = (
            f'<span style="color:{colour};font-weight:600">'
            f"{direction} {abs(hit.rank_change)} from #{hit.original_rank}</span>"
        )

    section_bit = f"<span>{html.escape(hit.section)}, p.{hit.page_number}</span>" if hit.section else ""

    # Optional slots are concatenated onto adjacent lines rather than given
    # lines of their own: an empty slot would otherwise leave a blank line,
    # which ends the Markdown HTML block and leaks the rest as literal text.
    ce_bit = (
        f'<div style="font-size:0.72rem;color:#7C3AED;margin-top:0.2rem">'
        f"ce {hit.rerank_score:+.2f}</div>"
        if hit.rerank_score is not None
        else ""
    )

    st.markdown(
        f"""<div class="as-result">
<div style="display:flex;justify-content:space-between;gap:1rem;align-items:flex-start">
<div style="flex:1">
<span class="as-result-rank">{hit.rank}</span>
<span class="as-result-title">{html.escape(hit.title)}</span>
<div class="as-result-meta">
<span>{html.escape(settings.topic_label(hit.topic))}</span>
<span>{hit.word_count} words</span>{section_bit}
<span>{html.escape(hit.doc_id)}</span>{rerank_note}
</div>
</div>
<div style="text-align:right;white-space:nowrap">
<div class="as-score">{hit.similarity:.4f}</div>
<div style="font-size:0.66rem;color:#94A3B8;text-transform:uppercase;
letter-spacing:0.05em">cosine</div>{ce_bit}
</div>
</div>
<div class="as-result-snippet">{html.escape(hit.preview(300))}</div>
</div>""",
        unsafe_allow_html=True,
    )

    with st.expander(f"Full text and source — {hit.doc_id}"):
        text_col, side_col = st.columns([3, 1], gap="medium")
        with text_col:
            st.markdown(
                f'<div style="font-size:0.855rem;line-height:1.62;color:#334155">'
                f"{html.escape(hit.text)}</div>",
                unsafe_allow_html=True,
            )
        with side_col:
            st.markdown(
                f"""<div style="font-size:0.78rem;line-height:1.75;color:#475569">
<strong>Document</strong><br>{html.escape(hit.doc_id)}<br><br>
<strong>Topic</strong><br>{html.escape(settings.topic_label(hit.topic))}<br><br>
<strong>Length</strong><br>{hit.word_count} words<br><br>
<strong>Cosine similarity</strong><br>{hit.similarity:.6f}
</div>""",
                unsafe_allow_html=True,
            )
            if hit.source_filename:
                st.caption(hit.source_filename)
            _pdf_download(hit.source_path, "Download PDF")

st.caption(
    "Similarity is cosine distance converted to similarity by ChromaDB. Vectors are "
    "L2 normalised, so cosine similarity and dot product are equivalent here."
)
