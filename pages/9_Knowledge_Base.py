"""Knowledge Base — PDF upload, indexing status and document management."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings
from src import app_cache, corpus_spec, ui
from src import indexing_pipeline as pipeline
from src import vector_store as vs
from src.pdf_processor import PDFExtractionError, extract_pdf

ui.page_header(
    "Knowledge Base",
    "Manage the indexed research corpus: upload new PDFs, inspect extracted text and "
    "chunking, re-index after changes, and remove documents.",
    eyebrow="Discover",
)

ui.synthetic_notice(
    "Uploaded PDFs are your own and are not marked synthetic unless they carry the "
    "banner themselves."
)

tab_docs, tab_upload, tab_index = st.tabs(
    ["Indexed documents", "Upload", "Index health"]
)

registry = app_cache.cached_registry()

# ==========================================================================
# TAB 1 — Indexed documents
# ==========================================================================

EVAL_SOURCE = "evaluation corpus"
UPLOAD_SOURCE = "upload"


def _document_rows() -> list[dict]:
    """Every document the application knows about, indexed or not.

    The 100-document evaluation corpus is listed from ``corpus_spec``, not
    from the index, so a document that has not been indexed yet still appears
    with its topic, word count and length band and a status of "not indexed".
    Uploads are appended and labelled as such.
    """
    rows: list[dict] = []
    for doc in corpus_spec.DOCUMENTS:
        entry = registry.get(doc.doc_id, {})
        rows.append(
            {
                "Doc ID": doc.doc_id,
                "Title": doc.title,
                "Topic": settings.topic_label(doc.topic),
                "topic_key": doc.topic,
                "Abstract words": doc.abstract_word_count,
                "Length band": corpus_spec.BAND_LABELS[doc.intended_length_band],
                "band_key": doc.intended_length_band,
                "Pages": entry.get("page_count", 0),
                "Chunks": entry.get("chunk_count", 0),
                "Status": "indexed" if entry else "not indexed",
                "Source": EVAL_SOURCE,
            }
        )
    for entry in registry.values():
        doc_id = entry.get("doc_id", "")
        if doc_id in corpus_spec.EVALUATION_CORPUS_IDS:
            continue
        words = entry.get("abstract_word_count", 0)
        band = corpus_spec.band_for_word_count(words)
        rows.append(
            {
                "Doc ID": doc_id,
                "Title": entry.get("title", ""),
                "Topic": settings.topic_label(entry.get("topic", "")),
                "topic_key": entry.get("topic", ""),
                "Abstract words": words,
                "Length band": corpus_spec.BAND_LABELS.get(band, "outside 150–300"),
                "band_key": band,
                "Pages": entry.get("page_count", 0),
                "Chunks": entry.get("chunk_count", 0),
                "Status": "indexed",
                "Source": UPLOAD_SOURCE,
            }
        )
    rows.sort(key=lambda r: (r["Source"] != EVAL_SOURCE, r["Doc ID"]))
    return rows


with tab_docs:
    all_rows = _document_rows()
    eval_rows = [r for r in all_rows if r["Source"] == EVAL_SOURCE]
    upload_rows = [r for r in all_rows if r["Source"] == UPLOAD_SOURCE]
    indexed_eval = sum(1 for r in eval_rows if r["Status"] == "indexed")
    total_chunks = sum(d.get("chunk_count", 0) for d in registry.values())

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        ui.metric_card(
            "Evaluation corpus",
            f"{indexed_eval}/{len(eval_rows)}",
            "indexed",
            accent="green" if indexed_eval == len(eval_rows) else "amber",
        )
    with m2:
        ui.metric_card("Chunks", str(total_chunks), "across all documents", accent="blue")
    with m3:
        ui.metric_card(
            "Subtopics",
            str(len({r["topic_key"] for r in eval_rows})),
            f"{len(eval_rows) // max(len({r['topic_key'] for r in eval_rows}), 1)} documents each",
            accent="violet",
        )
    with m4:
        ui.metric_card(
            "Uploaded",
            str(len(upload_rows)),
            "searchable, not evaluated",
            accent="green" if upload_rows else "blue",
        )

    st.markdown(
        f"""<div class="as-card as-card-tight"
style="box-shadow:inset 3px 0 0 0 {settings.Theme.BLUE}">
<div style="font-size:0.845rem;color:#475569;line-height:1.65">
<strong>The evaluation corpus is fixed.</strong> The
{len(eval_rows)} documents labelled <em>{EVAL_SOURCE}</em> below are the ones
the Experiment Lab and the Length Bias Analysis measure, and the 30 graded
queries are labelled against exactly this set. PDFs you upload are extracted,
chunked and indexed, so they are searchable on the Research Search and Research
Copilot pages — but they are never added to the evaluation set and cannot
change Recall@K, nDCG@10 or any relevance label. Deleting an evaluation
document does not change the labels either; it makes that document
unretrievable, the stored experiment stale, and the page will say so and offer
a re-run.
</div></div>""",
        unsafe_allow_html=True,
    )

    if not registry:
        st.info(
            "Nothing is indexed yet, so every document below reads \"not indexed\". "
            "Use the Index health tab to build the index from the demonstration "
            "corpus.",
            icon=":material/database:",
        )

    ui.section_label("All documents")

    f1, f2, f3 = st.columns([1.4, 1, 1], gap="medium")
    with f1:
        topic_filter = st.selectbox(
            "Subtopic",
            options=["All subtopics"] + sorted({r["topic_key"] for r in all_rows}),
            format_func=lambda k: (
                "All subtopics" if k == "All subtopics" else settings.topic_label(k)
            ),
        )
    with f2:
        band_filter = st.selectbox(
            "Length band",
            options=["All lengths", *corpus_spec.BAND_ORDER],
            format_func=lambda k: (
                "All lengths" if k == "All lengths" else corpus_spec.BAND_LABELS[k]
            ),
        )
    with f3:
        source_filter = st.selectbox(
            "Source", options=["All sources", EVAL_SOURCE, UPLOAD_SOURCE]
        )

    visible_rows = [
        r
        for r in all_rows
        if (topic_filter == "All subtopics" or r["topic_key"] == topic_filter)
        and (band_filter == "All lengths" or r["band_key"] == band_filter)
        and (source_filter == "All sources" or r["Source"] == source_filter)
    ]

    page_size = st.radio(
        "Rows per page",
        [25, 50, 100],
        index=0,
        horizontal=True,
        key="kb_page_size",
    )
    n_pages = max((len(visible_rows) + page_size - 1) // page_size, 1)
    page = 1
    if n_pages > 1:
        page = st.number_input(
            "Page", min_value=1, max_value=n_pages, value=1, step=1, key="kb_page"
        )
    start = (int(page) - 1) * page_size
    page_rows = visible_rows[start : start + page_size]

    display_columns = [
        "Doc ID", "Title", "Topic", "Abstract words", "Length band",
        "Pages", "Chunks", "Status", "Source",
    ]
    st.dataframe(
        pd.DataFrame(page_rows, columns=display_columns),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Showing {len(page_rows)} of {len(visible_rows)} matching documents "
        f"({len(all_rows)} in total: {len(eval_rows)} in the fixed evaluation corpus, "
        f"{len(upload_rows)} uploaded)"
        + (f" — page {int(page)} of {n_pages}." if n_pages > 1 else ".")
    )

    ui.section_label("Document detail")

    inspectable = [r["Doc ID"] for r in visible_rows if r["Status"] == "indexed"]
    if not inspectable:
        st.caption(
            "None of the documents matching these filters is indexed, so there is no "
            "extracted text or chunking to inspect."
        )
        selected = None
    else:
        selected = st.selectbox(
            "Select a document",
            options=inspectable,
            format_func=lambda doc_id: (
                f"{doc_id} — {registry.get(doc_id, {}).get('title', '')[:48]}"
            ),
        )

    if selected:
        doc = registry.get(selected, {})
        detail_left, detail_right = st.columns([2.2, 1], gap="medium")

        with detail_left:
            st.markdown(
                f"""<div class="as-card">
<div style="font-size:1rem;font-weight:650">{html.escape(doc.get('title',''))}</div>
<div class="as-result-meta" style="margin-top:0.4rem">
<span>{html.escape(settings.topic_label(doc.get('topic','')))}</span>
<span>{doc.get('page_count',0)} pages</span>
<span>{doc.get('total_word_count',0)} words total</span>
<span>{doc.get('chunk_count',0)} chunks</span>
</div>
<div style="margin-top:0.6rem;font-size:0.8rem;color:#64748B">
Keywords: {html.escape(', '.join(doc.get('keywords', [])[:8]))}
</div></div>""",
                unsafe_allow_html=True,
            )

            if doc.get("missing_sections"):
                st.warning(
                    "Sections not recognised during extraction: "
                    + ", ".join(doc["missing_sections"])
                    + ". Chunking still succeeded, but citations for those sections "
                    "will be labelled generically.",
                    icon=":material/warning:",
                )

        with detail_right:
            source = Path(doc.get("source_path", ""))
            st.markdown(
                f"""<div style="font-size:0.78rem;line-height:1.8;color:#475569">
<strong>Document ID</strong><br>{html.escape(doc.get('doc_id',''))}<br><br>
<strong>File</strong><br>{html.escape(source.name)}<br><br>
<strong>Synthetic</strong><br>{'yes' if doc.get('is_synthetic') else 'no'}<br><br>
<strong>Content hash</strong><br>
<span style="font-family:monospace;font-size:0.68rem">
{html.escape(doc.get('file_hash','')[:16])}...</span>
</div>""",
                unsafe_allow_html=True,
            )

        with st.expander("Extracted text"):
            if source.exists():
                try:
                    extracted = extract_pdf(source)
                    for page in extracted.pages:
                        st.markdown(f"**Page {page.page_number}** — {page.word_count} words")
                        st.text_area(
                            f"page_{page.page_number}",
                            value=page.text,
                            height=180,
                            label_visibility="collapsed",
                            key=f"pt_{selected}_{page.page_number}",
                        )
                except PDFExtractionError as exc:
                    st.error(f"Extraction failed: {exc}")
            else:
                st.warning("Source file is no longer on disk.")

        with st.expander("Chunks"):
            if source.exists():
                try:
                    from src.document_chunker import chunk_document, chunk_statistics

                    extracted = extract_pdf(source)
                    chunks = chunk_document(extracted, selected)
                    stats = chunk_statistics(chunks)
                    st.caption(
                        f"{stats['n_chunks']} chunks · mean {stats['mean_words']} words "
                        f"· range {stats['min_words']}-{stats['max_words']} words"
                    )
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Chunk": c.chunk_index,
                                    "Section": c.section_label,
                                    "Page": c.page_number,
                                    "Words": c.word_count,
                                    "Preview": c.preview(110),
                                }
                                for c in chunks
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                    )
                except PDFExtractionError as exc:
                    st.error(f"Chunking failed: {exc}")
            else:
                st.warning("Source file is no longer on disk.")

        action_a, action_b, _ = st.columns([1, 1, 2], gap="medium")

        with action_a:
            if st.button("Re-index", width="stretch", icon=":material/refresh:"):
                if app_cache.ensure_model_ready() is None:
                    st.stop()
                try:
                    with st.spinner(f"Re-indexing {selected}..."):
                        pipeline.index_pdf(source, skip_if_unchanged=False)
                    app_cache.invalidate_index_caches()
                    st.success(f"{selected} re-indexed.", icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Re-indexing failed: {exc}", icon=":material/error:")

        with action_b:
            confirm_key = f"confirm_delete_{selected}"
            if st.session_state.get(confirm_key):
                if st.button("Confirm delete", type="primary", width="stretch"):
                    removed = pipeline.remove_document(selected)
                    app_cache.invalidate_index_caches()
                    st.session_state[confirm_key] = False
                    if removed:
                        st.success(f"{selected} removed from the index.")
                    else:
                        st.warning("Document was not in the registry.")
                    st.rerun()
            else:
                if st.button("Delete", width="stretch", icon=":material/delete:"):
                    st.session_state[confirm_key] = True
                    st.rerun()

        if st.session_state.get(f"confirm_delete_{selected}"):
            warning = (
                f"This removes every vector for **{selected}** from all collections "
                "and deletes its registry entry. The PDF file on disk is not deleted. "
                "Press Confirm delete to proceed."
            )
            if selected in corpus_spec.EVALUATION_CORPUS_IDS:
                warning += (
                    f"\n\n**{selected} belongs to the fixed evaluation corpus.** Its "
                    "relevance labels stay as they are — removing it from the index "
                    "makes it unretrievable rather than irrelevant, so the stored "
                    "experiment results no longer describe the corpus that produced "
                    "them. The Experiment Lab and Length Bias Analysis will report "
                    "them as stale and ask for a re-run instead of showing figures."
                )
            st.warning(warning, icon=":material/warning:")

# ==========================================================================
# TAB 2 — Upload
# ==========================================================================

with tab_upload:
    ui.section_label("Add a PDF to the knowledge base")

    st.markdown(
        """<div class="as-card as-card-tight">
<div style="font-size:0.845rem;color:#475569;line-height:1.6">
An uploaded PDF passes through the same pipeline as the demonstration corpus:
text extraction with PyMuPDF, section detection, chunking, prefix application and
embedding under each of the three document formats, then storage in ChromaDB.
Duplicate uploads are detected by content hash and skipped.
</div></div>""",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Choose PDF files", type=["pdf"], accept_multiple_files=True
    )

    topic_choice = st.selectbox(
        "Assign a topic",
        options=["Infer automatically"] + [t.key for t in settings.TOPICS],
        format_func=lambda k: "Infer automatically" if k == "Infer automatically"
        else settings.topic_label(k),
    )

    if uploaded and st.button("Index uploaded files", type="primary",
                              icon=":material/upload_file:"):
        if app_cache.ensure_model_ready() is None:
            st.stop()

        settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        progress = st.progress(0.0, text="Starting...")
        results: list[tuple[str, str]] = []

        for position, file in enumerate(uploaded, start=1):
            progress.progress(position / len(uploaded), text=f"Processing {file.name}...")
            destination = settings.UPLOAD_DIR / file.name
            try:
                destination.write_bytes(file.getbuffer())
                info, was_indexed = pipeline.index_pdf(
                    destination,
                    topic=None if topic_choice == "Infer automatically" else topic_choice,
                    is_upload=True,
                )
                results.append(
                    (
                        file.name,
                        f"indexed as {info.doc_id} ({info.chunk_count} chunks)"
                        if was_indexed
                        else f"already indexed as {info.doc_id}; skipped",
                    )
                )
            except PDFExtractionError as exc:
                results.append((file.name, f"extraction failed: {exc}"))
            except Exception as exc:  # noqa: BLE001
                results.append((file.name, f"failed: {exc}"))

        progress.empty()
        app_cache.invalidate_index_caches()

        for name, outcome in results:
            if "failed" in outcome:
                st.error(f"**{name}** — {outcome}", icon=":material/error:")
            elif "skipped" in outcome:
                st.info(f"**{name}** — {outcome}", icon=":material/info:")
            else:
                st.success(f"**{name}** — {outcome}", icon=":material/check_circle:")

        st.caption("Switch to the Indexed documents tab to inspect the result, or search for it.")

# ==========================================================================
# TAB 3 — Index health
# ==========================================================================

with tab_index:
    ui.section_label("Index health")

    health = app_cache.cached_index_health()

    h1, h2, h3, h4 = st.columns(4, gap="medium")
    with h1:
        ui.metric_card("Registered", str(health.get("registered", 0)),
                       "in the registry", accent="blue")
    with h2:
        ui.metric_card("With vectors", str(health.get("stored", 0)),
                       "in ChromaDB", accent="blue")
    with h3:
        ui.metric_card(
            "Consistent", "Yes" if health.get("healthy") else "No",
            "registry matches storage",
            accent="green" if health.get("healthy") else "amber",
        )
    with h4:
        ui.metric_card(
            "Total records",
            str(health.get("collections", {}).get("total_records", 0)),
            "across all collections", accent="violet",
        )

    if health.get("missing_vectors"):
        st.error(
            "Registered but missing vectors: " + ", ".join(health["missing_vectors"])
            + ". Re-index these documents.",
            icon=":material/error:",
        )
    if health.get("orphan_vectors"):
        st.warning(
            "Vectors present with no registry entry: " + ", ".join(health["orphan_vectors"])
            + ". A full rebuild will clear these.",
            icon=":material/warning:",
        )

    ui.section_label("Collections")

    collections = health.get("collections", {}).get("collections", [])
    if collections:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Collection": c["name"],
                        "Records": c["count"],
                        "Granularity": "abstract" if "abstracts" in c["name"] else "chunk",
                        "Document format": c["name"].split("_", 2)[-1],
                    }
                    for c in collections
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    st.markdown(
        """<div class="as-card as-card-tight">
<div style="font-size:0.845rem;color:#475569;line-height:1.6">
<strong>Why there are three document formats and not four.</strong> Document
vectors depend only on the document-side input text. Setups B and C format
documents identically — both use <code>passage: </code> with no title — and differ
only in the query prefix, so they share one stored collection. Setup A
(<code>none</code>) and Setup D (<code>passage_title</code>) each need their own.
This is the same fact that answers Task 127.2(b): changing the document format
invalidates stored vectors, changing the query prefix does not.
</div></div>""",
        unsafe_allow_html=True,
    )

    ui.section_label("Rebuild")

    rebuild_a, rebuild_b = st.columns(2, gap="medium")

    with rebuild_a:
        if st.button("Index new and changed documents", width="stretch",
                     icon=":material/sync:"):
            if app_cache.ensure_model_ready() is None:
                st.stop()
            progress = st.progress(0.0, text="Scanning...")

            def _report(name: str, fraction: float) -> None:
                progress.progress(min(fraction, 1.0), text=f"Indexing {name}...")

            result = pipeline.index_corpus(progress=_report)
            progress.empty()
            app_cache.invalidate_index_caches()
            st.success(
                f"{len(result['indexed'])} indexed, {len(result['skipped'])} already "
                f"current, {len(result['failures'])} failed.",
                icon=":material/check_circle:",
            )
            for name, error in result["failures"]:
                st.error(f"{name}: {error}")
            st.rerun()

    with rebuild_b:
        if st.session_state.get("confirm_rebuild"):
            if st.button("Confirm full rebuild", type="primary", width="stretch"):
                if app_cache.ensure_model_ready() is None:
                    st.stop()
                with st.spinner("Clearing collections and re-indexing everything..."):
                    vs.clear_all()
                    if pipeline.REGISTRY_PATH.exists():
                        pipeline.REGISTRY_PATH.unlink()
                    result = pipeline.index_corpus(force=True)
                app_cache.invalidate_index_caches()
                st.session_state["confirm_rebuild"] = False
                st.success(f"Rebuilt: {len(result['indexed'])} documents indexed.")
                st.rerun()
        else:
            if st.button("Full rebuild from scratch", width="stretch",
                         icon=":material/delete_forever:"):
                st.session_state["confirm_rebuild"] = True
                st.rerun()

    if st.session_state.get("confirm_rebuild"):
        st.warning(
            "A full rebuild deletes every collection and the registry, then re-indexes "
            "every PDF under `data/`. No PDF files are deleted. This takes around 30 "
            "seconds for the demonstration corpus.",
            icon=":material/warning:",
        )
