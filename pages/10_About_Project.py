"""About Project — scope, architecture, and the academic honesty statement."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import settings
from src import benchmark_data as bd, corpus_spec, ui

ui.page_header(
    "About This Project",
    "What this application is, what it demonstrates, and — importantly — what it does "
    "not claim.",
    eyebrow="Information",
)

# ==========================================================================
# Honesty statement
# ==========================================================================

ui.section_label("Academic honesty statement")

st.markdown(
    f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.AMBER}">
<div style="font-size:0.875rem;color:#334155;line-height:1.7">
<strong>1. The research documents are synthetic.</strong> All
{len(corpus_spec.DOCUMENTS)} documents in the demonstration corpus were generated
programmatically for this project. Every page of every PDF carries the banner
<em>"{corpus_spec.SYNTHETIC_BANNER}"</em>. No real author, institution, journal, DOI or
citation is invented anywhere, and the quantitative values inside them are illustrative
rather than measured. They exist to exercise a retrieval pipeline and must not be cited
as scientific evidence.
<br><br>
<strong>2. The original benchmark is reported, never reproduced.</strong> Problem
Statement 127 describes experiments on {bd.ORIGINAL_CORPUS_SIZE:,} abstracts with
{bd.ORIGINAL_BENCHMARK_QUERIES} benchmark queries. That corpus and its vectors are not
available to this application. Every figure attributed to it — Tables 127.1 and 127.2 —
is displayed exactly as supplied and is never recomputed, adjusted or relabelled. The
only values this application derives from them are relative improvements, computed
live with the formula the task specifies.
<br><br>
<strong>3. Local results are measured, labelled, and kept separate.</strong> Experiments
on the local corpus use real embeddings, real vector search and hand-authored relevance
labels. They carry a <em>LOCAL DEMO CORPUS</em> badge and never share a table or chart
with benchmark figures.
<br><br>
<strong>4. Where the local corpus fails to reproduce the benchmark, this is stated.</strong>
Fifteen documents across five clearly separated topics is an easy retrieval task.
Ranking metrics are saturated for all four configurations, and the local corpus shows
no length bias at all — the opposite of the benchmark. The application reports these
results as measured and explains why they differ, rather than tuning the corpus until
it agrees with the expected answer.
<br><br>
<strong>5. No answer is ever fabricated.</strong> With no language model configured, the
Research Copilot performs retrieval and shows the evidence, stating plainly that no
model generated an answer. It never composes one itself and presents it as a model
response. When a model does answer, citation numbers are validated against the retrieved
sources and any fabricated citation is flagged on screen.
</div></div>""",
    unsafe_allow_html=True,
)

# ==========================================================================
# Task coverage
# ==========================================================================

ui.section_label("Task coverage")

coverage = [
    ("127.1(a)", "Explain symmetric and asymmetric search",
     "Model Configuration — Symmetric vs asymmetric"),
    ("127.1(b)", "Why models are trained with prefixes; what happens when they are missing or wrong",
     "Model Configuration — Prefixes"),
    ("127.2(a)", "Compute the relative improvement of B, C and D over A on both metrics",
     "Experiment Lab — Relative improvement"),
    ("127.2(b)", "Does Setup B require re-embedding the corpus? Compute the cost",
     "Cost Calculator"),
    ("127.2(c)", "Why does nDCG improve relatively more than recall?",
     "Experiment Lab — Relative improvement"),
    ("127.3(a)", "Using Table 127.2, show that Setup A favours long abstracts",
     "Length Bias Analysis — Benchmark evidence"),
    ("127.3(b)", "Why a long passage can score higher than a more relevant short one",
     "Length Bias Analysis — Why it happens"),
    ("127.3(c)", "Propose two ways to reduce length bias",
     "Length Bias Analysis — Two remedies"),
    ("127.4", "Checklist for adopting any embedding model",
     "Adoption Checklist"),
]

st.dataframe(
    pd.DataFrame(
        [{"Task": t, "Requirement": r, "Where it is addressed": w} for t, r, w in coverage]
    ),
    hide_index=True,
    width="stretch",
    column_config={
        "Task": st.column_config.TextColumn(width="small"),
        "Requirement": st.column_config.TextColumn(width="large"),
    },
)

# ==========================================================================
# Architecture
# ==========================================================================

ui.section_label("Architecture")

arch_left, arch_right = st.columns(2, gap="medium")

with arch_left:
    st.markdown(
        """<div class="as-card" style="height:100%">
<div style="font-size:0.95rem;font-weight:650;margin-bottom:0.5rem">
Retrieval pipeline</div>
<div style="font-size:0.83rem;color:#475569;line-height:1.75;
font-family:'JetBrains Mono',monospace">
PDF<br>
&nbsp;&nbsp;↓ pdf_processor.py &nbsp;<span style="color:#94A3B8">PyMuPDF, sections, pages</span><br>
&nbsp;&nbsp;↓ document_chunker.py &nbsp;<span style="color:#94A3B8">section-aware chunks</span><br>
&nbsp;&nbsp;↓ retrieval_config.py &nbsp;<span style="color:#94A3B8">A/B/C/D prefixes</span><br>
&nbsp;&nbsp;↓ embedding_engine.py &nbsp;<span style="color:#94A3B8">E5, normalised</span><br>
&nbsp;&nbsp;↓ vector_store.py &nbsp;<span style="color:#94A3B8">ChromaDB, cosine</span><br>
&nbsp;&nbsp;↓ retrieval_engine.py &nbsp;<span style="color:#94A3B8">search, scores</span><br>
&nbsp;&nbsp;↓ reranking_engine.py &nbsp;<span style="color:#94A3B8">cross-encoder</span><br>
&nbsp;&nbsp;↓ rag_pipeline.py &nbsp;<span style="color:#94A3B8">context, citations</span><br>
&nbsp;&nbsp;↓ llm_provider.py &nbsp;<span style="color:#94A3B8">provider-independent</span>
</div></div>""",
        unsafe_allow_html=True,
    )

with arch_right:
    st.markdown(
        f"""<div class="as-card" style="height:100%">
<div style="font-size:0.95rem;font-weight:650;margin-bottom:0.5rem">
Key design decisions</div>
<div style="font-size:0.84rem;color:#475569;line-height:1.65">
<strong>E5 was chosen deliberately.</strong> The problem statement describes a
model whose card mandates <code>"query: "</code> and <code>"passage: "</code>.
That is the E5 family. Using it makes the A/B/C/D experiment a real test of a
documented input format rather than an invented convention.
<br><br>
<strong>Two retrieval granularities.</strong> Abstract level mirrors the problem
statement's retrieval unit and drives the experiments; chunk level drives the
Copilot's citations.
<br><br>
<strong>Three document formats, not four.</strong> Setups B and C format
documents identically, so they share stored vectors — which is the same fact
that answers Task 127.2(b).
<br><br>
<strong>Benchmark data is immutable.</strong> src/benchmark_data.py exposes the
supplied figures through a read-only mapping and frozen dataclasses, so local
results cannot overwrite them even by mistake.
</div></div>""",
        unsafe_allow_html=True,
    )

# ==========================================================================
# Stack and corpus
# ==========================================================================

ui.section_label("Technology and corpus")

summary = corpus_spec.abstract_length_summary()

stack_left, stack_right = st.columns(2, gap="medium")

with stack_left:
    st.dataframe(
        pd.DataFrame(
            [
                {"Component": "Interface", "Technology": "Streamlit with custom CSS"},
                {"Component": "PDF processing", "Technology": "PyMuPDF"},
                {"Component": "PDF generation", "Technology": "ReportLab"},
                {"Component": "Embeddings", "Technology": settings.EMBEDDING_MODEL},
                {"Component": "Reranking", "Technology": settings.RERANKER_MODEL},
                {"Component": "Vector store", "Technology": "ChromaDB (persistent, cosine)"},
                {"Component": "Data", "Technology": "pandas, NumPy"},
                {"Component": "Charts", "Technology": "Plotly"},
                {"Component": "LLM", "Technology": "provider-independent HTTP client"},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

with stack_right:
    st.dataframe(
        pd.DataFrame(
            [
                {"Property": "Documents", "Value": str(summary["n_documents"])},
                {"Property": "Topics", "Value": str(len(settings.TOPICS))},
                {"Property": "Abstract length range",
                 "Value": f"{summary['min_words']}-{summary['max_words']} words"},
                {"Property": "Mean abstract length", "Value": f"{summary['mean_words']} words"},
                {"Property": "Short abstracts (<150 w)", "Value": str(summary["n_short_under_150"])},
                {"Property": "Labelled queries", "Value": "46"},
                {"Property": "Query length", "Value": "3-6 words"},
                {"Property": "Relevance scale", "Value": "graded: 2 primary, 1 partial"},
                {"Property": "Authenticity", "Value": "synthetic, banner on every page"},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

st.caption(
    "Problem Statement 127 — Asymmetric Search: Query and Passage Prefixes, Short "
    "Queries and Length Bias in Embedding Retrieval. Industry: "
    f"{bd.INDUSTRY}. Built with Python throughout; no JavaScript framework is used."
)
