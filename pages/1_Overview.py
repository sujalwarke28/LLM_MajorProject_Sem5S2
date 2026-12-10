"""Overview — introduces the problem and the supplied benchmark.

Every figure on this page is either an ORIGINAL BENCHMARK value supplied by
Problem Statement 127 or a LOCAL DEMO value measured on this installation's
own corpus, and each is badged accordingly. The two are never combined into a
single chart or table.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from src import benchmark_data as bd
from src import corpus_spec, metrics, ui

ui.page_header(
    "Overview",
    "Problem Statement 127 concerns an agricultural abstracts search engine that was "
    "built with the wrong embedding input format and is additionally biased toward long "
    "abstracts. This page states the problem, the benchmark evidence supplied with it, "
    "and the scope of what this application can and cannot reproduce.",
    eyebrow="Discover",
)

# ==========================================================================
# Scope: original database vs local corpus
# ==========================================================================

ui.section_label("Scope of this application")

c1, c2 = st.columns([1, 1], gap="medium")

with c1:
    st.markdown(
        f"""<div class="as-card">
<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.6rem">
{ui.badge("benchmark")}
</div>
<div style="font-size:0.95rem;font-weight:650;margin-bottom:0.5rem">
{bd.DATABASE_NAME}</div>
<div style="font-size:0.84rem;color:#475569;line-height:1.6">
The database described by the problem statement. Its abstracts and their
vectors are <strong>not available</strong> to this application, so every
figure attributed to it is displayed exactly as supplied and is never
recomputed here.
</div>
{ui.bullet_list([
f"{bd.ORIGINAL_CORPUS_SIZE:,} research abstracts",
f"{bd.ORIGINAL_ABSTRACT_WORD_RANGE[0]}-{bd.ORIGINAL_ABSTRACT_WORD_RANGE[1]} words per abstract "
f"(average {bd.AVG_LENGTH_ALL_ABSTRACTS})",
f"{bd.ORIGINAL_BENCHMARK_QUERIES} benchmark queries with relevance judgements",
f"User queries of {bd.ORIGINAL_QUERY_WORD_RANGE[0]}-{bd.ORIGINAL_QUERY_WORD_RANGE[1]} words",
f"Industry: {bd.INDUSTRY}",
])}
</div>""",
        unsafe_allow_html=True,
    )

with c2:
    summary = corpus_spec.abstract_length_summary()
    st.markdown(
        f"""<div class="as-card">
<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.6rem">
{ui.badge("local")}
</div>
<div style="font-size:0.95rem;font-weight:650;margin-bottom:0.5rem">
Local demonstration corpus</div>
<div style="font-size:0.84rem;color:#475569;line-height:1.6">
A small synthetic corpus built so the same mechanisms can be
<strong>executed rather than described</strong>. Searches on this
installation run against these documents with real embeddings and real
vector retrieval.
</div>
{ui.bullet_list([
f"{summary['n_documents']} synthetic research documents across {len(settings.TOPICS)} topics",
f"Abstracts {summary['min_words']}-{summary['max_words']} words "
f"(average {summary['mean_words']})",
f"{summary['n_short_under_150']} short abstracts under "
f"{bd.SHORT_ABSTRACT_WORD_THRESHOLD} words",
"30 hand-authored queries with graded relevance labels",
"Additional PDFs can be uploaded and indexed",
])}
</div>""",
        unsafe_allow_html=True,
    )

st.markdown(
    f"""<div class="as-provenance-bar as-provenance-assumption" style="margin-top:0.3rem">
{ui.badge("assumption")}
<div><strong>Scale differs by four orders of magnitude.</strong>
{summary['n_documents']} documents cannot reproduce results measured on
{bd.ORIGINAL_CORPUS_SIZE:,}. Experiments run here demonstrate the
<em>mechanism</em> behind the benchmark findings; they are never presented as a
reproduction of the benchmark values, and the two are kept in separate tables
throughout this application.</div></div>""",
    unsafe_allow_html=True,
)

ui.synthetic_notice()

# ==========================================================================
# The two problems
# ==========================================================================

ui.section_label("Problem identification")

p1, p2 = st.columns(2, gap="medium")

with p1:
    st.markdown(
        f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.RED}">
<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;
text-transform:uppercase;color:{settings.Theme.RED};margin-bottom:0.35rem">
Problem 1</div>
<div style="font-size:1rem;font-weight:650;margin-bottom:0.5rem">
Missing query and passage prefixes</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
The chosen embedding model's card states that it expects
<code>query:&nbsp;</code> on questions and <code>passage:&nbsp;</code> on
documents. The engineer added neither. The model was contrastively trained
with those markers present, so inputs without them fall outside the
distribution the model learned, and the query and document vector spaces
stop being properly aligned.
</div>
<div style="margin-top:0.6rem;font-size:0.8rem;color:#64748B">
Consequence in the benchmark: Recall@10 of
<strong>{bd.setup('A').recall_at_10}</strong> against
<strong>{bd.setup('B').recall_at_10}</strong> once the prefixes are applied
as documented.
</div>
</div>""",
        unsafe_allow_html=True,
    )

with p2:
    length_gap = metrics.percent_higher(
        bd.AVG_LENGTH_ALL_ABSTRACTS, bd.AVG_LENGTH_SETUP_A_TOP10
    )
    st.markdown(
        f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.AMBER}">
<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;
text-transform:uppercase;color:{settings.Theme.AMBER};margin-bottom:0.35rem">
Problem 2</div>
<div style="font-size:1rem;font-weight:650;margin-bottom:0.5rem">
Length bias in embedding retrieval</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
Retrieval favours long abstracts. A long passage covers more subtopics, so
it has some similarity to a wider range of short queries, while a focused
short abstract that answers the query precisely can be ranked below it.
Relevance and length are being confounded.
</div>
<div style="margin-top:0.6rem;font-size:0.8rem;color:#64748B">
Consequence in the benchmark: Setup A's top 10 averages
<strong>{bd.AVG_LENGTH_SETUP_A_TOP10} words</strong> against a corpus
average of <strong>{bd.AVG_LENGTH_ALL_ABSTRACTS}</strong> —
<strong>{length_gap:.2f}% higher</strong> — even though relevant abstracts
average only {bd.AVG_LENGTH_RELEVANT_ABSTRACTS} words.
</div>
</div>""",
        unsafe_allow_html=True,
    )

# ==========================================================================
# Benchmark performance — Table 127.1
# ==========================================================================

ui.section_label("Benchmark performance (Table 127.1)")

ui.provenance_note(
    "benchmark",
    "Setup D is highlighted as the best-performing configuration in the benchmark.",
)

setups = bd.all_setups()
baseline = bd.setup(bd.BASELINE_SETUP)

chart_col, table_col = st.columns([1.32, 1], gap="medium")

with chart_col:
    fig = go.Figure()
    fig.add_bar(
        name="Recall@10",
        x=[f"Setup {s.setup}" for s in setups],
        y=[s.recall_at_10 for s in setups],
        marker_color=settings.Theme.BLUE,
        text=[f"{s.recall_at_10:.2f}" for s in setups],
        textposition="outside",
        textfont={"size": 11},
        hovertemplate="<b>%{x}</b><br>Recall@10: %{y:.2f}<extra></extra>",
    )
    fig.add_bar(
        name="nDCG@10",
        x=[f"Setup {s.setup}" for s in setups],
        y=[s.ndcg_at_10 for s in setups],
        marker_color=settings.Theme.VIOLET,
        text=[f"{s.ndcg_at_10:.2f}" for s in setups],
        textposition="outside",
        textfont={"size": 11},
        hovertemplate="<b>%{x}</b><br>nDCG@10: %{y:.2f}<extra></extra>",
    )
    fig.update_layout(
        **ui.plotly_layout(
            height=352,
            barmode="group",
            title="Retrieval quality by embedding input configuration",
            yaxis={
                "range": [0, 0.88],
                "title": {"text": "Score", "font": {"size": 11.5, "color": settings.Theme.TEXT_MUTED}},
                "gridcolor": "#EEF2F7",
                "linecolor": settings.Theme.BORDER,
                "tickfont": {"size": 11},
            },
            xaxis={
                "title": {"text": "", "font": {"size": 11.5}},
                "gridcolor": "rgba(0,0,0,0)",
                "linecolor": settings.Theme.BORDER,
                "tickfont": {"size": 11.5},
            },
        )
    )
    fig.add_annotation(
        x=f"Setup {bd.BEST_SETUP}",
        y=bd.setup(bd.BEST_SETUP).recall_at_10 + 0.095,
        text="best",
        showarrow=False,
        font={"size": 10.5, "color": settings.Theme.VIOLET},
        bgcolor="#F5F3FF",
        bordercolor="#DDD6FE",
        borderwidth=1,
        borderpad=3,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with table_col:
    rows = []
    for s in setups:
        rows.append(
            {
                "Setup": s.setup,
                "Configuration": s.description,
                "Recall@10": f"{s.recall_at_10:.2f}",
                "nDCG@10": f"{s.ndcg_at_10:.2f}",
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Setup": st.column_config.TextColumn(width="small"),
            "Configuration": st.column_config.TextColumn(width="large"),
        },
    )
    st.caption(
        "Setup A is the system as built. Setup B applies the prefixes the model card "
        "specifies. Setup C applies `passage: ` to both sides, a plausible but incorrect "
        "guess. Setup D adds the paper title to the document text on top of Setup B."
    )

# ==========================================================================
# Why Setup D performs best
# ==========================================================================

ui.section_label(f"Why Setup {bd.BEST_SETUP} performs best")

best = bd.setup(bd.BEST_SETUP)
b = bd.setup("B")
d_recall = metrics.relative_improvement(baseline.recall_at_10, best.recall_at_10)
d_ndcg = metrics.relative_improvement(baseline.ndcg_at_10, best.ndcg_at_10)

m1, m2, m3 = st.columns(3, gap="medium")
with m1:
    ui.metric_card(
        f"Setup {bd.BEST_SETUP} Recall@10",
        f"{best.recall_at_10:.2f}",
        f"{d_recall:+.2f}% against Setup A",
        accent="green",
        badge_kind="benchmark",
    )
with m2:
    ui.metric_card(
        f"Setup {bd.BEST_SETUP} nDCG@10",
        f"{best.ndcg_at_10:.2f}",
        f"{d_ndcg:+.2f}% against Setup A",
        accent="green",
        badge_kind="benchmark",
    )
with m3:
    ui.metric_card(
        "Gain from adding the title",
        f"+{best.ndcg_at_10 - b.ndcg_at_10:.2f} nDCG",
        f"Setup D against Setup B ({b.ndcg_at_10:.2f} to {best.ndcg_at_10:.2f})",
        accent="violet",
        badge_kind="benchmark",
    )

st.markdown(
    f"""<div class="as-card" style="margin-top:0.55rem">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
Setup D combines the two independent corrections, which address different faults:
<br><br>
<strong>1. It restores the input format the model was trained on.</strong>
Like Setup B, it applies <code>query:&nbsp;</code> to questions and
<code>passage:&nbsp;</code> to documents. During training the model learned to map a
prefixed short query near the prefixed long passage that answers it; the prefixes are
part of how it distinguishes the two roles. Supplying them puts both sides back in the
space where that alignment holds.
<br><br>
<strong>2. It raises the signal density of the document text.</strong>
A paper title is an unusually concentrated statement of what a document is about, and
it is written in roughly the same register as a short query. Prepending it adds a
high-value, low-noise sentence to every passage. This also works against length bias,
because it improves a document's representation without lengthening it appreciably —
a short abstract gains proportionally more than a long one.
<br><br>
The two corrections are additive rather than overlapping, which is why Setup D exceeds
Setup B on both metrics rather than matching it.
</div></div>""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""<div class="as-provenance-bar as-provenance-benchmark">
{ui.badge("benchmark")}
<div>Setup C is worth noting as the instructive failure. Applying
<code>passage:&nbsp;</code> to the query too is a reasonable-looking guess, and it
does beat doing nothing ({bd.setup('C').recall_at_10:.2f} against
{baseline.recall_at_10:.2f}). But it recovers only a small part of the available
gain, because it tells the model that a three-word question is a document. The
prefix is not a magic token — it carries a specific meaning the model was trained
to act on.</div></div>""",
    unsafe_allow_html=True,
)

# ==========================================================================
# Where to go next
# ==========================================================================

ui.section_label("Where the tasks are addressed")

nav = [
    ("Task 127.1", "Symmetric vs asymmetric search, and the role of prefixes", "Model Configuration"),
    ("Task 127.2", "Relative improvement of B, C, D; re-embedding cost; why nDCG gains more", "Experiment Lab, Cost Calculator"),
    ("Task 127.3", "Evidence of length bias, why it happens, and two ways to reduce it", "Length Bias Analysis"),
    ("Task 127.4", "Checklist for adopting any embedding model", "Adoption Checklist"),
]

st.dataframe(
    pd.DataFrame(
        [{"Task": t, "What it asks": w, "Where in this application": p} for t, w, p in nav]
    ),
    hide_index=True,
    width="stretch",
    column_config={
        "Task": st.column_config.TextColumn(width="small"),
        "What it asks": st.column_config.TextColumn(width="large"),
    },
)

st.caption(
    "Research Search and Research Copilot run live retrieval against the local corpus. "
    "Knowledge Base manages indexing and lets additional PDFs be added."
)
