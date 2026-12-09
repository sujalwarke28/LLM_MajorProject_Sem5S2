"""Length Bias Analysis — Task 127.3.

Covers all three parts:
  (a) evidence that Setup A favours long abstracts, from Table 127.2
  (b) why a long passage can outscore a short one for a short query
  (c) two remedies — chunking and reranking — demonstrated, not just described
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from src import app_cache, benchmark_data as bd, metrics, ui
from src import vector_store as vs

ui.page_header(
    "Length Bias Analysis",
    "Retrieval that favours long documents confounds length with relevance. This page "
    "shows the evidence from the benchmark, explains the mechanism, and demonstrates "
    "the two remedies.",
    eyebrow="Analytics",
)

tab_evidence, tab_why, tab_local, tab_fixes = st.tabs(
    ["Benchmark evidence", "Why it happens", "Local corpus", "Two remedies"]
)

# ==========================================================================
# TAB 1 — Benchmark evidence (Task 127.3a)
# ==========================================================================

with tab_evidence:
    ui.section_label("Table 127.2 — length analysis")
    ui.provenance_note("benchmark")

    st.dataframe(
        pd.DataFrame(
            [{"Metric": label, "Value": value} for label, value in bd.LENGTH_ANALYSIS_ROWS]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "Metric": st.column_config.TextColumn(width="large"),
            "Value": st.column_config.TextColumn(width="small"),
        },
    )

    ui.section_label("Task 127.3(a) — showing that Setup A favours long abstracts")

    inflation = metrics.percent_higher(
        bd.AVG_LENGTH_ALL_ABSTRACTS, bd.AVG_LENGTH_SETUP_A_TOP10
    )
    relevant_gap = metrics.percent_higher(
        bd.AVG_LENGTH_ALL_ABSTRACTS, bd.AVG_LENGTH_RELEVANT_ABSTRACTS
    )

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        ui.metric_card(
            "Corpus average", f"{bd.AVG_LENGTH_ALL_ABSTRACTS} words",
            "All abstracts in the database", accent="blue", badge_kind="benchmark",
        )
    with m2:
        ui.metric_card(
            "Relevant abstracts", f"{bd.AVG_LENGTH_RELEVANT_ABSTRACTS} words",
            f"{relevant_gap:.2f}% against the corpus average — slightly SHORTER",
            accent="green", badge_kind="benchmark",
        )
    with m3:
        ui.metric_card(
            "Setup A's top 10", f"{bd.AVG_LENGTH_SETUP_A_TOP10} words",
            f"{inflation:.2f}% HIGHER than the corpus average",
            accent="amber", badge_kind="benchmark",
        )

    st.markdown(
        f"""<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
<strong>The argument in three steps.</strong>
<br><br>
<strong>1.</strong> If retrieval were neutral with respect to length, the abstracts it
returns would average about the same length as the abstracts that are actually relevant.
<br><br>
<strong>2.</strong> Relevant abstracts average <strong>{bd.AVG_LENGTH_RELEVANT_ABSTRACTS}
words</strong> — very slightly <em>shorter</em> than the corpus as a whole
({bd.AVG_LENGTH_ALL_ABSTRACTS} words). So a neutral system should return results
averaging roughly {bd.AVG_LENGTH_RELEVANT_ABSTRACTS} words.
<br><br>
<strong>3.</strong> Setup A's top ten averages <strong>{bd.AVG_LENGTH_SETUP_A_TOP10}
words</strong> instead — <strong>{inflation:.2f}% above the corpus average</strong> and
{metrics.percent_higher(bd.AVG_LENGTH_RELEVANT_ABSTRACTS, bd.AVG_LENGTH_SETUP_A_TOP10):.2f}%
above the relevant average. The retrieved set is systematically longer than the set it
should be approximating. Length is influencing rank independently of relevance.
</div></div>""",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
<strong>The corroborating evidence.</strong> If long documents crowd the top ten, the
documents squeezed out should disproportionately be the short ones. That is exactly what
the short-abstract recovery rate shows: Setup A finds only
<strong>{bd.SHORT_RELEVANT_FOUND_SETUP_A:.0%}</strong> of relevant abstracts under
{bd.SHORT_ABSTRACT_WORD_THRESHOLD} words, while Setup B finds
<strong>{bd.SHORT_RELEVANT_FOUND_SETUP_B:.0%}</strong> — a
{metrics.relative_improvement(bd.SHORT_RELEVANT_FOUND_SETUP_A, bd.SHORT_RELEVANT_FOUND_SETUP_B):.2f}%
relative improvement. These are relevant documents that Setup A was failing to surface,
and their defining characteristic is that they are short.
</div></div>""",
        unsafe_allow_html=True,
    )

    chart_a, chart_b = st.columns(2, gap="medium")

    with chart_a:
        fig = go.Figure()
        labels = ["All abstracts", "Relevant abstracts", "Setup A top 10"]
        values = [
            bd.AVG_LENGTH_ALL_ABSTRACTS,
            bd.AVG_LENGTH_RELEVANT_ABSTRACTS,
            bd.AVG_LENGTH_SETUP_A_TOP10,
        ]
        fig.add_bar(
            x=labels,
            y=values,
            marker_color=[settings.Theme.BLUE, settings.Theme.GREEN, settings.Theme.AMBER],
            text=[f"{v} w" for v in values],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>%{y} words<extra></extra>",
        )
        fig.add_hline(
            y=bd.AVG_LENGTH_ALL_ABSTRACTS,
            line_dash="dot",
            line_color=settings.Theme.TEXT_MUTED,
            annotation_text="corpus average",
            annotation_position="top left",
            annotation_font_size=10,
        )
        fig.update_layout(
            **ui.plotly_layout(
                height=320,
                title="Average abstract length (words)",
                yaxis={"range": [0, 310], "gridcolor": "#EEF2F7",
                       "linecolor": settings.Theme.BORDER},
                showlegend=False,
            )
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with chart_b:
        fig2 = go.Figure()
        fig2.add_bar(
            x=["Setup A", "Setup B"],
            y=[bd.SHORT_RELEVANT_FOUND_SETUP_A, bd.SHORT_RELEVANT_FOUND_SETUP_B],
            marker_color=[settings.Theme.RED, settings.Theme.GREEN],
            text=[
                f"{bd.SHORT_RELEVANT_FOUND_SETUP_A:.0%}",
                f"{bd.SHORT_RELEVANT_FOUND_SETUP_B:.0%}",
            ],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>%{y:.0%} recovered<extra></extra>",
        )
        fig2.update_layout(
            **ui.plotly_layout(
                height=320,
                title=f"Relevant short abstracts (under {bd.SHORT_ABSTRACT_WORD_THRESHOLD} words) found in the top 10",
                yaxis={"range": [0, 0.78], "tickformat": ".0%",
                       "gridcolor": "#EEF2F7", "linecolor": settings.Theme.BORDER},
                showlegend=False,
            )
        )
        st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

# ==========================================================================
# TAB 2 — Why it happens (Task 127.3b)
# ==========================================================================

with tab_why:
    ui.section_label("Task 127.3(b) — why a long passage can outscore a better short one")

    st.markdown(
        """<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
A bi-encoder compresses an entire passage into a single fixed-size vector <em>before it
ever sees the query</em>. Everything that happens afterwards is a comparison between two
points in that space. So the question becomes: what does a long document's point look
like?
</div></div>""",
        unsafe_allow_html=True,
    )

    reasons = [
        (
            "A long passage covers more subtopics, so it is near more queries",
            "A 300-word abstract on salinity may also touch irrigation, yield, soil "
            "chemistry and breeding. Its single vector is pulled toward all of those "
            "regions at once. It therefore sits a moderate distance from a wide range of "
            "short queries — not close to any of them, but closer than most documents. "
            "Across many queries, that breadth accumulates into a systematic advantage.",
            settings.Theme.AMBER,
        ),
        (
            "Pooling dilutes the signal, but dilution is not the same as distance",
            "Most sentence embeddings mean-pool over tokens. Adding sentences that are "
            "irrelevant to the query pulls the average away from the part that does "
            "answer it. A short, focused abstract has nothing to dilute it, so its "
            "vector is a purer statement of one topic — which should be an advantage, "
            "and is exactly why the bias is a defect rather than a reasonable heuristic.",
            settings.Theme.VIOLET,
        ),
        (
            "A short query has little signal of its own to anchor the match",
            "Three to six words produce a sparse, slightly ambiguous query vector. There "
            "is not enough information to sharply discriminate between candidates, so "
            "small systematic effects — including length — decide the ordering. This is "
            "why the problem is specifically about short queries.",
            settings.Theme.BLUE,
        ),
        (
            "Missing prefixes make all of this worse",
            "With the correct prefixes, the model knows one side is a question and the "
            "other is a passage, and it was trained to bridge that asymmetry. Without "
            "them, both sides are embedded as unlabelled text and the comparison drifts "
            "toward generic textual similarity — where sheer topical breadth helps.",
            settings.Theme.RED,
        ),
    ]

    for title, body, colour in reasons:
        st.markdown(
            f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {colour}">
<div style="font-size:0.95rem;font-weight:620;margin-bottom:0.4rem">
{html.escape(title)}</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
{html.escape(body)}</div></div>""",
            unsafe_allow_html=True,
        )

    ui.section_label("The important qualification")

    st.markdown(
        """<div class="as-card" style="box-shadow:inset 3px 0 0 0 #059669">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
<strong>Embedding models do not universally favour longer documents.</strong> It is
tempting to conclude from Table 127.2 that longer always scores higher. That is not what
is happening, and believing it leads to the wrong fix.
<br><br>
Vectors here are L2 normalised, so every document sits on the unit sphere regardless of
length. Length cannot inflate a score directly — there is no magnitude term left to
inflate. What length actually changes is <em>where on the sphere</em> a document lands:
broader content moves it toward a region that is moderately near many queries.
<br><br>
Whether that helps or hurts depends on the corpus, the model and the pooling strategy.
Some models truncate long inputs and lose the end of a document entirely. Some
corpora pair length with quality, so the bias is partly justified. Others, like this
problem's, have relevant documents that are slightly <em>shorter</em> than average, where
the bias is pure error.
<br><br>
The practical consequence: length bias is something you <strong>measure on your own
corpus</strong>, not something you assume. The Local corpus tab does exactly that, and
finds a different answer from the benchmark.
</div></div>""",
        unsafe_allow_html=True,
    )

# ==========================================================================
# TAB 3 — Local corpus
# ==========================================================================

# ==========================================================================
# TAB 3 — Local corpus (measured, kept apart from Table 127.2)
# ==========================================================================
from src import corpus_spec, experiment_store


def _render_measured_lengths(stored: experiment_store.StoredExperiment) -> None:
    """Per-configuration length statistics, every figure read from the run.

    Guarded by a function rather than ``st.stop()`` so that a missing index or
    stale results hide this section alone and leave the other tabs intact.
    """
    setups = stored.setups()
    corpus_mean = float(stored.payload["corpus_mean_length"])

    ui.provenance_note(
        "local",
        f"Measured {stored.computed_at} over {stored.payload['n_queries']} queries "
        f"and {stored.payload['n_documents']} documents with "
        f"{stored.payload['embedding_model']}. Separate from Table 127.2, which is "
        "reported on the first tab and never recomputed.",
    )

    k_values = stored.k_values()
    k_for_length = st.radio(
        "Depth of the result list these statistics describe",
        k_values,
        index=len(k_values) - 1,
        horizontal=True,
        format_func=lambda k: f"Top {k}",
        key="lb_k",
    )

    length_rows = []
    for name in setups:
        retrieved = stored.length_value(name, "retrieved_mean", k_for_length)
        relevant = stored.length_value(name, "relevant_retrieved_mean", k_for_length)
        found, total = stored.short_relevant_counts(name, k_for_length)
        length_rows.append(
            {
                "Setup": name,
                "Corpus mean": f"{corpus_mean:.1f} w",
                "Retrieved mean": f"{retrieved:.1f} w",
                "vs corpus": f"{((retrieved - corpus_mean) / corpus_mean) * 100:+.2f}%",
                "Relevant retrieved mean": f"{relevant:.1f} w" if relevant else "—",
                "Short relevant found": (
                    f"{found}/{total} ({found / total * 100:.1f}%)" if total else "—"
                ),
                "Length rho": f"{stored.rho(name):+.4f}",
            }
        )
    st.dataframe(pd.DataFrame(length_rows), hide_index=True, width="stretch")
    st.caption(
        "The six statistics Task 127.3 asks for, at the chosen depth: corpus mean, "
        "retrieved mean, relevant-retrieved mean, band composition (charted below), "
        "the length–similarity relationship (rho, documented below) and the "
        "short-relevant retrieval rate. \"Short\" here means at most "
        f"{corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS} words — the local definition. "
        "The rate pools found and findable counts across queries instead of averaging "
        "per-query ratios, because the denominators differ from query to query."
    )

    # ---------------------------------------------------- retrieved vs corpus
    deltas = [
        ((stored.length_value(name, "retrieved_mean", k_for_length) - corpus_mean)
         / corpus_mean) * 100
        for name in setups
    ]
    bias_fig = go.Figure()
    bias_fig.add_bar(
        x=[f"Setup {name}" for name in setups],
        y=deltas,
        marker_color=[
            settings.Theme.RED if d > 5
            else settings.Theme.AMBER if d > 1
            else settings.Theme.GREEN
            for d in deltas
        ],
        text=[f"{d:+.2f}%" for d in deltas],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>%{y:+.2f}% vs corpus mean<extra></extra>",
    )
    bias_fig.add_hline(y=0, line_color=settings.Theme.BORDER, line_width=1)
    bias_fig.update_layout(
        **ui.plotly_layout(
            height=320,
            title=f"Mean length of the top {k_for_length}, relative to the corpus mean",
            xaxis={"linecolor": settings.Theme.BORDER},
            yaxis={
                "title": {"text": "% difference from corpus mean"},
                "gridcolor": "#EEF2F7",
                "linecolor": settings.Theme.BORDER,
            },
            showlegend=False,
        )
    )
    st.plotly_chart(bias_fig, width="stretch", config={"displayModeBar": False})

    benchmark_inflation = ((268 - 205) / 205) * 100
    st.markdown(
        f"""<div class="as-provenance-bar as-provenance-local">
{ui.badge("local")}
<div><strong>The benchmark's length inflation is not reproduced here.</strong>
Table 127.2 reports Setup A's top 10 averaging 268 words against a corpus mean
of 205 — an inflation of {benchmark_inflation:.1f}%. On this corpus the
equivalent differences are an order of magnitude smaller and not consistently
positive. This is reported as measured; the corpus and the relevance labels
were not adjusted to produce the benchmark's pattern. The limitations section
of the project report explains why a 100-document corpus with a 150-word floor
is a weak setting in which to observe the effect.</div></div>""",
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------- band composition
    ui.section_label(f"Length-band composition of the top {k_for_length}")

    comp_fig = go.Figure()
    for band in corpus_spec.BAND_ORDER:
        comp_fig.add_bar(
            name=corpus_spec.BAND_LABELS[band],
            x=[f"Setup {name}" for name in setups],
            y=[stored.band_share(name, k_for_length)[band] for name in setups],
            hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.1f}%<extra></extra>",
        )
    comp_fig.update_layout(
        **ui.plotly_layout(
            height=360,
            barmode="stack",
            title=f"Share of each length band among the top {k_for_length} results",
            xaxis={"linecolor": settings.Theme.BORDER},
            yaxis={
                "title": {"text": "% of retrieved results"},
                "gridcolor": "#EEF2F7",
                "linecolor": settings.Theme.BORDER,
            },
        )
    )
    st.plotly_chart(comp_fig, width="stretch", config={"displayModeBar": False})

    bands = corpus_spec.band_distribution()
    n_docs = sum(bands.values())
    st.caption(
        "The corpus itself is "
        + ", ".join(
            f"{corpus_spec.BAND_LABELS[b]} {(bands[b] / n_docs) * 100:.0f}%"
            for b in corpus_spec.BAND_ORDER
        )
        + ". A configuration that favoured length would over-represent the long and "
        "very long bands against those shares. Reading the chart against them is the "
        "point; the absolute shares on their own say little."
    )

    # ---------------------------------------------------- correlation method
    ui.section_label("Length–similarity correlation: variables, method, sample size")

    detail = stored.payload["length_bias_detail"]
    st.dataframe(
        pd.DataFrame(
            [
                {"Property": "Method", "Value": str(detail["method"])},
                {"Property": "Variable X", "Value": str(detail["variable_x"])},
                {"Property": "Variable Y", "Value": str(detail["variable_y"])},
                {"Property": "Population", "Value": str(detail["population"])},
                {"Property": "Aggregation", "Value": str(detail["aggregation"])},
                {"Property": "Queries", "Value": f"{detail['n_queries']}"},
                {"Property": "Sample size", "Value": f"{detail['n_pairs']:,} pairs"},
                {
                    "Property": "Smallest per-query sample",
                    "Value": f"{detail['min_pairs_per_query']} pairs",
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    relevant_mean = float(stored.payload["corpus_mean_relevant_length"])
    st.markdown(
        f"""<div class="as-card as-card-tight"
style="box-shadow:inset 3px 0 0 0 {settings.Theme.AMBER}">
<div style="font-size:0.845rem;color:#475569;line-height:1.65">
<strong>Correlation does not establish causation.</strong>
{html.escape(str(detail["causation_note"]))}
<br><br>
<strong>Why the population is restricted.</strong> The coefficient is computed
only over documents labelled <em>not relevant</em> to the query in question.
Computed over all documents it would largely measure whether relevant
documents happen to be longer than average, which is a property of the
labels rather than of the retriever.
<br><br>
<strong>One caveat specific to this corpus.</strong> Relevant abstracts here
average {relevant_mean:.1f} words against a corpus mean of {corpus_mean:.1f},
so relevant documents are marginally <em>longer</em> than average. In Table
127.2 they are slightly shorter (201 against 205). The local setting is
therefore, if anything, less favourable for detecting length bias than the
benchmark's was.
</div></div>""",
        unsafe_allow_html=True,
    )

    rhos = [stored.rho(name) for name in setups]
    rho_fig = go.Figure()
    rho_fig.add_bar(
        x=[f"Setup {name}" for name in setups],
        y=rhos,
        marker_color=[
            settings.Theme.RED if v > 0.04
            else settings.Theme.AMBER if v > 0.02
            else settings.Theme.GREEN
            for v in rhos
        ],
        text=[f"{v:+.4f}" for v in rhos],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>rho = %{y:.4f}<extra></extra>",
    )
    rho_fig.add_hline(y=0, line_color=settings.Theme.BORDER, line_width=1)
    rho_fig.update_layout(
        **ui.plotly_layout(
            height=320,
            title="Spearman rho between abstract length and similarity, irrelevant documents only",
            xaxis={"linecolor": settings.Theme.BORDER},
            yaxis={
                "title": {"text": "Spearman rho"},
                "gridcolor": "#EEF2F7",
                "linecolor": settings.Theme.BORDER,
            },
            showlegend=False,
        )
    )
    st.plotly_chart(rho_fig, width="stretch", config={"displayModeBar": False})

    ordering = sorted(setups, key=lambda name: stored.rho(name))
    direction = (
        "All four coefficients are negative here, meaning longer irrelevant abstracts "
        "score slightly <em>lower</em>, not higher — the opposite of the benchmark's "
        "finding."
        if all(v < 0 for v in rhos)
        else "The coefficients differ in sign across configurations, so no single "
        "statement covers all four."
    )
    st.markdown(
        f"""<div class="as-provenance-bar as-provenance-local">
{ui.badge("local")}
<div>Ordered from least to most length-coupled on this corpus:
{", ".join(f"<strong>Setup {s}</strong> ({stored.rho(s):+.4f})" for s in ordering)}.
{direction} Setup {ordering[0]} is the least length-coupled of the four. These
are measured associations over {detail['n_pairs']:,} query–document pairs on
{stored.payload['n_documents']} documents and they do not reproduce Table
127.2.</div></div>""",
        unsafe_allow_html=True,
    )


def _render_truncation() -> None:
    """Controlled experiment: content held fixed, length varied."""
    very_long = [
        d.doc_id
        for d in corpus_spec.DOCUMENTS
        if d.intended_length_band == corpus_spec.LENGTH_BAND_VERY_LONG
    ]
    trunc_doc_id = st.selectbox(
        "Document to lengthen",
        very_long,
        format_func=lambda i: f"{i} — {corpus_spec.DOCUMENTS_BY_ID[i].title[:64]}",
        key="trunc_doc",
    )
    trunc_query = st.text_input(
        "Query to score it against", value="soil salinity rice yield", key="trunc_query"
    )

    if st.button("Run truncation experiment", icon=":material/play_arrow:"):
        if app_cache.ensure_model_ready() is not None:
            from src import experiment_engine

            target = corpus_spec.DOCUMENTS_BY_ID[trunc_doc_id]
            with st.spinner("Embedding the same abstract at four lengths..."):
                points = experiment_engine.truncation_experiment(
                    target.abstract, trunc_query, title=target.title
                )
            st.session_state["trunc_points"] = [
                (p.word_count, p.similarity) for p in points
            ]

    points = st.session_state.get("trunc_points")
    if not points:
        return

    tfig = go.Figure()
    tfig.add_scatter(
        x=[p[0] for p in points],
        y=[p[1] for p in points],
        mode="lines+markers",
        line={"color": settings.Theme.BLUE, "width": 2.5},
        marker={"size": 9},
        hovertemplate="%{x} words<br>similarity %{y:.4f}<extra></extra>",
    )
    tfig.update_layout(
        **ui.plotly_layout(
            height=320,
            title="Similarity as the same abstract is progressively lengthened (Setup B)",
            xaxis={"title": {"text": "Words embedded"},
                   "linecolor": settings.Theme.BORDER},
            yaxis={"title": {"text": "Cosine similarity"}, "gridcolor": "#EEF2F7",
                   "linecolor": settings.Theme.BORDER},
            showlegend=False,
        )
    )
    st.plotly_chart(tfig, width="stretch", config={"displayModeBar": False})

    first, last = points[0][1], points[-1][1]
    verb = "declines" if last < first else "rises" if last > first else "is flat"
    st.markdown(
        f"""<div class="as-provenance-bar as-provenance-local">
{ui.badge("local")}
<div>Similarity {verb} from {first:.4f} at {points[0][0]} words to {last:.4f}
at {points[-1][0]} words. Cosine similarity on an L2-normalised model compares
direction and carries no length term, so there is no mechanism by which length
alone raises a score. What the benchmark records is therefore not an inherent
preference of the model for long text; it is what happens when the asymmetry
between query and passage is left unmarked and a long passage covers enough
topical ground to intersect a short query.</div></div>""",
        unsafe_allow_html=True,
    )


with tab_local:
    ui.section_label("Length distribution of the local demonstration corpus")

    summary = corpus_spec.abstract_length_summary()
    band_counts = corpus_spec.band_distribution()

    dist = st.columns(4, gap="medium")
    with dist[0]:
        ui.metric_card(
            "Documents", str(summary["n_documents"]),
            "20 per subtopic", accent="green",
        )
    with dist[1]:
        ui.metric_card(
            "Mean abstract", f"{summary['mean_words']:.1f} w",
            f"range {summary['min_words']}–{summary['max_words']}", accent="green",
        )
    with dist[2]:
        ui.metric_card(
            "Short, local definition", str(summary["n_local_short"]),
            f"≤ {corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS} words", accent="green",
        )
    with dist[3]:
        ui.metric_card(
            "Short, benchmark definition", str(summary["n_short_under_150"]),
            "< 150 words", accent="amber",
        )

    st.markdown(
        f"""<div class="as-card as-card-tight"
style="box-shadow:inset 3px 0 0 0 {settings.Theme.AMBER}">
<div style="font-size:0.845rem;color:#475569;line-height:1.65">
<strong>Two definitions of "short", deliberately kept apart.</strong>
Table 127.2 reports the share of relevant abstracts <em>under 150 words</em>
recovered in the top 10 — 38% for Setup A against 61% for Setup B. Problem
Statement 127 also specifies that abstracts run 150–300 words, and that range
governs the corpus, so <strong>no abstract here is under 150 words</strong> and
the benchmark's definition selects an empty set locally. The local statistic
therefore uses the top of the short band,
<strong>{corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS} words</strong>, and is
labelled with that definition everywhere it appears. The benchmark's 38% and
61% keep their own definition on the first tab and are never recomputed.
<br><br>
<strong>A consequence worth stating plainly.</strong> Narrowing the length
range from the benchmark's 113–293 words to
{summary['min_words']}–{summary['max_words']} reduces the spread of the
independent variable, which mechanically shrinks any length–similarity
association that could be detected. Complying with the problem statement's
range makes length bias <em>harder</em> to observe locally, not easier.
</div></div>""",
        unsafe_allow_html=True,
    )

    by_topic = corpus_spec.band_distribution_by_topic()
    band_fig = go.Figure()
    for band in corpus_spec.BAND_ORDER:
        band_fig.add_bar(
            name=corpus_spec.BAND_LABELS[band],
            x=[settings.topic_label(t) for t in by_topic],
            y=[by_topic[t][band] for t in by_topic],
            hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y}<extra></extra>",
        )
    band_fig.update_layout(
        **ui.plotly_layout(
            height=330,
            barmode="stack",
            title="Length bands spread evenly across every subtopic (5 / 7 / 5 / 3)",
            xaxis={"linecolor": settings.Theme.BORDER},
            yaxis={"title": {"text": "Documents"}, "gridcolor": "#EEF2F7",
                   "linecolor": settings.Theme.BORDER},
        )
    )
    st.plotly_chart(band_fig, width="stretch", config={"displayModeBar": False})
    st.caption(
        f"Corpus composition: short {band_counts['short']}, medium "
        f"{band_counts['medium']}, long {band_counts['long']}, very long "
        f"{band_counts['very_long']}. Length is not a proxy for relevance in the "
        "evaluation labels — highly relevant documents occur in every band, which is "
        "what makes the length statistics below interpretable."
    )

    ui.section_label("Measured length statistics, by configuration")

    _stored = experiment_store.load()
    if _stored.available:
        _render_measured_lengths(_stored)
    else:
        st.info(_stored.message, icon=":material/science:")
        st.caption(
            "No local length statistics are shown until the experiment has been run. "
            "None are written into the application, so there is nothing to fall back "
            "on."
        )

    ui.section_label("Controlled truncation: content held fixed, length varied")

    st.markdown(
        """<div class="as-card as-card-tight">
<div style="font-size:0.845rem;color:#475569;line-height:1.6">
The correlation above is observational: longer and shorter abstracts differ in
content as well as in length, so an association between the two cannot be
attributed to length alone. This experiment is controlled. The same abstract is
embedded at a quarter, a half, three quarters and its full length against the
same query, so topic and wording are held fixed and only length varies. If the
model preferred length as such, similarity would rise with every step.
</div></div>""",
        unsafe_allow_html=True,
    )

    if app_cache.require_index():
        _render_truncation()

with tab_fixes:
    ui.section_label("Task 127.3(c) — two ways to reduce length bias")

    fix_a, fix_b = st.columns(2, gap="medium")

    with fix_a:
        st.markdown(
            f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.BLUE};height:100%">
<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;
text-transform:uppercase;color:{settings.Theme.BLUE}">Remedy 1</div>
<div style="font-size:1.05rem;font-weight:650;margin:0.3rem 0 0.5rem">
Chunk documents before embedding</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
Split each document into passages of roughly uniform length and embed each
separately. A document is then represented by several focused vectors instead
of one averaged one.
<br><br>
<strong>Why it works.</strong> It removes the mechanism directly. A long
document can no longer win on breadth, because no single vector carries its
full breadth any more. Each chunk competes on how well it alone answers the
query, and because chunks are roughly equal in length, length stops varying
between candidates at all.
<br><br>
<strong>Cost.</strong> More vectors to store and search. Context can be split
across a boundary, so a passage may lose the sentence that explains it.
</div></div>""",
            unsafe_allow_html=True,
        )

    with fix_b:
        st.markdown(
            f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.VIOLET};height:100%">
<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;
text-transform:uppercase;color:{settings.Theme.VIOLET}">Remedy 2</div>
<div style="font-size:1.05rem;font-weight:650;margin:0.3rem 0 0.5rem">
Rerank with a cross-encoder</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
Retrieve a wider candidate list with the fast bi-encoder, then rescore each
candidate by feeding the query and the passage through a model
<em>together</em>.
<br><br>
<strong>Why it works.</strong> A cross-encoder never compresses the passage
into a query-independent vector, so breadth cannot help a document. It attends
to the query and the passage jointly and judges whether <em>this</em> passage
answers <em>this</em> question. A focused short abstract that answers it
precisely outscores a long one that merely mentions the topic.
<br><br>
<strong>Cost.</strong> One model pass per candidate, so it is far slower. It
reorders a shortlist; it cannot search the corpus.
</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """<div class="as-card as-card-tight" style="margin-top:0.3rem">
<div style="font-size:0.845rem;color:#475569;line-height:1.6">
<strong>They compose.</strong> Chunking narrows what is retrieved; reranking
corrects the order of what came back. Both are implemented in this application:
chunking runs during indexing (<code>src/document_chunker.py</code>) and powers
the Research Copilot's citations, and reranking is available on the Research
Search page and enabled by default in the Copilot
(<code>src/reranking_engine.py</code>).
</div></div>""",
        unsafe_allow_html=True,
    )

    ui.section_label("Live demonstration — reranking on this corpus")

    if not app_cache.require_index():
        st.stop()

    demo_query = st.text_input(
        "Query to demonstrate with",
        value="how does salinity reduce rice panicle number",
        key="rerank_demo_query",
    )

    if st.button("Retrieve, then rerank", type="primary", key="rerank_demo_btn"):
        if app_cache.ensure_model_ready() is None:
            st.stop()
        from src import retrieval_engine as rengine

        with st.spinner("Running bi-encoder retrieval, then cross-encoder reranking..."):
            before = rengine.search(demo_query, "D", top_k=6, level=vs.CHUNK_LEVEL)
            after = rengine.search(demo_query, "D", top_k=6, level=vs.CHUNK_LEVEL, rerank=True)

        if not before.hits:
            st.info("No results for that query.")
        else:
            col_before, col_after = st.columns(2, gap="medium")

            with col_before:
                st.markdown("**Before — bi-encoder order**")
                for hit in before.hits:
                    st.markdown(
                        f"""<div class="as-card as-card-tight" style="margin-bottom:0.4rem">
<div style="font-size:0.8rem"><strong>{hit.rank}.</strong>
{html.escape(hit.title[:40])}</div>
<div style="font-size:0.72rem;color:#64748B;margin-top:0.2rem">
{html.escape(hit.section)} · {hit.word_count} words ·
cosine {hit.similarity:.3f}</div></div>""",
                        unsafe_allow_html=True,
                    )

            with col_after:
                st.markdown("**After — cross-encoder order**")
                for hit in after.hits:
                    change = hit.rank_change or 0
                    badge = ""
                    if change > 0:
                        badge = f'<span style="color:{settings.Theme.GREEN};font-weight:600"> up {change}</span>'
                    elif change < 0:
                        badge = f'<span style="color:{settings.Theme.AMBER};font-weight:600"> down {abs(change)}</span>'
                    st.markdown(
                        f"""<div class="as-card as-card-tight" style="margin-bottom:0.4rem">
<div style="font-size:0.8rem"><strong>{hit.rank}.</strong>
{html.escape(hit.title[:40])}{badge}</div>
<div style="font-size:0.72rem;color:#64748B;margin-top:0.2rem">
{html.escape(hit.section)} · {hit.word_count} words ·
ce {hit.rerank_score:+.2f}</div></div>""",
                        unsafe_allow_html=True,
                    )

            len_before = np.mean([h.word_count for h in before.hits])
            len_after = np.mean([h.word_count for h in after.hits])
            moved = sum(1 for h in after.hits if (h.rank_change or 0) != 0)

            r1, r2, r3 = st.columns(3, gap="medium")
            with r1:
                ui.metric_card("Positions changed", str(moved),
                               f"of {len(after.hits)} results", accent="violet")
            with r2:
                ui.metric_card("Mean length before", f"{len_before:.0f} w", accent="blue")
            with r3:
                ui.metric_card(
                    "Mean length after", f"{len_after:.0f} w",
                    f"{metrics.percent_higher(len_before, len_after):+.1f}% change"
                    if len_before else "",
                    accent="green" if len_after <= len_before else "amber",
                )

            st.caption(
                "Cross-encoder scores are unbounded logits, comparable within one query "
                "but not against cosine similarities or across queries."
            )
