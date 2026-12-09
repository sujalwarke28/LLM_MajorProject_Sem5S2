"""Experiment Lab — Task 127.2.

Three things are kept strictly apart on this page:

  * Table 127.1, supplied by the problem statement, displayed as given.
  * Relative improvement, computed from those supplied values.
  * Local experimental results, measured on the 15-document demonstration
    corpus with hand-authored relevance labels.

They never share a table or a chart.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from src import app_cache, benchmark_data as bd, metrics, retrieval_config, ui

ui.page_header(
    "Experiment Lab",
    "The four embedding input configurations from Problem Statement 127, the "
    "relative improvement each delivers, and what the same configurations do on this "
    "installation's own corpus.",
    eyebrow="Retrieval Intelligence",
)

limitation = retrieval_config.describe_limitations()
if limitation:
    st.warning(limitation, icon=":material/warning:")

tab_setups, tab_improve, tab_compare, tab_local = st.tabs(
    ["Configurations", "Relative improvement", "Compare two setups", "Local experiment"]
)

# ==========================================================================
# TAB 1 — Configurations
# ==========================================================================

with tab_setups:
    ui.section_label("The four experimental configurations")

    example_query = bd.EXAMPLE_QUERY
    example_title = "Development of Salt-Tolerant Rice Varieties"
    example_abstract = (
        "The development of salt-tolerant rice varieties represents a central strategy "
        "for sustaining cereal production across salt-affected landscapes."
    )

    for cfg in retrieval_config.all_configs():
        bench = bd.setup(cfg.setup)
        with st.container(border=True):
            head, score = st.columns([3, 1.1], vertical_alignment="top")
            with head:
                st.markdown(
                    f"""<div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap">
<span style="font-size:1.05rem;font-weight:700">Setup {cfg.setup}</span>
{ui.correctness_pill(cfg.correctness)}
</div>
<div style="font-size:0.865rem;color:#475569;margin-top:0.35rem;
line-height:1.55">{html.escape(bench.description)}</div>""",
                    unsafe_allow_html=True,
                )
            with score:
                st.markdown(
                    f"""<div style="text-align:right">
<div style="font-size:0.68rem;color:#94A3B8;text-transform:uppercase;
letter-spacing:0.06em">Benchmark</div>
<div style="font-family:'JetBrains Mono',monospace;font-size:0.84rem;
color:#334155;line-height:1.6">
Recall@10 <strong>{bench.recall_at_10:.2f}</strong><br>
nDCG@10 <strong>{bench.ndcg_at_10:.2f}</strong></div></div>""",
                    unsafe_allow_html=True,
                )

            left, right = st.columns(2, gap="medium")
            with left:
                ui.io_block(
                    "Query input",
                    cfg.query_prefix,
                    example_query,
                    prefix_is_wrong=cfg.query_prefix == retrieval_config.PASSAGE_PREFIX,
                )
            with right:
                ui.io_block(
                    "Document input",
                    cfg.doc_prefix,
                    example_abstract,
                    title=example_title if cfg.prepend_title else None,
                )

            explanation = {
                "A": (
                    "The system as originally built. The model card specifies two prefixes "
                    "and neither was applied, so every vector in the corpus was produced "
                    "from text the model never saw in this form during training."
                ),
                "B": (
                    "The documented configuration. Queries and passages are marked as what "
                    "they are, restoring the asymmetry the model was contrastively trained "
                    "to exploit."
                ),
                "C": (
                    "A plausible but incorrect guess: the same prefix on both sides. It "
                    "beats doing nothing, because at least the documents are now formatted "
                    "correctly, but it tells the model that a three-word question is a "
                    "passage, so the query side is still wrong."
                ),
                "D": (
                    "Setup B plus the paper title inside the passage. The title is a dense, "
                    "query-like statement of the document's subject, so it raises signal "
                    "without adding length - which also helps short abstracts compete."
                ),
            }[cfg.setup]
            st.caption(explanation)

# ==========================================================================
# TAB 2 — Relative improvement (Task 127.2a and 127.2c)
# ==========================================================================

with tab_improve:
    ui.section_label("Task 127.2(a) — relative improvement of B, C and D over A")

    ui.provenance_note("benchmark")

    st.markdown(
        """<div class="as-card as-card-tight">
<div style="font-size:0.82rem;color:#475569">Formula applied to every cell below:</div>
<div class="as-io" style="margin-top:0.4rem">
<span class="as-io-body">relative improvement (%) = </span>
<span class="as-io-prefix">((New Value - Original Value) / Original Value) x 100</span>
</div></div>""",
        unsafe_allow_html=True,
    )

    baseline = bd.setup(bd.BASELINE_SETUP)
    rows = metrics.improvement_table(
        baseline.recall_at_10,
        baseline.ndcg_at_10,
        {s: (bd.setup(s).recall_at_10, bd.setup(s).ndcg_at_10) for s in ("B", "C", "D")},
    )

    table = pd.DataFrame(
        [
            {
                "Setup": r.setup,
                "Recall@10": f"{r.recall_new:.2f}",
                "Recall improvement": f"{r.recall_improvement_pct:.2f}%",
                "nDCG@10": f"{r.ndcg_new:.2f}",
                "nDCG improvement": f"{r.ndcg_improvement_pct:.2f}%",
                "nDCG gains more": "yes" if r.ndcg_gains_more else "no",
            }
            for r in rows
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        f"Baseline is Setup A (Recall@10 {baseline.recall_at_10:.2f}, "
        f"nDCG@10 {baseline.ndcg_at_10:.2f}). Every percentage is computed from the "
        "supplied benchmark values at display time, not stored."
    )

    chart_left, chart_right = st.columns([1.3, 1], gap="medium")

    with chart_left:
        fig = go.Figure()
        fig.add_bar(
            name="Recall@10 improvement",
            x=[f"Setup {r.setup}" for r in rows],
            y=[r.recall_improvement_pct for r in rows],
            marker_color=settings.Theme.BLUE,
            text=[f"{r.recall_improvement_pct:.2f}%" for r in rows],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Recall improvement: %{y:.2f}%<extra></extra>",
        )
        fig.add_bar(
            name="nDCG@10 improvement",
            x=[f"Setup {r.setup}" for r in rows],
            y=[r.ndcg_improvement_pct for r in rows],
            marker_color=settings.Theme.VIOLET,
            text=[f"{r.ndcg_improvement_pct:.2f}%" for r in rows],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>nDCG improvement: %{y:.2f}%<extra></extra>",
        )
        fig.update_layout(
            **ui.plotly_layout(
                height=330,
                barmode="group",
                title="Relative improvement over Setup A",
                yaxis={
                    "title": {"text": "Improvement (%)", "font": {"size": 11.5, "color": settings.Theme.TEXT_MUTED}},
                    "range": [0, 33],
                    "gridcolor": "#EEF2F7",
                    "linecolor": settings.Theme.BORDER,
                    "ticksuffix": "%",
                },
            )
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with chart_right:
        st.markdown(
            f"""<div class="as-card">
<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.07em;
text-transform:uppercase;color:{settings.Theme.GREEN};margin-bottom:0.5rem">
Worked example — Setup B recall</div>
<div class="as-io" style="font-size:0.8rem">
<span class="as-io-body">((0.72 - 0.61) / 0.61) x 100</span><br>
<span class="as-io-body">= (0.11 / 0.61) x 100</span><br>
<span class="as-io-prefix">= 18.03%</span>
</div>
<div style="font-size:0.78rem;color:#64748B;margin-top:0.5rem;line-height:1.55">
Adding two short strings to the text before embedding recovers eighteen
percent of retrieval recall. No model was retrained and no data was added.
</div></div>""",
            unsafe_allow_html=True,
        )

    # ---- Task 127.2(c) ----
    ui.section_label("Task 127.2(c) — why nDCG improves relatively more than recall")

    gap_rows = [r for r in rows if r.setup in ("B", "D")]
    gcols = st.columns(len(gap_rows) + 1, gap="medium")
    for col, row in zip(gcols, gap_rows):
        with col:
            ui.metric_card(
                f"Setup {row.setup} — gap",
                f"+{row.improvement_gap_pct_points:.2f} pts",
                f"nDCG {row.ndcg_improvement_pct:.2f}% vs recall "
                f"{row.recall_improvement_pct:.2f}%",
                accent="violet",
                badge_kind="benchmark",
            )
    with gcols[-1]:
        c_row = next(r for r in rows if r.setup == "C")
        ui.metric_card(
            "Setup C — gap",
            f"{c_row.improvement_gap_pct_points:+.2f} pts",
            "The exception: C barely moves either metric",
            accent="amber",
            badge_kind="benchmark",
        )

    st.markdown(
        """<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
The two metrics measure different things, and fixing the prefixes mostly improves the
thing nDCG measures.
<br><br>
<strong>Recall@10 asks a yes/no question:</strong> is the relevant abstract somewhere in
the top ten? It counts set membership and ignores order entirely. A relevant document at
rank 10 scores exactly the same as one at rank 1.
<br><br>
<strong>nDCG@10 asks where:</strong> each hit is discounted by log<sub>2</sub>(rank + 1),
so position carries weight. Promoting a relevant document from rank 8 to rank 2 raises
nDCG substantially while leaving recall completely unchanged.
<br><br>
<strong>Why the fix favours nDCG.</strong> Under Setup A the query and document vectors
are misaligned, but not randomly so - both still encode the topic, so genuinely relevant
abstracts mostly remain <em>somewhere</em> in the top ten. What the misalignment destroys
is fine-grained ordering within that set, because the similarity scores separating a
precise match from a loose one are distorted. Applying the correct prefixes restores that
ordering more than it changes membership. Most of the gain is therefore documents moving
<em>up</em> rather than documents newly <em>appearing</em> - which is exactly the gain
nDCG rewards and recall cannot see.
<br><br>
Setup D widens the gap further (27.08% against 22.95%) for the same reason: the title
sharpens which document best matches a query, which is a ranking improvement more than a
retrieval one.
</div></div>""",
        unsafe_allow_html=True,
    )

    with st.expander("Demonstration — identical documents, different order"):
        st.markdown(
            "Two result lists containing exactly the same relevant documents, "
            "differing only in where they are ranked:"
        )
        demo_rel = {"d1": 2, "d2": 1}
        good = ["d1", "d2", "x", "y", "z"]
        poor = ["x", "y", "z", "d1", "d2"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Ordering": "Relevant docs at ranks 1-2",
                        "Recall@5": f"{metrics.recall_at_k(good, demo_rel, 5):.3f}",
                        "nDCG@5": f"{metrics.ndcg_at_k(good, demo_rel, 5):.3f}",
                    },
                    {
                        "Ordering": "Relevant docs at ranks 4-5",
                        "Recall@5": f"{metrics.recall_at_k(poor, demo_rel, 5):.3f}",
                        "nDCG@5": f"{metrics.ndcg_at_k(poor, demo_rel, 5):.3f}",
                    },
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Recall is identical in both rows because the same documents are present. "
            "nDCG falls by more than half. This is computed live by `src/metrics.py`."
        )

# ==========================================================================
# TAB 3 — Compare two setups
# ==========================================================================

with tab_compare:
    ui.section_label("Select two configurations to compare")

    pick_left, pick_right = st.columns(2, gap="medium")
    with pick_left:
        left_setup = st.selectbox(
            "Configuration A", list(bd.SETUP_ORDER), index=0, key="cmp_left",
            format_func=lambda s: f"Setup {s}",
        )
    with pick_right:
        right_setup = st.selectbox(
            "Configuration B", list(bd.SETUP_ORDER), index=3, key="cmp_right",
            format_func=lambda s: f"Setup {s}",
        )

    if left_setup == right_setup:
        st.info("Choose two different configurations to compare.", icon=":material/info:")
    else:
        left_bench, right_bench = bd.setup(left_setup), bd.setup(right_setup)
        left_cfg = retrieval_config.get_config(left_setup)
        right_cfg = retrieval_config.get_config(right_setup)

        ui.provenance_note("benchmark")

        recall_delta = metrics.relative_improvement(
            left_bench.recall_at_10, right_bench.recall_at_10
        )
        ndcg_delta = metrics.relative_improvement(
            left_bench.ndcg_at_10, right_bench.ndcg_at_10
        )

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        with m1:
            ui.metric_card(
                f"Setup {left_setup} Recall@10", f"{left_bench.recall_at_10:.2f}",
                accent="blue", badge_kind="benchmark",
            )
        with m2:
            ui.metric_card(
                f"Setup {right_setup} Recall@10", f"{right_bench.recall_at_10:.2f}",
                f"{recall_delta:+.2f}% against Setup {left_setup}",
                accent="green" if recall_delta > 0 else "amber",
                badge_kind="benchmark",
            )
        with m3:
            ui.metric_card(
                f"Setup {left_setup} nDCG@10", f"{left_bench.ndcg_at_10:.2f}",
                accent="violet", badge_kind="benchmark",
            )
        with m4:
            ui.metric_card(
                f"Setup {right_setup} nDCG@10", f"{right_bench.ndcg_at_10:.2f}",
                f"{ndcg_delta:+.2f}% against Setup {left_setup}",
                accent="green" if ndcg_delta > 0 else "amber",
                badge_kind="benchmark",
            )

        st.markdown("")
        diff_rows = [
            {
                "Property": "Query prefix",
                f"Setup {left_setup}": left_cfg.query_prefix_display,
                f"Setup {right_setup}": right_cfg.query_prefix_display,
                "Differs": "yes" if left_cfg.query_prefix != right_cfg.query_prefix else "no",
            },
            {
                "Property": "Document prefix",
                f"Setup {left_setup}": left_cfg.doc_prefix_display,
                f"Setup {right_setup}": right_cfg.doc_prefix_display,
                "Differs": "yes" if left_cfg.doc_prefix != right_cfg.doc_prefix else "no",
            },
            {
                "Property": "Title prepended",
                f"Setup {left_setup}": "yes" if left_cfg.prepend_title else "no",
                f"Setup {right_setup}": "yes" if right_cfg.prepend_title else "no",
                "Differs": "yes" if left_cfg.prepend_title != right_cfg.prepend_title else "no",
            },
            {
                "Property": "Matches model card",
                f"Setup {left_setup}": "yes" if left_cfg.is_model_card_correct else "no",
                f"Setup {right_setup}": "yes" if right_cfg.is_model_card_correct else "no",
                "Differs": "yes"
                if left_cfg.is_model_card_correct != right_cfg.is_model_card_correct
                else "no",
            },
        ]
        st.dataframe(pd.DataFrame(diff_rows), hide_index=True, width="stretch")

        doc_changed = (
            left_cfg.doc_prefix != right_cfg.doc_prefix
            or left_cfg.prepend_title != right_cfg.prepend_title
        )
        if doc_changed:
            st.warning(
                f"Moving from Setup {left_setup} to Setup {right_setup} changes the "
                "document-side input text, so every stored document vector must be "
                "regenerated. See the Cost Calculator for what that costs.",
                icon=":material/currency_rupee:",
            )
        else:
            st.success(
                f"Setups {left_setup} and {right_setup} format documents identically — "
                "only the query prefix differs. Queries are embedded per request, so this "
                "change requires no corpus re-embedding and costs nothing.",
                icon=":material/check_circle:",
            )

        fig = go.Figure()
        for name, bench in ((left_setup, left_bench), (right_setup, right_bench)):
            fig.add_bar(
                name=f"Setup {name}",
                x=["Recall@10", "nDCG@10"],
                y=[bench.recall_at_10, bench.ndcg_at_10],
                marker_color=ui.SETUP_COLOURS.get(name, settings.Theme.BLUE),
                text=[f"{bench.recall_at_10:.2f}", f"{bench.ndcg_at_10:.2f}"],
                textposition="outside",
            )
        fig.update_layout(
            **ui.plotly_layout(
                height=320,
                barmode="group",
                title=f"Setup {left_setup} against Setup {right_setup} (original benchmark)",
                yaxis={"range": [0, 0.9], "gridcolor": "#EEF2F7",
                       "linecolor": settings.Theme.BORDER},
            )
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ==========================================================================
# TAB 4 — Local experiment
# ==========================================================================


with tab_local:
    ui.section_label("Local experiment on the demonstration corpus")

    from src import corpus_spec, experiment_store

    stored = experiment_store.load()

    ui.provenance_note(
        "local",
        f"Measured on {len(corpus_spec.DOCUMENTS)} synthetic documents with 30 "
        "hand-authored graded queries, stored in "
        "data/_corpus/relevance_judgements.json. Never mixed with Table 127.1.",
    )

    if not stored.available:
        st.info(stored.message, icon=":material/science:")
        st.caption(
            "Nothing on this page falls back to a written-in number. If the "
            "experiment has not been run, no local figures are shown at all."
        )
        st.stop()

    HEADLINE_K = int(stored.payload.get("headline_k", 10))
    k_values = stored.k_values()
    setups = stored.setups()

    st.caption(
        f"Measured {stored.computed_at} with {stored.payload['embedding_model']} - "
        f"{stored.payload['n_queries']} queries, {stored.payload['n_documents']} "
        f"documents, recall counts grade >= {stored.payload['recall_min_grade']}, "
        f"nDCG uses graded relevance 0-3. Re-run with "
        f"`{experiment_store.RUN_COMMAND}`."
    )

    info = st.columns(4, gap="medium")
    with info[0]:
        ui.metric_card(
            "Queries", str(stored.payload["n_queries"]), "graded 0-3", accent="green"
        )
    with info[1]:
        ui.metric_card(
            "Documents", str(stored.payload["n_documents"]), "fixed eval corpus",
            accent="green",
        )
    with info[2]:
        ui.metric_card(
            "Mean abstract", f"{stored.payload['corpus_mean_length']:.0f} w",
            f"relevant: {stored.payload['corpus_mean_relevant_length']:.0f} w",
            accent="green",
        )
    with info[3]:
        ui.metric_card(
            "Saturated?", "No" if not stored.payload["is_saturated"] else "Yes",
            f"nDCG@{HEADLINE_K} spread "
            f"{max(stored.metric(s,'ndcg',HEADLINE_K) for s in setups) - min(stored.metric(s,'ndcg',HEADLINE_K) for s in setups):.4f}",
            accent="green" if not stored.payload["is_saturated"] else "amber",
        )

    st.markdown("")

    # ---------------------------------------------------------------- metrics
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Setup": s,
                    **{f"Recall@{k}": f"{stored.metric(s, 'recall', k):.3f}" for k in k_values},
                    f"nDCG@{HEADLINE_K}": f"{stored.metric(s, 'ndcg', HEADLINE_K):.4f}",
                    "Length-bias rho": f"{stored.rho(s):+.4f}",
                }
                for s in setups
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Recall@10 is meaningful on {stored.payload['n_documents']} documents - the "
        "top 10 is a tenth of the corpus. Recall@1 is bounded above by "
        "1 / (relevant documents for that query), so its low absolute value "
        "reflects relevant-set size, not a failure to rank: the top result is "
        "relevant for almost every query under every configuration."
    )

    # ---------------------------------------------------------- improvement
    ui.section_label(f"Relative improvement over Setup A, measured locally")

    imp = stored.improvements(HEADLINE_K)
    if imp:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Setup": r["setup"],
                        f"Recall@{HEADLINE_K}": f"{r['recall_new']:.3f}",
                        "vs A": f"{r['recall_improvement_pct']:+.2f}%",
                        f"nDCG@{HEADLINE_K}": f"{r['ndcg_new']:.4f}",
                        "vs A ": f"{r['ndcg_improvement_pct']:+.2f}%",
                        "Gap (pp)": f"{r['improvement_gap_pct_points']:+.2f}",
                    }
                    for r in imp
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    st.warning(stored.payload["discrimination_note"], icon=":material/science:")

    # ----------------------------------------------------------------- chart
    metric_choice = st.radio(
        "Chart metric",
        ["Recall@K", f"nDCG@{HEADLINE_K}", "Length-bias rho"],
        horizontal=True,
        label_visibility="collapsed",
    )

    fig_local = go.Figure()
    if metric_choice == "Recall@K":
        for s in setups:
            fig_local.add_scatter(
                x=k_values,
                y=[stored.metric(s, "recall", k) for k in k_values],
                mode="lines+markers",
                name=f"Setup {s}",
                line={"color": ui.SETUP_COLOURS.get(s), "width": 2.5},
                hovertemplate=f"<b>Setup {s}</b><br>Recall@%{{x}} = %{{y:.3f}}<extra></extra>",
            )
        fig_local.update_layout(
            **ui.plotly_layout(
                height=340,
                title="Recall@K by configuration (local demonstration corpus)",
                xaxis={"title": {"text": "K"}, "tickvals": k_values,
                       "linecolor": settings.Theme.BORDER},
                yaxis={"title": {"text": "Recall"}, "gridcolor": "#EEF2F7",
                       "linecolor": settings.Theme.BORDER},
            )
        )
    elif metric_choice.startswith("nDCG"):
        vals = [stored.metric(s, "ndcg", HEADLINE_K) for s in setups]
        fig_local.add_bar(
            x=[f"Setup {s}" for s in setups],
            y=vals,
            marker_color=[ui.SETUP_COLOURS.get(s) for s in setups],
            text=[f"{v:.4f}" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>nDCG = %{y:.4f}<extra></extra>",
        )
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 0.5, 0.005)
        fig_local.update_layout(
            **ui.plotly_layout(
                height=340,
                title=f"nDCG@{HEADLINE_K} by configuration (note the narrow axis range)",
                yaxis={"title": {"text": f"nDCG@{HEADLINE_K}"},
                       "range": [lo - pad, hi + pad], "gridcolor": "#EEF2F7",
                       "linecolor": settings.Theme.BORDER},
                showlegend=False,
            )
        )
    else:
        vals = [stored.rho(s) for s in setups]
        fig_local.add_bar(
            x=[f"Setup {s}" for s in setups],
            y=vals,
            marker_color=[
                settings.Theme.RED if v > 0.04
                else settings.Theme.AMBER if v > 0.02
                else settings.Theme.GREEN
                for v in vals
            ],
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>rho = %{y:.4f}<extra></extra>",
        )
        fig_local.add_hline(y=0, line_color=settings.Theme.BORDER, line_width=1)
        fig_local.update_layout(
            **ui.plotly_layout(
                height=340,
                title="Length-similarity correlation among irrelevant documents",
                yaxis={"title": {"text": "Spearman rho"}, "gridcolor": "#EEF2F7",
                       "linecolor": settings.Theme.BORDER},
                showlegend=False,
            )
        )
    st.plotly_chart(fig_local, width="stretch", config={"displayModeBar": False})

    # ------------------------------------------------- why so little moves
    ui.section_label("Why the configurations barely separate here")

    agreements = stored.agreements()
    if agreements:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Setup": a["setup"],
                        "vs": a["baseline"],
                        "Spearman (full ranking)": f"{a['spearman_full']:.4f}",
                        "Top-1 same": f"{a['overlap_top_1'] * 100:.0f}%",
                        "Top-3 shared": f"{a['overlap_top_3'] * 100:.0f}%",
                        "Top-10 shared": f"{a['overlap_top_10'] * 100:.0f}%",
                    }
                    for a in agreements
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    st.markdown(
        f"""<div class="as-card as-card-tight">
<div style="font-size:0.845rem;color:#475569;line-height:1.65">{stored.payload["ranking_agreement_note"]}
</div></div>""",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------ per-query table
    ui.section_label("Per-query results")

    per_query_setup = st.selectbox(
        "Configuration", setups, index=min(1, len(setups) - 1), key="pq_setup"
    )
    rows = []
    for entry in stored.queries(per_query_setup):
        rows.append(
            {
                "Query": entry["query"],
                "Topic": entry["topic"],
                "Breadth": entry["breadth"],
                "Relevant": entry["n_relevant"],
                **{
                    f"R@{k}": f"{entry['recall_at_k'].get(str(k), 0):.3f}"
                    for k in k_values
                },
                f"nDCG@{HEADLINE_K}": f"{entry['ndcg_at_k'].get(str(HEADLINE_K), 0):.3f}",
                "Missed": len(entry["missed_relevant"]),
            }
        )
    per_query = pd.DataFrame(rows)
    st.dataframe(per_query, hide_index=True, width="stretch", height=420)
    st.caption(
        "\"Breadth\" marks queries with 10 or more relevant documents, where "
        f"Recall@{HEADLINE_K} is structurally capped below 1.00. \"Missed\" counts "
        f"relevant documents outside the top {HEADLINE_K}."
    )

    # ------------------------------------------------------ query inspector
    ui.section_label("Inspect the documents retrieved for one query")

    chosen_query = st.selectbox(
        "Query", stored.query_texts(), key="inspect_query"
    )
    inspect_setups = st.multiselect(
        "Configurations to compare", setups, default=setups, key="inspect_setups"
    )

    for setup_name in inspect_setups:
        entry = stored.query_for(setup_name, chosen_query)
        if entry is None:
            continue
        with st.expander(
            f"Setup {setup_name} - "
            f"R@{HEADLINE_K} {entry['recall_at_k'].get(str(HEADLINE_K), 0):.3f}, "
            f"nDCG@{HEADLINE_K} {entry['ndcg_at_k'].get(str(HEADLINE_K), 0):.3f}",
            expanded=(setup_name == inspect_setups[0]),
        ):
            _cfg = retrieval_config.get_config(setup_name)
            ui.io_block(
                "Embedded query string",
                _cfg.query_prefix,
                chosen_query,
                prefix_is_wrong=(_cfg.query_prefix == retrieval_config.PASSAGE_PREFIX),
            )
            detail = []
            for rank, (doc_id, sim, grade) in enumerate(
                zip(entry["top_doc_ids"], entry["top_similarities"], entry["top_grades"]),
                start=1,
            ):
                doc = corpus_spec.DOCUMENTS_BY_ID.get(doc_id)
                detail.append(
                    {
                        "Rank": rank,
                        "Doc": doc_id,
                        "Grade": grade,
                        "Relevant": "yes" if grade >= stored.payload["recall_min_grade"] else "no",
                        "Similarity": f"{sim:.4f}",
                        "Words": doc.abstract_word_count if doc else 0,
                        "Band": doc.intended_length_band if doc else "",
                        "Title": doc.title if doc else "",
                    }
                )
            st.dataframe(pd.DataFrame(detail), hide_index=True, width="stretch")

            missed = entry["missed_relevant"]
            if missed:
                st.caption(
                    f"Relevant documents outside the top {HEADLINE_K}: "
                    + ", ".join(
                        f"{m['doc_id']} (grade {m['grade']}, rank "
                        + (str(m["rank"]) if m["rank"] else "not retrieved")
                        + ")"
                        for m in missed
                    )
                )
            else:
                st.caption(
                    f"Every relevant document appears in the top {HEADLINE_K} "
                    "for this configuration."
                )

    if stored.payload["notes"]:
        st.warning(stored.payload["notes"][0], icon=":material/science:")
