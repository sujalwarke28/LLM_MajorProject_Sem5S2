"""Cost Calculator — Task 127.2(b).

Answers both halves of the task: whether Setup B requires re-embedding the
corpus (it does, and the page explains why), and what that costs.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from src import app_cache, corpus_spec, ui
from src import benchmark_data as bd
from src import cost_calculator as cc
from src import retrieval_config as rc

ui.page_header(
    "Cost Calculator",
    "What it costs to re-embed the corpus after changing the document input format, and "
    "why the query side costs nothing.",
    eyebrow="Analytics",
)

# ==========================================================================
# The reasoning half
# ==========================================================================

ui.section_label("Task 127.2(b) — does Setup B require re-embedding the whole corpus?")

requirement, default_estimate = cc.setup_b_answer()

answer_col, explain_col = st.columns([1, 2.1], gap="medium")

with answer_col:
    ui.metric_card(
        "Answer",
        "Yes — for documents",
        "Query-side changes cost nothing",
        accent="amber",
    )

with explain_col:
    st.markdown(
        """<div class="as-card" style="height:100%">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
A vector is a function of the exact text that was embedded. Setup A embedded
<code>"An abstract..."</code>; Setup B embeds <code>"passage: An abstract..."</code>.
Those are different inputs, so they produce different vectors, and there is no way to
patch the stored ones — the prefix is not a separable component that can be added
afterwards. Every document vector must be generated again.
<br><br>
<strong>Queries are different, and this is the asymmetry that matters commercially.</strong>
Document vectors are computed once and stored. Query vectors are computed fresh on every
search and thrown away. Changing <code>"query: "</code> therefore changes only the code
path that runs per request — it costs one embedding per search, which you were paying
anyway. There is no corpus-wide cost on the query side at all.
</div></div>""",
        unsafe_allow_html=True,
    )

st.markdown("")

transition_rows = []
for name in ("B", "C", "D"):
    req = cc.reembedding_requirement(name)
    transition_rows.append(
        {
            "Move from Setup A to": f"Setup {name}",
            "Document text changes": "yes" if req.documents_must_be_reembedded else "no",
            "Re-embed corpus": "required" if req.documents_must_be_reembedded else "not required",
            "Query text changes": "yes" if req.queries_must_be_reembedded else "no",
            "Corpus-wide cost": "yes" if req.documents_must_be_reembedded else "none",
        }
    )

b_to_c = cc.reembedding_requirement("C", baseline="B")
transition_rows.append(
    {
        "Move from Setup A to": "Setup B to Setup C",
        "Document text changes": "no",
        "Re-embed corpus": "not required",
        "Query text changes": "yes",
        "Corpus-wide cost": "none",
    }
)

st.dataframe(pd.DataFrame(transition_rows), hide_index=True, width="stretch")
st.caption(
    "The last row is the instructive case. Setups B and C format documents identically "
    "and differ only in the query prefix, so switching between them is free — this "
    "application stores a single shared set of document vectors for both."
)

# ==========================================================================
# The arithmetic half
# ==========================================================================

ui.section_label("Re-embedding cost")

ui.provenance_note(
    "assumption",
    "The 300-token figure is the problem statement's own estimate, supplied as "
    "'average tokens per abstract with title'.",
)

st.markdown(
    f"""<div class="as-card as-card-tight">
<div style="font-size:0.82rem;color:#475569;line-height:1.6">
<strong>A note on that assumption.</strong> Table 127.2 gives 300 tokens per abstract
<em>with title</em>, which is strictly the Setup D document format; Setup B embeds the
abstract without a prepended title and would average somewhat fewer tokens. The
problem statement supplies only the with-title figure, so the headline answer below
uses it as given rather than substituting an invented number. Adjust the token field
to see how sensitive the result is.
</div></div>""",
    unsafe_allow_html=True,
)

input_col, result_col = st.columns([1, 1.25], gap="medium")

with input_col:
    st.markdown("**Inputs**")
    n_documents = st.number_input(
        "Number of documents",
        min_value=0,
        max_value=100_000_000,
        value=bd.ORIGINAL_CORPUS_SIZE,
        step=10_000,
        help="Problem statement default: 280,000 abstracts.",
    )
    avg_tokens = st.number_input(
        "Average tokens per document",
        min_value=0,
        max_value=100_000,
        value=bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE,
        step=10,
        help="Problem statement default: 300 tokens per abstract with title.",
    )
    price = st.number_input(
        f"Price per million tokens ({bd.CURRENCY_SYMBOL})",
        min_value=0.0,
        max_value=10_000.0,
        value=bd.HOSTED_EMBEDDING_PRICE_INR_PER_MILLION,
        step=0.5,
        format="%.2f",
        help="Problem statement default: Rs.2 per million tokens.",
    )

    if st.button("Reset to problem statement defaults", width="stretch"):
        st.rerun()

estimate = cc.estimate_cost(int(n_documents), int(avg_tokens), float(price))
is_default = (
    int(n_documents) == bd.ORIGINAL_CORPUS_SIZE
    and int(avg_tokens) == bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE
    and float(price) == bd.HOSTED_EMBEDDING_PRICE_INR_PER_MILLION
)

with result_col:
    st.markdown("**Result**")
    ui.metric_card(
        "Estimated re-embedding cost",
        estimate.formatted_cost(),
        f"{estimate.total_tokens:,} tokens "
        f"({estimate.millions_of_tokens:,.2f} million)",
        accent="green" if is_default else "violet",
        badge_kind="assumption" if is_default else None,
    )

    st.markdown(
        '<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.07em;'
        'text-transform:uppercase;color:#64748B;margin:0.7rem 0 0.3rem">Workings</div>',
        unsafe_allow_html=True,
    )
    steps = "<br>".join(
        f'<span style="color:#94A3B8">{i}.</span> {step}'
        for i, step in enumerate(estimate.workings(), 1)
    )
    st.markdown(f'<div class="as-io">{steps}</div>', unsafe_allow_html=True)

    if is_default:
        st.success(
            f"This reproduces the problem statement's figure: "
            f"{bd.ORIGINAL_CORPUS_SIZE:,} x {bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE} = "
            f"84,000,000 tokens = 84 million; 84 x {bd.CURRENCY_SYMBOL}2 = "
            f"{bd.CURRENCY_SYMBOL}168.",
            icon=":material/check_circle:",
        )

st.markdown(
    f"""<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
<strong>The point worth taking away.</strong> Correcting a configuration error that costs
{(bd.setup('B').recall_at_10 - bd.setup('A').recall_at_10) / bd.setup('A').recall_at_10 * 100:.0f}%
of retrieval recall requires one batch embedding job costing
<strong>{bd.CURRENCY_SYMBOL}168</strong> at the quoted rate. No model is retrained, no
data is collected, no infrastructure changes. The engineering effort is adding two string
literals; the compute is a single pass over the corpus. Measured against the cost of
building the database in the first place, this is close to free — which is why reading
the model card before indexing 280,000 documents is worth the ten minutes it takes.
</div></div>""",
    unsafe_allow_html=True,
)

# ==========================================================================
# Sensitivity
# ==========================================================================

ui.section_label("Sensitivity")

sens_left, sens_right = st.columns(2, gap="medium")

with sens_left:
    sizes = [50_000, 100_000, 280_000, 500_000, 1_000_000, 5_000_000]
    costs = [
        cc.estimate_cost(size, int(avg_tokens), float(price)).total_cost for size in sizes
    ]
    fig = go.Figure()
    fig.add_scatter(
        x=sizes,
        y=costs,
        mode="lines+markers",
        line={"color": settings.Theme.BLUE, "width": 2},
        marker={"size": 8},
        hovertemplate="%{x:,} documents<br>"
        + bd.CURRENCY_SYMBOL
        + "%{y:,.2f}<extra></extra>",
    )
    fig.add_vline(
        x=bd.ORIGINAL_CORPUS_SIZE,
        line_dash="dot",
        line_color=settings.Theme.TEXT_MUTED,
        annotation_text="280,000",
        annotation_font_size=10,
    )
    fig.update_layout(
        **ui.plotly_layout(
            height=300,
            title="Cost against corpus size",
            xaxis={"title": {"text": "Documents"}, "type": "log", "gridcolor": "#EEF2F7"},
            yaxis={"title": {"text": f"Cost ({bd.CURRENCY_SYMBOL})"}, "type": "log",
                   "gridcolor": "#EEF2F7"},
            showlegend=False,
        )
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with sens_right:
    token_options = [150, 200, 250, 300, 400, 512]
    token_costs = [
        cc.estimate_cost(int(n_documents), t, float(price)).total_cost
        for t in token_options
    ]
    fig2 = go.Figure()
    fig2.add_bar(
        x=[str(t) for t in token_options],
        y=token_costs,
        marker_color=[
            settings.Theme.VIOLET if t == bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE
            else settings.Theme.BLUE
            for t in token_options
        ],
        text=[f"{bd.CURRENCY_SYMBOL}{c:,.0f}" for c in token_costs],
        textposition="outside",
    )
    fig2.update_layout(
        **ui.plotly_layout(
            height=300,
            title=f"Cost against tokens per document ({int(n_documents):,} documents)",
            xaxis={"title": {"text": "Average tokens per document"},
                   "gridcolor": "rgba(0,0,0,0)"},
            yaxis={"title": {"text": f"Cost ({bd.CURRENCY_SYMBOL})"},
                   "gridcolor": "#EEF2F7"},
            showlegend=False,
        )
    )
    st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
    st.caption(
        "The violet bar is the problem statement's 300-token assumption. Setup B without "
        "a title would sit slightly to its left."
    )

# ==========================================================================
# The local corpus — measured separately, never mixed with the figure above
# ==========================================================================

ui.section_label("This installation's own corpus — a separate, measured figure")

st.markdown(
    f"""<div class="as-card as-card-tight"
style="box-shadow:inset 3px 0 0 0 {settings.Theme.AMBER}">
<div style="font-size:0.845rem;color:#475569;line-height:1.65">
<strong>Everything above concerns the problem statement's corpus, not this one.</strong>
The {bd.CURRENCY_SYMBOL}168 answer to Task 127.2(b) belongs to a
{bd.ORIGINAL_CORPUS_SIZE:,}-document corpus at an assumed
{bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE} tokens each, and it is reported exactly as
specified. The figures below are a different thing: the
<strong>actual token count of the {len(corpus_spec.DOCUMENTS)} abstracts in this
installation</strong>, measured with <code>{settings.EMBEDDING_MODEL}</code>'s own
tokenizer rather than assumed. The two are never added together and neither is
derived from the other.
</div></div>""",
    unsafe_allow_html=True,
)

if st.button(
    "Measure this corpus with the embedding tokenizer",
    icon=":material/calculate:",
    key="measure_local_tokens",
):
    if app_cache.ensure_model_ready() is not None:
        with st.spinner(f"Tokenising {len(corpus_spec.DOCUMENTS)} abstracts..."):
            st.session_state["local_token_counts"] = app_cache.cached_corpus_token_counts(
                settings.EMBEDDING_MODEL
            )

counts = st.session_state.get("local_token_counts")
if not counts:
    st.caption(
        "Not measured yet. The count is taken from the real abstracts with the real "
        "tokenizer, which needs the embedding model loaded, so it runs on request "
        "rather than on every page view. Nothing is shown here until it has run."
    )
else:
    ui.provenance_note(
        "local",
        f"Measured with {counts['model']} over {counts['n_documents']} abstracts in the "
        "exact string each configuration embeds.",
    )

    local_rows = []
    for name, total in counts["tokens_by_setup"].items():
        hosted = cc.estimate_cost(1, total, float(price))
        local_rows.append(
            {
                "Setup": name,
                "Document format": rc.get_config(name).doc_prefix_display
                + (" + title" if rc.get_config(name).prepend_title else ""),
                "Tokens, measured": f"{total:,}",
                "Mean per abstract": f"{counts['mean_tokens_by_setup'][name]:.1f}",
                f"Hypothetical at {bd.CURRENCY_SYMBOL}{price:.2f}/M": (
                    hosted.formatted_cost(places=4)
                ),
            }
        )
    st.dataframe(pd.DataFrame(local_rows), hide_index=True, width="stretch")

    setup_d_tokens = counts["tokens_by_setup"]["D"]
    setup_b_tokens = counts["tokens_by_setup"]["B"]
    st.caption(
        f"The mean measured length of a with-title passage here is "
        f"{counts['mean_tokens_by_setup']['D']:.1f} tokens against the problem "
        f"statement's assumed {bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE}. The difference "
        "is a property of this corpus, not a correction to the problem statement: "
        "these are 100 abstracts of 150–300 words, not a sample of the 280,000. "
        f"Setup B, which embeds no title, measures {setup_b_tokens:,} tokens against "
        f"Setup D's {setup_d_tokens:,} — which is the with-title overhead the note on "
        "the 300-token assumption refers to, now measured instead of estimated."
    )

    st.markdown(
        f"""<div class="as-provenance-bar as-provenance-local">
{ui.badge("local")}
<div><strong>What this installation actually costs: nothing per token.</strong>
<code>{settings.EMBEDDING_MODEL}</code> is downloaded once and runs on this
machine, so the rightmost column above is a <em>hypothetical</em> — what this
corpus would cost if it were embedded by the hosted service the problem
statement prices. No request in this application is billed per token. The one
paid dependency is the optional Groq LLM used by the Research Copilot, which is
priced per token by its provider and is disabled unless an API key is
configured.</div></div>""",
        unsafe_allow_html=True,
    )
