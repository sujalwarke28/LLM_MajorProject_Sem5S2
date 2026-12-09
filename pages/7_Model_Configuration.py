"""Model Configuration — Task 127.1.

(a) symmetric versus asymmetric search
(b) why models are trained with different prefixes, and what breaks without them

Also covers the remaining model properties that determine whether an embedding
model is being used correctly: maximum input length, truncation, vector
normalisation and the similarity measure.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from src import app_cache, benchmark_data as bd, retrieval_config, ui

ui.page_header(
    "Model Configuration",
    "What asymmetric search is, why some embedding models require prefixes, and the "
    "model properties that determine whether you are using one correctly.",
    eyebrow="Retrieval Intelligence",
)

tab_sym, tab_prefix, tab_props, tab_live = st.tabs(
    ["Symmetric vs asymmetric", "Prefixes", "Length, normalisation, similarity", "This model"]
)

# ==========================================================================
# TAB 1 — Task 127.1(a)
# ==========================================================================

with tab_sym:
    ui.section_label("Task 127.1(a) — symmetric and asymmetric search")

    sym_col, asym_col = st.columns(2, gap="medium")

    with sym_col:
        st.markdown(
            f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.BLUE};height:100%">
<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;
text-transform:uppercase;color:{settings.Theme.BLUE}">Symmetric search</div>
<div style="font-size:1.05rem;font-weight:650;margin:0.3rem 0 0.5rem">
Both sides are the same kind of text</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
Query and document are comparable in length, vocabulary and structure. The
task is "find text similar to this text".
<br><br>
<strong>Examples.</strong> Duplicate question detection on a forum. Finding
near-identical support tickets. Clustering paragraphs by topic. Plagiarism
detection.
<br><br>
<strong>What the model must learn.</strong> A single notion of similarity,
applied the same way to both inputs. The relationship is interchangeable: if
A matches B, then B matches A equally well.
<br><br>
<strong>Consequence.</strong> One encoding behaviour suffices. No role
marking is needed, because there are no distinct roles.
</div></div>""",
            unsafe_allow_html=True,
        )

    with asym_col:
        st.markdown(
            f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {settings.Theme.VIOLET};height:100%">
<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;
text-transform:uppercase;color:{settings.Theme.VIOLET}">Asymmetric search</div>
<div style="font-size:1.05rem;font-weight:650;margin:0.3rem 0 0.5rem">
A short question against a long passage</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
Query and document differ fundamentally. The task is "find the passage that
<em>answers</em> this question" — not "find the passage that resembles it".
<br><br>
<strong>Examples.</strong> This problem exactly: a 3-6 word query such as
<em>"{html.escape(bd.EXAMPLE_QUERY)}"</em> against a 150-300 word abstract.
Also web search, documentation search, and the retrieval step of any RAG
system.
<br><br>
<strong>What the model must learn.</strong> To place a short question near a
long passage that answers it, even though the two share little surface text.
The relationship is directional: the abstract answers the query, but the
query does not answer the abstract.
<br><br>
<strong>Consequence.</strong> The model needs to know which role each input
is playing. That is what the prefixes are for.
</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
<strong>Why the distinction decides the outcome here.</strong> A symmetric model asked
to match <em>"{html.escape(bd.EXAMPLE_QUERY)}"</em> against a 282-word abstract sees two
texts that look nothing alike: different length, different vocabulary density, different
grammatical form. Judged on resemblance, they are far apart — and the abstract that
actually answers the query may resemble it no more than one that does not.
<br><br>
An asymmetric model is trained specifically to bridge that gap. It learns from
question-passage pairs that a short query and the long passage answering it belong near
each other, <em>despite</em> their surface dissimilarity. The prefixes are how it is told
which input is which, so it can apply the right half of what it learned.
</div></div>""",
        unsafe_allow_html=True,
    )

    st.dataframe(
        pd.DataFrame(
            [
                {"Property": "Query length", "Symmetric": "similar to document",
                 "Asymmetric": "much shorter (3-6 words here)"},
                {"Property": "Relationship", "Symmetric": "resemblance",
                 "Asymmetric": "the document answers the query"},
                {"Property": "Direction", "Symmetric": "interchangeable",
                 "Asymmetric": "directional"},
                {"Property": "Training data", "Symmetric": "paraphrase / duplicate pairs",
                 "Asymmetric": "question-passage pairs"},
                {"Property": "Role marking", "Symmetric": "not needed",
                 "Asymmetric": "required by some models (prefixes)"},
                {"Property": "This problem", "Symmetric": "no",
                 "Asymmetric": "yes — short queries, long abstracts"},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

# ==========================================================================
# TAB 2 — Task 127.1(b)
# ==========================================================================

with tab_prefix:
    ui.section_label("Task 127.1(b) — why prefixes exist, and what happens without them")

    st.markdown(
        """<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
<strong>Why a model is trained with prefixes.</strong> A bi-encoder uses one set of
weights for both sides — it is a single model, not two. But asymmetric retrieval requires
it to behave differently depending on which role the input is playing: compactly encoding
an information need, or encoding the content that satisfies one.
<br><br>
Prefixes resolve that conflict cheaply. During contrastive training, every query is
presented as <code>"query: ..."</code> and every passage as <code>"passage: ..."</code>.
The model learns to condition its encoding on that leading token — effectively learning
two behaviours inside one set of weights, selected by the prefix. The prefix is not
decoration or a hint; it is a <strong>switch the model was trained to read</strong>.
</div></div>""",
        unsafe_allow_html=True,
    )

    ui.section_label("Correct and incorrect configuration")

    good_col, bad_col = st.columns(2, gap="medium")

    with good_col:
        st.markdown(
            f'<div style="font-size:0.82rem;font-weight:700;color:{settings.Theme.GREEN};'
            'margin-bottom:0.3rem">CORRECT</div>',
            unsafe_allow_html=True,
        )
        ui.io_block("Query", "query: ", "User question")
        ui.io_block("Document", "passage: ", "Research abstract")
        st.caption("Each side is marked as what it is. This is Setup B, and Setup D adds the title.")

    with bad_col:
        st.markdown(
            f'<div style="font-size:0.82rem;font-weight:700;color:{settings.Theme.RED};'
            'margin-bottom:0.3rem">INCORRECT</div>',
            unsafe_allow_html=True,
        )
        ui.io_block("Query", "passage: ", "User question", prefix_is_wrong=True)
        ui.io_block("Document", "passage: ", "Research abstract")
        st.caption("Setup C. The question is labelled a passage, so the query side is still wrong.")

    ui.section_label("Consequences of incorrect configuration")

    consequences = [
        (
            "Missing prefixes (Setup A)",
            "Neither side carries the switch the model learned to read. Both are encoded "
            "in a default mode the model never saw during training, so the query and "
            "document vector spaces are no longer properly aligned. Retrieval still "
            "works — topic information survives — but the fine ordering degrades.",
            f"Recall@10 {bd.setup('A').recall_at_10:.2f}, nDCG@10 {bd.setup('A').ndcg_at_10:.2f}",
            settings.Theme.RED,
        ),
        (
            "Wrong prefix on the query (Setup C)",
            "Worse in one specific way than having none: the model is actively told that "
            "a three-word question is a passage, so it encodes it as if it were document "
            "content. Documents are at least formatted correctly now, which is why C "
            "beats A — but the query side is still misdescribed.",
            f"Recall@10 {bd.setup('C').recall_at_10:.2f}, nDCG@10 {bd.setup('C').ndcg_at_10:.2f}",
            settings.Theme.AMBER,
        ),
        (
            "Correct prefixes (Setup B)",
            "The configuration the model card specifies. Query and passage vector spaces "
            "are aligned as trained, and the fine-grained ordering within the result set "
            "is restored — which is why nDCG gains more than recall.",
            f"Recall@10 {bd.setup('B').recall_at_10:.2f}, nDCG@10 {bd.setup('B').ndcg_at_10:.2f}",
            settings.Theme.BLUE,
        ),
        (
            "Correct prefixes plus title (Setup D)",
            "Setup B with a dense, query-like sentence added to every passage. Raises "
            "signal without adding meaningful length, so short abstracts benefit most.",
            f"Recall@10 {bd.setup('D').recall_at_10:.2f}, nDCG@10 {bd.setup('D').ndcg_at_10:.2f}",
            settings.Theme.GREEN,
        ),
    ]

    for title, body, metric, colour in consequences:
        st.markdown(
            f"""<div class="as-card" style="box-shadow:inset 3px 0 0 0 {colour}">
<div style="display:flex;justify-content:space-between;gap:1rem;
align-items:flex-start;flex-wrap:wrap">
<div style="font-size:0.95rem;font-weight:620">{html.escape(title)}</div>
<div style="font-family:'JetBrains Mono',monospace;font-size:0.76rem;
color:#64748B;white-space:nowrap">{html.escape(metric)}</div>
</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62;margin-top:0.4rem">
{html.escape(body)}</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """<div class="as-provenance-bar as-provenance-assumption">
<div><strong>Prefixes are not a universal convention.</strong> They are specific
to model families trained with them, such as E5 and some instruction-tuned
embedding models. Adding <code>"query: "</code> to a model that was never trained
on it does nothing useful and can hurt, because it is just two unexpected tokens
at the front of the input. Other families use entirely different mechanisms —
natural-language instruction prefixes, or separate query and document encoders.
The rule is to read the model card, not to apply this pattern everywhere.</div>
</div>""",
        unsafe_allow_html=True,
    )

# ==========================================================================
# TAB 3 — Other properties
# ==========================================================================

with tab_props:
    ui.section_label("Maximum input length and truncation")

    st.markdown(
        f"""<div class="as-card">
<div style="font-size:0.875rem;color:#334155;line-height:1.68">
Every embedding model has a maximum sequence length. Input beyond it is
<strong>silently discarded</strong> by the tokenizer — no exception is raised, no warning
is logged, and the resulting vector looks perfectly normal. It simply does not represent
the end of the document.
<br><br>
This model accepts <strong>{settings.EMBEDDING_MAX_TOKENS} tokens</strong>. The problem
statement's abstracts average {bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE} tokens with the
title, so they fit comfortably. Full papers would not, which is one reason this
application chunks documents before embedding.
<br><br>
<strong>The interaction with prefixes.</strong> A prefix consumes tokens from the same
budget. It is a small cost here, but on a model with a 128-token limit and a long
instruction prefix it is not negligible.
</div></div>""",
        unsafe_allow_html=True,
    )

    ui.section_label("Vector normalisation and the similarity measure")

    norm_col, sim_col = st.columns(2, gap="medium")

    with norm_col:
        st.markdown(
            """<div class="as-card" style="height:100%">
<div style="font-size:0.95rem;font-weight:620;margin-bottom:0.4rem">
Normalisation</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
L2 normalisation scales every vector to unit length, placing them all on the
unit sphere. Only direction then carries meaning; magnitude is discarded.
<br><br>
<strong>Why it matters for this problem.</strong> Without normalisation,
vector magnitude can vary with input length, and a dot-product search would
then reward longer documents <em>arithmetically</em>. Normalising removes
that failure mode entirely — which is why the length bias in Table 127.2
cannot be explained by magnitude, and must come from direction instead.
<br><br>
This application normalises every vector it stores.
</div></div>""",
            unsafe_allow_html=True,
        )

    with sim_col:
        st.markdown(
            """<div class="as-card" style="height:100%">
<div style="font-size:0.95rem;font-weight:620;margin-bottom:0.4rem">
Similarity measure</div>
<div style="font-size:0.855rem;color:#475569;line-height:1.62">
A model is trained against a specific similarity function, and scoring it
with a different one at search time changes which documents rank highest.
<br><br>
<strong>Cosine similarity</strong> measures the angle between vectors,
ignoring magnitude. <strong>Dot product</strong> includes magnitude.
<strong>Euclidean distance</strong> measures straight-line separation.
<br><br>
<strong>The useful identity:</strong> for unit-length vectors, cosine
similarity and dot product are <em>the same number</em>, and Euclidean
distance becomes a monotonic function of both — so they produce identical
rankings. Normalising therefore makes the choice far less dangerous. This
application normalises and searches with cosine, matching E5's training.
</div></div>""",
            unsafe_allow_html=True,
        )

    with st.expander("Interactive — how the prefix changes the embedded string"):
        demo_query = st.text_input("Query text", value=bd.EXAMPLE_QUERY, key="mc_q")
        demo_doc = st.text_input(
            "Document text", value="Salt tolerance in rice is a quantitative trait...", key="mc_d"
        )
        demo_title = st.text_input(
            "Document title", value="Development of Salt-Tolerant Rice Varieties", key="mc_t"
        )

        rows = []
        for cfg in retrieval_config.all_configs():
            rows.append(
                {
                    "Setup": cfg.setup,
                    "Query embedded as": cfg.format_query(demo_query),
                    "Document embedded as": cfg.format_document(demo_doc, demo_title)[:72] + "...",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Produced by `src/retrieval_config.py` — the same code the search pages use.")

# ==========================================================================
# TAB 4 — This model
# ==========================================================================

with tab_live:
    ui.section_label("The model this installation is configured with")

    info = app_cache.ensure_model_ready()
    if info is None:
        st.stop()

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        ui.metric_card("Model", str(info["name"]).split("/")[-1], str(info["name"]), accent="blue")
    with c2:
        ui.metric_card("Dimensions", str(info["dimension"]), "per vector", accent="blue")
    with c3:
        ui.metric_card("Max sequence", f"{info['max_seq_length']} tok",
                       "input beyond this is truncated", accent="amber")
    with c4:
        ui.metric_card(
            "Prefix aware", "Yes" if info["prefix_aware"] else "No",
            "query: / passage: are native" if info["prefix_aware"] else "prefixes are not trained",
            accent="green" if info["prefix_aware"] else "amber",
        )

    if info["limitation"]:
        st.warning(info["limitation"], icon=":material/warning:")
    else:
        st.success(
            "This model's card specifies the literal prefixes "
            '`"query: "` and `"passage: "`, which is what makes the A/B/C/D experiment on '
            "this installation a genuine test of the documented input format rather than "
            "an invented convention.",
            icon=":material/verified:",
        )

    st.dataframe(
        pd.DataFrame(
            [
                {"Property": "Embedding model", "Value": str(info["name"])},
                {"Property": "Vector dimensions", "Value": str(info["dimension"])},
                {"Property": "Maximum input tokens", "Value": str(info["max_seq_length"])},
                {"Property": "Vectors L2 normalised", "Value": "yes" if info["normalised"] else "no"},
                {"Property": "Similarity measure", "Value": str(info["similarity"])},
                {"Property": "ChromaDB space", "Value": "cosine"},
                {"Property": "Required query prefix", "Value": '"query: "'},
                {"Property": "Required passage prefix", "Value": '"passage: "'},
                {"Property": "Reranker", "Value": settings.RERANKER_MODEL},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Truncation check — would a document be cut off?"):
        sample = st.text_area(
            "Text to check",
            value="Paste a document here to see whether it fits within the model's input limit.",
            height=120,
            key="trunc_check",
        )
        if st.button("Check", key="trunc_check_btn"):
            from src import embedding_engine as ee

            report = ee.check_truncation(sample)
            if report.truncated:
                st.error(
                    f"{report.token_count} tokens against a limit of {report.max_tokens}. "
                    f"{report.lost_tokens} tokens would be silently discarded.",
                    icon=":material/content_cut:",
                )
            else:
                st.success(
                    f"{report.token_count} of {report.max_tokens} tokens — fits with "
                    f"{report.max_tokens - report.token_count} to spare.",
                    icon=":material/check_circle:",
                )
