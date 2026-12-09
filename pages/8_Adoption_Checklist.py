"""Adoption Checklist — Task 127.4.

The problem statement names five criteria for adopting an embedding model.
This page implements those five, plus training domain as a sixth, and marks
which are the task's own requirements.
"""

from __future__ import annotations

import html
import json

import streamlit as st

from config import settings
from src import benchmark_data as bd, ui

ui.page_header(
    "Adoption Checklist",
    "A disciplined checklist for adopting any embedding model. Each item names what to "
    "look for, what goes wrong when it is skipped, and how it applies to this project.",
    eyebrow="Deployment",
)

# --------------------------------------------------------------------------
# Checklist definition
# --------------------------------------------------------------------------

CHECKLIST: list[dict] = [
    {
        "key": "prefixes",
        "title": "Required prefixes or instructions",
        "required_by_task": True,
        "question": "Does the model expect a prefix or instruction on each input, and are they different for queries and documents?",
        "why": (
            "Models trained with role markers condition their encoding on them. Omitting "
            "a required prefix, or using the wrong one, puts the input outside the "
            "distribution the model was trained on and misaligns the query and document "
            "vector spaces."
        ),
        "how": [
            "Read the model card before indexing anything, not after.",
            "Note whether query and document prefixes differ — that is the asymmetric case.",
            "Check whether the prefix includes a trailing space; 'query: ' and 'query:' are different inputs.",
            "If the model takes natural-language instructions instead, record the exact wording used.",
            "Verify that the indexing code and the search code apply the same convention.",
        ],
        "failure": (
            f"This is the defect in Problem Statement 127. Recall@10 "
            f"{bd.setup('A').recall_at_10:.2f} instead of {bd.setup('B').recall_at_10:.2f} — "
            f"a {((bd.setup('B').recall_at_10 - bd.setup('A').recall_at_10) / bd.setup('A').recall_at_10 * 100):.2f}% "
            "shortfall, from two missing string literals."
        ),
        "project": (
            f"This installation uses {settings.EMBEDDING_MODEL}, whose card mandates "
            '"query: " and "passage: ". Both are applied in src/retrieval_config.py, and '
            "the application warns on screen if the configured model is not prefix-aware."
        ),
    },
    {
        "key": "length",
        "title": "Maximum input length and truncation",
        "required_by_task": True,
        "question": "What is the model's maximum sequence length, and what happens to input beyond it?",
        "why": (
            "Tokenizers truncate silently. No error is raised and the resulting vector "
            "looks valid, so a document can lose its final sentences without anyone "
            "noticing until retrieval quality is unexplainably poor."
        ),
        "how": [
            "Find the maximum sequence length in tokens, not words or characters.",
            "Measure your own documents with the model's own tokenizer, not an estimate.",
            "Remember that the prefix consumes part of the same budget.",
            "Decide a policy for over-length documents: chunk, summarise, or truncate deliberately.",
            "Log or flag truncation rather than letting it pass silently.",
        ],
        "failure": (
            "Long documents are indexed with their endings missing. Retrieval for topics "
            "discussed late in a document fails for no visible reason."
        ),
        "project": (
            f"The model accepts {settings.EMBEDDING_MAX_TOKENS} tokens. The benchmark's "
            f"abstracts average {bd.AVG_TOKENS_PER_ABSTRACT_WITH_TITLE} tokens with the "
            "title and fit comfortably. Full documents are chunked before embedding, and "
            "the Model Configuration page provides a truncation checker."
        ),
    },
    {
        "key": "normalisation",
        "title": "Whether vectors must be normalised",
        "required_by_task": True,
        "question": "Does the model expect L2-normalised vectors, and does your store normalise them?",
        "why": (
            "Normalisation decides whether magnitude participates in scoring. Mismatches "
            "between how vectors are stored and how the model was trained produce "
            "rankings that are subtly wrong rather than obviously broken."
        ),
        "how": [
            "Check whether the model card specifies normalised embeddings.",
            "Normalise at indexing time, not at query time only — both sides must match.",
            "Verify the stored vectors actually have unit norm; do not assume the library did it.",
            "Remember that for unit vectors, cosine and dot product are identical.",
        ],
        "failure": (
            "With unnormalised vectors and a dot-product search, magnitude can scale with "
            "document length, so longer documents score higher arithmetically — a length "
            "bias created entirely by configuration."
        ),
        "project": (
            "Every vector is L2 normalised at generation time in src/embedding_engine.py, "
            "and src/embedding_engine.is_normalised() verifies it. This is why the length "
            "bias in Table 127.2 cannot be a magnitude artefact."
        ),
    },
    {
        "key": "similarity",
        "title": "The similarity measure the model was trained with",
        "required_by_task": True,
        "question": "Was the model trained against cosine, dot product, or Euclidean distance?",
        "why": (
            "Scoring with a different function than the model was trained against changes "
            "which documents rank highest. The search still returns results, so the "
            "mistake is easy to miss."
        ),
        "how": [
            "Find the training objective's similarity function on the model card.",
            "Configure the vector store's distance metric to match.",
            "Confirm what the store returns — distance or similarity — and convert consistently.",
            "If vectors are normalised, cosine and dot product agree, which removes most of the risk.",
        ],
        "failure": (
            "Rankings are quietly wrong. Metrics drop by an amount that looks like a "
            "model-quality problem and sends you looking for a better model instead of a "
            "configuration error."
        ),
        "project": (
            "E5 is trained for cosine similarity. ChromaDB collections are created with "
            'hnsw:space="cosine" in src/vector_store.py, and distance is converted to '
            "similarity in exactly one place so no caller can get it wrong."
        ),
    },
    {
        "key": "domain",
        "title": "Training domain and vocabulary",
        "required_by_task": False,
        "question": "What data was the model trained on, and how far is your domain from it?",
        "why": (
            "A model trained on general web text may handle specialised terminology "
            "poorly. Agricultural vocabulary — cultivar names, soil chemistry, "
            "agronomic abbreviations — may be rare or absent in its training data."
        ),
        "how": [
            "Read what corpora the model was trained on.",
            "Check whether a domain-adapted variant exists.",
            "Test with real domain queries containing specialist terms, not generic ones.",
            "Watch for terms that are tokenised into fragments; these often retrieve poorly.",
        ],
        "failure": (
            "Retrieval looks acceptable on general queries and fails on the specialist "
            "ones that actually matter to users."
        ),
        "project": (
            "E5 is trained on general text pairs, not agricultural literature. It performs "
            "adequately on this corpus, but that is a reason to test on real queries "
            "before deployment rather than a guarantee."
        ),
        "note": "Not one of the five criteria named by Task 127.4; included as good practice.",
    },
    {
        "key": "domain_test",
        "title": "A domain test before going live",
        "required_by_task": True,
        "question": "Have you measured retrieval quality on your own labelled queries before deploying?",
        "why": (
            "Published benchmark scores describe the benchmark's corpus, not yours. The "
            "only evidence that a configuration works for your data is a measurement on "
            "your data — and without relevance labels, no such measurement is possible."
        ),
        "how": [
            "Build a labelled query set that reflects real user behaviour, including query length.",
            "Include queries whose correct answer is a short document, to expose length bias.",
            "Measure both Recall@K and nDCG@K — they answer different questions.",
            "Compare configurations, not just models; the input format is a variable too.",
            "Re-measure after any change to prefixes, chunking or the model itself.",
        ],
        "failure": (
            "A misconfiguration ships and is discovered only through user complaints, "
            "after 280,000 documents have been indexed the wrong way."
        ),
        "project": (
            "46 hand-authored queries with graded relevance labels live in "
            "data/_corpus/relevance_judgements.json, and the Experiment Lab evaluates "
            "every configuration against them. The results are reported honestly, "
            "including the finding that this corpus is too small and too topically "
            "separated to discriminate between configurations on ranking metrics."
        ),
    },
]

STATE_KEY = "checklist_state"
if STATE_KEY not in st.session_state:
    st.session_state[STATE_KEY] = {item["key"]: False for item in CHECKLIST}

state: dict[str, bool] = st.session_state[STATE_KEY]

# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------

verified = sum(1 for item in CHECKLIST if state.get(item["key"]))
total = len(CHECKLIST)
required_total = sum(1 for item in CHECKLIST if item["required_by_task"])
required_done = sum(
    1 for item in CHECKLIST if item["required_by_task"] and state.get(item["key"])
)

head_left, head_right = st.columns([2.4, 1], gap="medium")

with head_left:
    st.progress(verified / total, text=f"{verified} of {total} items verified")
    st.caption(
        f"Task 127.4 names {required_total} criteria — {required_done} of those "
        f"{required_total} are marked verified."
    )

with head_right:
    control_a, control_b = st.columns(2)
    with control_a:
        if st.button("Mark all", width="stretch"):
            for item in CHECKLIST:
                state[item["key"]] = True
            st.rerun()
    with control_b:
        if st.button("Reset", width="stretch"):
            for item in CHECKLIST:
                state[item["key"]] = False
            st.rerun()

if verified == total:
    st.success(
        "Every item is marked verified. The checklist records a deliberate decision on "
        "each property rather than an assumption about it.",
        icon=":material/verified:",
    )

st.markdown("")

# --------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------

for index, item in enumerate(CHECKLIST, start=1):
    is_done = state.get(item["key"], False)
    tag = (
        ui.pill("Task 127.4", "best")
        if item["required_by_task"]
        else ui.pill("Good practice", "neutral")
    )
    status = ui.pill("Verified", "good") if is_done else ui.pill("Not verified", "warn")

    with st.expander(f"{index}. {item['title']}", expanded=not is_done and index == 1):
        st.markdown(
            f"""<div style="display:flex;gap:0.5rem;align-items:center;flex-wrap:wrap;
margin-bottom:0.6rem">{tag}{status}</div>
<div style="font-size:0.9rem;font-weight:600;color:#1E293B;margin-bottom:0.5rem">
{html.escape(item['question'])}</div>""",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""<div style="font-size:0.855rem;color:#475569;line-height:1.62;
margin-bottom:0.7rem"><strong>Why it matters.</strong>
{html.escape(item['why'])}</div>""",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.07em;'
            'text-transform:uppercase;color:#64748B;margin-bottom:0.25rem">'
            "What to check</div>",
            unsafe_allow_html=True,
        )
        st.markdown(ui.bullet_list(item["how"]), unsafe_allow_html=True)

        st.markdown(
            f"""<div class="as-card as-card-tight" style="margin-top:0.7rem;
box-shadow:inset 3px 0 0 0 {settings.Theme.RED}">
<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.07em;
text-transform:uppercase;color:{settings.Theme.RED};margin-bottom:0.25rem">
What goes wrong if skipped</div>
<div style="font-size:0.84rem;color:#475569;line-height:1.58">
{html.escape(item['failure'])}</div></div>""",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""<div class="as-card as-card-tight" style="margin-top:0.5rem;
box-shadow:inset 3px 0 0 0 {settings.Theme.GREEN}">
<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.07em;
text-transform:uppercase;color:{settings.Theme.GREEN};margin-bottom:0.25rem">
How this project handles it</div>
<div style="font-size:0.84rem;color:#475569;line-height:1.58">
{html.escape(item['project'])}</div></div>""",
            unsafe_allow_html=True,
        )

        if item.get("note"):
            st.caption(item["note"])

        st.markdown("")
        checked = st.checkbox(
            "Mark this item as verified",
            value=is_done,
            key=f"chk_{item['key']}",
        )
        if checked != is_done:
            state[item["key"]] = checked
            st.rerun()

# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

ui.section_label("Export")

export = {
    "checklist": "Embedding model adoption checklist (Problem Statement 127, Task 127.4)",
    "embedding_model": settings.EMBEDDING_MODEL,
    "items_total": total,
    "items_verified": verified,
    "task_required_total": required_total,
    "task_required_verified": required_done,
    "items": [
        {
            "title": item["title"],
            "required_by_task_127_4": item["required_by_task"],
            "verified": state.get(item["key"], False),
        }
        for item in CHECKLIST
    ],
}

st.download_button(
    "Download checklist as JSON",
    data=json.dumps(export, indent=2),
    file_name="embedding_adoption_checklist.json",
    mime="application/json",
    icon=":material/download:",
)

st.caption(
    "Checklist state is held in the session and resets when the application restarts. "
    "Download the JSON to keep a record alongside a deployment."
)
