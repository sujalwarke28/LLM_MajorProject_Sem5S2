"""Reusable Streamlit UI components and the application stylesheet.

Design direction: enterprise research platform. Dark navy sidebar, light
workspace, blue/violet accents, green for improvement, amber/red for
configuration faults. No decorative gradients or animation beyond subtle
state transitions.

The provenance badge helpers are load-bearing rather than cosmetic: the
project must never present benchmark figures supplied by Problem Statement
127 and figures measured on the local demonstration corpus as the same kind
of number. Every metric surface in the app is expected to carry one.
"""

from __future__ import annotations

import html
from typing import Iterable, Literal

import streamlit as st

from config.settings import ASSETS_DIR, Theme
from src import benchmark_data

Provenance = Literal["benchmark", "local", "assumption"]


# --------------------------------------------------------------------------
# Stylesheet
# --------------------------------------------------------------------------

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {{
    --navy: {Theme.NAVY};
    --navy-soft: {Theme.NAVY_SOFT};
    --surface: {Theme.SURFACE};
    --canvas: {Theme.CANVAS};
    --border: {Theme.BORDER};
    --text: {Theme.TEXT};
    --muted: {Theme.TEXT_MUTED};
    --blue: {Theme.BLUE};
    --violet: {Theme.VIOLET};
    --green: {Theme.GREEN};
    --amber: {Theme.AMBER};
    --red: {Theme.RED};
}}

html, body, [class*="st-"], .stApp {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}}

/* Streamlit's Material icons are <span>s carrying an st-emotion-cache-* class,
   so the broad selector above would otherwise replace their icon font with
   Inter and render the glyph names as literal text. Restore it explicitly. */
[data-testid="stIconMaterial"],
span[data-testid="stIconMaterial"] {{
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal !important;
    font-style: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap;
    direction: ltr;
    -webkit-font-feature-settings: 'liga';
    -webkit-font-smoothing: antialiased;
}}

.stApp {{ background: var(--canvas); }}

.block-container {{
    padding-top: 2.1rem;
    padding-bottom: 3.5rem;
    max-width: 1280px;
}}

/* ---------------- Sidebar ---------------- */

section[data-testid="stSidebar"] {{
    background: var(--navy);
    border-right: 1px solid #0b1220;
}}
section[data-testid="stSidebar"] * {{ color: #E2E8F0; }}

/* The brand wordmark is supplied through st.logo(), which Streamlit renders
   into stSidebarHeader above the navigation. */
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
    padding-bottom: 0.55rem;
    margin-bottom: 0.3rem;
    border-bottom: 1px solid rgba(255,255,255,0.09);
}}
section[data-testid="stSidebar"] [data-testid="stLogo"] {{
    height: 2.45rem;
    margin: 0.1rem 0 0 0.1rem;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
    padding-top: 0.25rem;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{ display: none; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {{
    border-radius: 7px;
    margin: 1px 6px;
    padding: 0.32rem 0.6rem;
    transition: background 120ms ease, color 120ms ease;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {{
    background: rgba(255,255,255,0.07);
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a span {{
    font-size: 0.875rem;
    font-weight: 500;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {{
    background: rgba(37,99,235,0.24);
    box-shadow: inset 2px 0 0 0 #60A5FA;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] span {{
    color: #FFFFFF;
    font-weight: 600;
}}
/* Section captions in the grouped navigation */
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] ul div span {{
    text-transform: uppercase;
    letter-spacing: 0.085em;
    font-size: 0.66rem !important;
    font-weight: 700 !important;
    color: #7C8CA6 !important;
}}

.as-brand {{
    padding: 0.2rem 0.75rem 0.85rem 0.75rem;
    margin-bottom: 0.35rem;
    border-bottom: 1px solid rgba(255,255,255,0.09);
}}
.as-brand-name {{
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: 0.015em;
    color: #FFFFFF;
    line-height: 1.25;
}}
.as-brand-sub {{
    font-size: 0.68rem;
    color: #8A9AB4;
    margin-top: 0.18rem;
    letter-spacing: 0.02em;
}}

/* ---------------- Typography ---------------- */

h1, h2, h3, h4 {{ color: var(--text); letter-spacing: -0.011em; }}
h1 {{ font-size: 1.72rem !important; font-weight: 700 !important; }}
h2 {{ font-size: 1.22rem !important; font-weight: 650 !important; margin-top: 1.5rem !important; }}
h3 {{ font-size: 1.02rem !important; font-weight: 600 !important; }}

code, pre, .as-mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}

/* ---------------- Page header ---------------- */

.as-page-head {{
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.9rem;
    margin-bottom: 1.4rem;
}}
.as-eyebrow {{
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--blue);
    margin-bottom: 0.3rem;
}}
.as-page-title {{
    font-size: 1.68rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.2;
    letter-spacing: -0.015em;
}}
.as-page-sub {{
    font-size: 0.925rem;
    color: var(--muted);
    margin-top: 0.4rem;
    line-height: 1.5;
    max-width: 78ch;
}}

/* ---------------- Cards ---------------- */

.as-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.05rem 1.15rem;
    margin-bottom: 0.85rem;
}}
.as-card-tight {{ padding: 0.8rem 0.95rem; }}

.as-metric {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
    height: 100%;
}}
.as-metric-label {{
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.3rem;
}}
.as-metric-value {{
    font-size: 1.52rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.12;
    letter-spacing: -0.02em;
}}
.as-metric-help {{
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 0.3rem;
    line-height: 1.4;
}}
.as-metric-accent-blue {{ box-shadow: inset 3px 0 0 0 var(--blue); }}
.as-metric-accent-violet {{ box-shadow: inset 3px 0 0 0 var(--violet); }}
.as-metric-accent-green {{ box-shadow: inset 3px 0 0 0 var(--green); }}
.as-metric-accent-amber {{ box-shadow: inset 3px 0 0 0 var(--amber); }}

/* ---------------- Provenance badges ---------------- */

.as-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.675rem;
    font-weight: 650;
    letter-spacing: 0.045em;
    text-transform: uppercase;
    padding: 0.19rem 0.5rem;
    border-radius: 5px;
    border: 1px solid transparent;
    white-space: nowrap;
}}
.as-badge-benchmark {{
    background: #EEF2FF;
    color: #3730A3;
    border-color: #C7D2FE;
}}
.as-badge-local {{
    background: #ECFDF5;
    color: #065F46;
    border-color: #A7F3D0;
}}
.as-badge-assumption {{
    background: #FFFBEB;
    color: #92400E;
    border-color: #FDE68A;
}}

.as-provenance-bar {{
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    border-radius: 8px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.9rem;
    font-size: 0.815rem;
    line-height: 1.5;
}}
.as-provenance-benchmark {{
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    color: #312E81;
}}
.as-provenance-local {{
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #064E3B;
}}
.as-provenance-assumption {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #78350F;
}}

/* ---------------- Status pills ---------------- */

.as-pill {{
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 650;
    padding: 0.17rem 0.52rem;
    border-radius: 999px;
    letter-spacing: 0.02em;
}}
.as-pill-good {{ background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }}
.as-pill-bad {{ background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }}
.as-pill-warn {{ background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }}
.as-pill-neutral {{ background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }}
.as-pill-best {{ background: #F5F3FF; color: #5B21B6; border: 1px solid #DDD6FE; }}

/* ---------------- Prefix / IO display ---------------- */

.as-io {{
    background: #0F172A;
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
    margin: 0.35rem 0 0.6rem 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.785rem;
    line-height: 1.6;
    color: #E2E8F0;
    overflow-x: auto;
    border: 1px solid #1E293B;
}}
.as-io-label {{
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    font-weight: 650;
    font-family: 'Inter', sans-serif;
}}
.as-io-prefix {{ color: #FBBF24; font-weight: 600; }}
.as-io-prefix-wrong {{ color: #F87171; font-weight: 600; text-decoration: underline wavy; }}
.as-io-title {{ color: #A78BFA; }}
.as-io-body {{ color: #CBD5E1; }}
.as-io-missing {{ color: #F87171; font-style: italic; }}

/* ---------------- Result cards ---------------- */

.as-result {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.7rem;
    transition: border-color 130ms ease, box-shadow 130ms ease;
}}
.as-result:hover {{
    border-color: #BFD3F5;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}}
.as-result-rank {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.4rem;
    height: 1.4rem;
    border-radius: 5px;
    background: #EFF6FF;
    color: #1D4ED8;
    font-size: 0.75rem;
    font-weight: 700;
    margin-right: 0.45rem;
}}
.as-result-title {{
    font-size: 0.97rem;
    font-weight: 620;
    color: var(--text);
    line-height: 1.35;
}}
.as-result-meta {{
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 0.28rem;
    display: flex;
    gap: 0.8rem;
    flex-wrap: wrap;
}}
.as-result-snippet {{
    font-size: 0.845rem;
    color: #475569;
    line-height: 1.55;
    margin-top: 0.5rem;
}}
.as-score {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--blue);
}}

/* ---------------- Section label ---------------- */

.as-section-label {{
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.4rem 0 0.55rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--border);
}}

/* ---------------- Synthetic notice ---------------- */

.as-synthetic {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 3px solid var(--amber);
    border-radius: 7px;
    padding: 0.6rem 0.8rem;
    font-size: 0.79rem;
    color: #78350F;
    line-height: 1.5;
    margin-bottom: 0.9rem;
}}

/* ---------------- Citations ---------------- */

.as-citation {{
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-left: 3px solid var(--violet);
    border-radius: 6px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.45rem;
    font-size: 0.805rem;
    line-height: 1.5;
}}
.as-citation-ref {{
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: var(--violet);
    font-size: 0.78rem;
}}
.as-citation-src {{
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 0.22rem;
}}

/* ---------------- Streamlit control polish ---------------- */

.stButton > button, .stFormSubmitButton > button {{
    border-radius: 7px;
    font-weight: 600;
    font-size: 0.875rem;
    border: 1px solid var(--border);
    transition: all 120ms ease;
}}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
    background: var(--blue);
    border-color: var(--blue);
}}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
    background: #1D4ED8;
    border-color: #1D4ED8;
}}

[data-testid="stMetricValue"] {{ font-size: 1.45rem; font-weight: 700; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 0.15rem; border-bottom: 1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{
    font-size: 0.875rem;
    font-weight: 550;
    padding: 0.45rem 0.85rem;
}}

[data-testid="stExpander"] details {{
    border: 1px solid var(--border);
    border-radius: 9px;
    background: var(--surface);
}}
[data-testid="stExpander"] summary {{ font-size: 0.885rem; font-weight: 580; }}

div[data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 8px; }}

hr {{ margin: 1.3rem 0; border-color: var(--border); }}

footer, #MainMenu {{ visibility: hidden; }}

/* ---------------- Text wrapping ----------------

   Nothing in the workspace may force the page to scroll sideways. Long
   unbroken tokens -- document ids, PDF file names, model names, prefixed
   embedding strings -- wrap mid-token rather than widening the column.

   The `pre`/`code` rules are deliberate belt-and-braces: if any markup ever
   reaches the browser as literal text again, it wraps inside the column
   instead of stretching the page. Dataframes and Plotly charts are left
   alone so they keep their own internal scrolling. */

[data-testid="stMarkdownContainer"],
.as-result, .as-result-snippet, .as-result-title, .as-result-meta,
.as-citation, .as-citation-src, .as-card, .as-io, .as-io-body,
.as-metric, .as-metric-value, .as-metric-help {{
    overflow-wrap: anywhere;
    word-break: break-word;
}}

[data-testid="stMarkdownContainer"] pre,
[data-testid="stMarkdownContainer"] code {{
    white-space: pre-wrap !important;
    overflow-wrap: anywhere;
    word-break: break-word;
    max-width: 100%;
}}

[data-testid="stMarkdownContainer"] pre {{
    overflow-x: hidden !important;
}}
</style>
"""


def inject_css() -> None:
    """Apply the stylesheet. Safe to call once per page render."""
    st.markdown(_CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Brand wordmark, rendered into the sidebar header above the navigation.

    Uses st.logo() rather than sidebar markdown because Streamlit places
    sidebar user content *below* the navigation, which would put the brand
    under the page list.
    """
    logo = ASSETS_DIR / "logo.svg"
    if logo.exists():
        st.logo(str(logo), size="large", link=None)


# --------------------------------------------------------------------------
# Headers
# --------------------------------------------------------------------------


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    eb = f'<div class="as-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    sub = f'<div class="as-page-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="as-page-head">{eb}'
        f'<div class="as-page-title">{html.escape(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(
        f'<div class="as-section-label">{html.escape(text)}</div>', unsafe_allow_html=True
    )


# --------------------------------------------------------------------------
# Provenance — the project's central honesty mechanism
# --------------------------------------------------------------------------

_BADGE_TEXT = {
    "benchmark": "Original benchmark",
    "local": "Local demo corpus",
    "assumption": "Stated assumption",
}

_PROVENANCE_DEFAULT_NOTE = {
    "benchmark": (
        "These figures were supplied by Problem Statement 127. They describe experiments "
        f"on {benchmark_data.ORIGINAL_CORPUS_SIZE:,} abstracts with "
        f"{benchmark_data.ORIGINAL_BENCHMARK_QUERIES} benchmark queries. That corpus and its "
        "vectors are not available to this application, so these values are displayed as "
        "given and are never recomputed here."
    ),
    "local": (
        "These figures were measured by this application on its own 100-document synthetic "
        "demonstration corpus, using hand-authored relevance labels. They illustrate the "
        "same mechanisms at small scale and do not reproduce the original benchmark."
    ),
    "assumption": (
        "This value is an estimation assumption supplied by the problem statement rather "
        "than a measurement."
    ),
}


def badge(kind: Provenance) -> str:
    """Inline provenance badge markup."""
    return (
        f'<span class="as-badge as-badge-{kind}">{_BADGE_TEXT[kind]}</span>'
    )


def provenance_note(kind: Provenance, extra: str = "") -> None:
    """Full-width provenance banner. Use above any table or chart of metrics."""
    text = _PROVENANCE_DEFAULT_NOTE[kind]
    if extra:
        text = f"{text} {extra}"
    st.markdown(
        f'<div class="as-provenance-bar as-provenance-{kind}">'
        f"{badge(kind)}<div>{html.escape(text)}</div></div>",
        unsafe_allow_html=True,
    )


def synthetic_notice(extra: str = "") -> None:
    msg = (
        "The documents in this corpus are synthetic. They were generated programmatically "
        "to exercise the retrieval pipeline and are not published research. No real "
        "authors, journals or DOIs are associated with them, and their numeric content is "
        "illustrative. They must not be cited as scientific evidence."
    )
    if extra:
        msg = f"{msg} {extra}"
    st.markdown(
        f'<div class="as-synthetic"><strong>Synthetic demonstration corpus.</strong> '
        f"{html.escape(msg)}</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def metric_card(
    label: str,
    value: str,
    help_text: str = "",
    accent: str = "blue",
    badge_kind: Provenance | None = None,
) -> None:
    bd = f"<div style='margin-top:0.45rem'>{badge(badge_kind)}</div>" if badge_kind else ""
    helper = (
        f'<div class="as-metric-help">{html.escape(help_text)}</div>' if help_text else ""
    )
    st.markdown(
        f'<div class="as-metric as-metric-accent-{accent}">'
        f'<div class="as-metric-label">{html.escape(label)}</div>'
        f'<div class="as-metric-value">{html.escape(value)}</div>'
        f"{helper}{bd}</div>",
        unsafe_allow_html=True,
    )


def pill(text: str, kind: str = "neutral") -> str:
    return f'<span class="as-pill as-pill-{kind}">{html.escape(text)}</span>'


def correctness_pill(correctness: str) -> str:
    mapping = {
        "incorrect": ("Misconfigured", "bad"),
        "correct": ("Model-card correct", "good"),
        "best": ("Best configuration", "best"),
    }
    text, kind = mapping.get(correctness, (correctness.title(), "neutral"))
    return pill(text, kind)


# --------------------------------------------------------------------------
# Embedding input display
# --------------------------------------------------------------------------


def io_block(
    label: str,
    prefix: str,
    body: str,
    *,
    title: str | None = None,
    prefix_is_wrong: bool = False,
    truncate: int = 180,
) -> None:
    """Render the exact string handed to the embedding model.

    Shows the prefix distinctly from the body so a missing or wrong prefix is
    visible at a glance rather than buried in a string.
    """
    body_text = body.strip()
    if len(body_text) > truncate:
        body_text = body_text[:truncate].rstrip() + "..."

    if prefix:
        cls = "as-io-prefix-wrong" if prefix_is_wrong else "as-io-prefix"
        prefix_html = f'<span class="{cls}">{html.escape(prefix)}</span>'
    else:
        prefix_html = '<span class="as-io-missing">[no prefix]</span>'

    title_html = (
        f'<span class="as-io-title">{html.escape(title.strip())}. </span>' if title else ""
    )

    st.markdown(
        f'<div class="as-io-label">{html.escape(label)}</div>'
        f'<div class="as-io">{prefix_html}{title_html}'
        f'<span class="as-io-body">{html.escape(body_text)}</span></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------


def card(body_html: str, tight: bool = False) -> None:
    cls = "as-card as-card-tight" if tight else "as-card"
    st.markdown(f'<div class="{cls}">{body_html}</div>', unsafe_allow_html=True)


def bullet_list(items: Iterable[str]) -> str:
    lis = "".join(f"<li>{html.escape(i)}</li>" for i in items)
    return f'<ul style="margin:0.3rem 0 0 1.05rem;padding:0;font-size:0.865rem;line-height:1.62;color:#475569">{lis}</ul>'


def plotly_layout(height: int = 340, **overrides) -> dict:
    """Shared Plotly layout so every chart in the app reads as one system."""
    layout = {
        "height": height,
        "margin": {"l": 56, "r": 22, "t": 42, "b": 48},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": Theme.PLOT_FONT, "size": 12, "color": Theme.TEXT},
        "title": {"font": {"size": 13.5, "color": Theme.TEXT}, "x": 0, "xanchor": "left"},
        "xaxis": {
            "gridcolor": "#EEF2F7",
            "linecolor": Theme.BORDER,
            "zerolinecolor": "#EEF2F7",
            "title": {"font": {"size": 11.5, "color": Theme.TEXT_MUTED}},
            "tickfont": {"size": 11},
        },
        "yaxis": {
            "gridcolor": "#EEF2F7",
            "linecolor": Theme.BORDER,
            "zerolinecolor": "#EEF2F7",
            "title": {"font": {"size": 11.5, "color": Theme.TEXT_MUTED}},
            "tickfont": {"size": 11},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.015,
            "x": 0,
            "font": {"size": 11.5},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "hoverlabel": {"font": {"family": Theme.PLOT_FONT, "size": 12}},
    }
    layout.update(overrides)
    return layout


SETUP_COLOURS: dict[str, str] = {
    "A": Theme.RED,
    "B": Theme.BLUE,
    "C": Theme.AMBER,
    "D": Theme.VIOLET,
}
