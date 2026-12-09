"""AgriSearch Intelligence — application entry point.

Run with:
    streamlit run app.py

This module owns only global concerns: page configuration, the stylesheet,
the grouped navigation, and the sidebar status footer. All page content lives
under ``pages/`` and all logic under ``src/``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from src import ui  # noqa: E402

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s",
        handlers=[
            logging.FileHandler(settings.LOG_DIR / "agrisearch.log", encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ],
    )

logger = logging.getLogger("agrisearch")

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------

st.set_page_config(
    page_title=settings.APP_NAME,
    page_icon="assets/favicon.png" if (settings.ASSETS_DIR / "favicon.png").exists() else ":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.inject_css()

# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------

PAGES = {
    "DISCOVER": [
        st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/2_Research_Search.py", title="Research Search", icon=":material/search:"),
        st.Page("pages/3_Research_Copilot.py", title="Research Copilot", icon=":material/forum:"),
        st.Page("pages/9_Knowledge_Base.py", title="Knowledge Base", icon=":material/folder_open:"),
    ],
    "RETRIEVAL INTELLIGENCE": [
        st.Page("pages/4_Experiment_Lab.py", title="Experiment Lab", icon=":material/science:"),
        st.Page("pages/7_Model_Configuration.py", title="Model Configuration", icon=":material/tune:"),
    ],
    "ANALYTICS": [
        st.Page("pages/5_Length_Bias_Analysis.py", title="Length Bias Analysis", icon=":material/straighten:"),
        st.Page("pages/6_Cost_Calculator.py", title="Cost Calculator", icon=":material/calculate:"),
    ],
    "DEPLOYMENT": [
        st.Page("pages/8_Adoption_Checklist.py", title="Adoption Checklist", icon=":material/checklist:"),
    ],
    "INFORMATION": [
        st.Page("pages/10_About_Project.py", title="About Project", icon=":material/info:"),
    ],
}

ui.sidebar_brand()

page = st.navigation(PAGES, position="sidebar")

# --------------------------------------------------------------------------
# Sidebar status footer
# --------------------------------------------------------------------------


def _sidebar_status() -> None:
    from src import retrieval_config

    llm = settings.llm_settings()

    with st.sidebar:
        st.markdown(
            '<div style="margin-top:0.9rem;padding-top:0.7rem;'
            'border-top:1px solid rgba(255,255,255,0.09)"></div>',
            unsafe_allow_html=True,
        )

        rows: list[tuple[str, str, str]] = []

        model_short = settings.EMBEDDING_MODEL.split("/")[-1]
        prefix_ok = retrieval_config.is_prefix_aware_model()
        rows.append(
            (
                "Embedding model",
                model_short,
                "#34D399" if prefix_ok else "#FBBF24",
            )
        )
        rows.append(
            (
                "Prefix support",
                "query:/passage: native" if prefix_ok else "not prefix-aware",
                "#34D399" if prefix_ok else "#FBBF24",
            )
        )
        rows.append(
            (
                "LLM provider",
                f"{llm.provider}" if llm.configured else "not configured",
                "#34D399" if llm.configured else "#FB923C",
            )
        )

        body = "".join(
            f'<div style="display:flex;justify-content:space-between;gap:0.5rem;'
            f'font-size:0.705rem;padding:0.17rem 0;line-height:1.35">'
            f'<span style="color:#7C8CA6">{label}</span>'
            f'<span style="color:{colour};font-weight:600;text-align:right">{value}</span>'
            f"</div>"
            for label, value, colour in rows
        )

        st.markdown(
            f'<div style="padding:0 0.75rem">'
            f'<div style="font-size:0.63rem;font-weight:700;letter-spacing:0.09em;'
            f'text-transform:uppercase;color:#64748B;margin-bottom:0.3rem">System status</div>'
            f"{body}</div>",
            unsafe_allow_html=True,
        )

        if not llm.configured:
            st.markdown(
                '<div style="margin:0.55rem 0.75rem 0;padding:0.45rem 0.55rem;'
                'background:rgba(251,146,60,0.12);border:1px solid rgba(251,146,60,0.3);'
                'border-radius:6px;font-size:0.68rem;color:#FDBA74;line-height:1.45">'
                "Research Copilot runs in evidence-only mode. See SETUP.md to enable "
                "generated answers.</div>",
                unsafe_allow_html=True,
            )


_sidebar_status()

page.run()
