"""Shared UI helpers, styling, and cached result loaders for the FairXAI Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[0]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
PAGES_DIR = APP_DIR / "pages"

PALETTE = {
    "shap": "#1D4ED8",
    "lime": "#D97706",
    "favourable": "#0F766E",
    "adverse": "#DC2626",
    "neutral": "#475569",
    "accent": "#0284C7",
}


def apply_page_config(title: str, icon: str = "📊", layout: str = "wide") -> None:
    st.set_page_config(page_title=title, page_icon=icon, layout=layout)
    inject_css()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .fx-header {
            border-left: 4px solid #1D4ED8;
            padding: 0.4rem 0 0.4rem 1rem;
            margin-bottom: 1rem;
        }
        .fx-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #1D4ED8;
            background: #DBEAFE;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }
        .fx-card {
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 0.6rem;
            padding: 0.9rem 1rem;
            background: rgba(248, 250, 252, 0.55);
            margin-bottom: 0.75rem;
        }
        .fx-callout {
            border-left: 4px solid #D97706;
            background: rgba(254, 243, 199, 0.45);
            padding: 0.75rem 1rem;
            border-radius: 0.4rem;
            font-size: 0.92rem;
            margin: 0.5rem 0 1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    badge_html = f'<div class="fx-badge">{badge}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="fx-header">
            {badge_html}
            <h1 style="margin:0; font-size:1.75rem;">{title}</h1>
            <p style="margin:0.25rem 0 0 0; color:#475569; font-size:0.98rem;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def disclaimer_banner() -> None:
    st.markdown(
        """
        <div class="fx-callout">
        <strong>Research Prototype Notice:</strong> This application is an academic decision-support
        prototype trained on the 2005 UCI Taiwan credit-card default dataset, not an operational
        lending approval system. Outputs report weighted-model <em>model default scores</em> (not
        calibrated default probabilities), <code>LIMIT_BAL</code> is a lender-policy credit-limit
        proxy rather than measured income, and counterfactuals represent hypothetical profile edits
        under assumed constraints rather than verified future recourse.
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(filename: str) -> dict:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def render_figure(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: `figures/{filename}`")


def safe_page_link(page_rel_path: str, label: str, description: str, icon: str = "📄") -> None:
    target = APP_DIR / page_rel_path
    with st.container(border=True):
        st.markdown(f"**{icon} {label}**")
        st.caption(description)
        if target.exists():
            st.page_link(page_rel_path, label=f"Open {label}", icon=icon, width="stretch")
        else:
            st.caption("Page module not yet available in this workspace.")
