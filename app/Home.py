"""Home page for the FairXAI Credit Risk Streamlit multi-page application."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
from ui import (
    apply_page_config,
    disclaimer_banner,
    load_csv,
    load_json,
    page_header,
    safe_page_link,
)

apply_page_config(
    title="Fair and Explainable AI for Financial Risk Management",
    icon="🏦",
)

page_header(
    title="Fair and Explainable AI for Financial Risk Management: SHAP, LIME and Counterfactual Analysis",
    subtitle=(
        "Unified evaluation framework extending Chang et al. (2025) across predictive performance, "
        "probability-space SHAP vs. LIME explanations, separated stability regimes, group fairness "
        "auditing, and constrained hypothetical profile edits."
    ),
    badge="Final-Year Project · Flowchart 2 Framework",
)

disclaimer_banner()

dataset_df = load_csv("01_dataset_summary.csv").iloc[0]
protocol = load_json("00_protocol.json")
summary = load_json("summary.json")
cf_summary = summary["counterfactuals"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Dataset Records", f"{int(dataset_df['rows']):,}", f"{int(dataset_df['features'])} features")
c2.metric("Default Rate", f"{dataset_df['default_rate']:.4f}", "UCI Taiwan (2005)")
c3.metric(
    "Stratified Split",
    "60 / 15 / 25",
    f"{int(dataset_df['train']):,} / {int(dataset_df['validation']):,} / {int(dataset_df['test']):,}",
)
c4.metric(
    "XGBoost Threshold",
    f"{protocol['xgboost_threshold']:.3f}",
    "Validation binary-F1 tuned",
)
c5.metric(
    "Repeated Splits",
    f"{len(protocol['seeds'])} seeds",
    f"CF success {cf_summary['with_valid_cf']}/{cf_summary['applicants']}",
)

st.subheader("Proposed Evaluation Framework (Flowchart 2)")
st.graphviz_chart(
    """
    digraph Flowchart2 {
        rankdir=LR;
        bgcolor="transparent";
        node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#CBD5E1", fillcolor="#F8FAFC"];
        edge [color="#64748B", penwidth=1.4];

        prep [label="1. Preprocessing\\nClean EDUCATION/MARRIAGE\\nStratified 60/15/25 × 5 seeds", fillcolor="#EFF6FF", color="#93C5FD"];
        models [label="2. Models & Calibration\\nLR, DT, RF, XGBoost\\nVal F1 threshold, ROC/PR-AUC, Brier", fillcolor="#EFF6FF", color="#93C5FD"];
        xai [label="3. SHAP vs. LIME\\nProbability TreeSHAP &\\nObservedNeighbourLime\\nAgreement, R², Faithfulness", fillcolor="#ECFDF5", color="#6EE7B7"];
        stab [label="4. Separated Stability\\nInput noise, Explainer seed,\\nBootstrap retrain, Model seed", fillcolor="#ECFDF5", color="#6EE7B7"];
        fair [label="5. Fairness & Attribution Audit\\nFavourable/Adverse rates,\\nCredit-limit proxy, SEX/AGE ablation", fillcolor="#FFFBEB", color="#FCD34D"];
        cf [label="6. Hypothetical Profile Edits\\nDiCE on BILL_AMT1, PAY_AMT1, PAY_1\\nStrict constraint audit & cost rank", fillcolor="#FEF2F2", color="#FCA5A5"];

        prep -> models -> xai -> stab -> fair -> cf;
    }
    """,
    width="stretch",
)

st.subheader("Application Pages")

col_a, col_b, col_c = st.columns(3)
with col_a:
    safe_page_link(
        "pages/1_Applicant_Assessment.py",
        "1 · Applicant Assessment",
        "Score an individual profile against the seed-42 XGBoost model, inspect probability-space SHAP and LIME explanations, local R², and agreement.",
        icon="🧾",
    )
    safe_page_link(
        "pages/4_Global_Explainability.py",
        "4 · Global Explainability",
        "Explore SHAP vs. LIME rankings, agreement distributions across 100 test cases, surrogate fidelity, background-replacement sensitivity, and runtimes.",
        icon="🔍",
    )

with col_b:
    safe_page_link(
        "pages/2_What_If_Counterfactuals.py",
        "2 · What-If Counterfactuals",
        "Generate constrained hypothetical profile edits (BILL_AMT1, PAY_AMT1, PAY_1) for flagged profiles and test manual feature sliders live.",
        icon="🔀",
    )
    safe_page_link(
        "pages/5_Explanation_Stability.py",
        "5 · Explanation Stability",
        "Compare SHAP and LIME across four separated stability experiments with 95% applicant-bootstrap confidence intervals and class-weight logs.",
        icon="📐",
    )

with col_c:
    safe_page_link(
        "pages/3_Model_Performance.py",
        "3 · Model Performance",
        "Review seed-42 and 5-seed mean ± SD metrics (including PR-AUC and Brier scores), calibration reliability curves, and base-paper protocol notes.",
        icon="📈",
    )
    safe_page_link(
        "pages/6_Fairness_Audit.py",
        "6 · Fairness Audit",
        "Inspect favourable and adverse selection rates, risk-conditional outcomes, matched-cohort attribution distributions, and SEX/AGE ablation.",
        icon="⚖️",
    )

with st.expander("Methodology & Interpretation Guardrails"):
    st.markdown(
        f"""
        - **Split & Thresholding:** `{protocol['split']}`; thresholds selected via `{protocol['threshold']}`.
        - **Model Default Scores:** `{protocol['probability']}`
        - **Attribution Baselines:** `{protocol['references']}`
        - **Fairness & Credit Limit Proxy:** `{protocol['fairness']}`
        - **Counterfactual Scope:** `{protocol['counterfactual']}`
        """
    )
