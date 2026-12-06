"""Page 5: Separated explanation stability experiments, applicant-level CIs, and retraining weights."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import altair as alt
import streamlit as st
from ui import (
    PALETTE,
    apply_page_config,
    disclaimer_banner,
    load_csv,
    load_json,
    page_header,
    render_figure,
)

apply_page_config("Explanation Stability · FairXAI", icon="📐")
page_header(
    "Explanation Stability Across Separated Perturbation & Retraining Regimes",
    "Identical 100 seed-42 test clients evaluated under input noise (fixed seed), explainer seeds, "
    "bootstrap retraining (with recomputed scale_pos_weight), and model seeds.",
    badge="Step 4 · Separated Stability",
)
disclaimer_banner()

stab = load_csv("04_explanation_stability.csv")
stab_app = load_csv("04_stability_by_applicant.csv")
weights = load_csv("04_retraining_class_weights.csv")
protocol = load_json("00_protocol.json")


def _val(exp: str, method: str, col: str) -> float:
    return float(stab.loc[(stab["experiment"] == exp) & (stab["method"] == method), col].iloc[0])


c1, c2, c3, c4 = st.columns(4)
c1.metric("Explainer Seed (SHAP vs LIME)", f"{_val('explainer_seed', 'SHAP', 'rank_corr_mean'):.4f}", f"LIME {_val('explainer_seed', 'LIME', 'rank_corr_mean'):.4f}")
c2.metric("1% Input Noise (SHAP vs LIME)", f"{_val('input_noise', 'SHAP', 'rank_corr_mean'):.4f}", f"LIME {_val('input_noise', 'LIME', 'rank_corr_mean'):.4f}")
c3.metric("Bootstrap Retrain (SHAP vs LIME)", f"{_val('bootstrap_retrain', 'SHAP', 'rank_corr_mean'):.4f}", f"LIME {_val('bootstrap_retrain', 'LIME', 'rank_corr_mean'):.4f}")
c4.metric("Model Seed (SHAP vs LIME)", f"{_val('model_seed', 'SHAP', 'rank_corr_mean'):.4f}", f"LIME {_val('model_seed', 'LIME', 'rank_corr_mean'):.4f}")

tab_reg, tab_dist, tab_wt = st.tabs(
    ["Separated Regimes (95% CIs)", "Per-Applicant Distributions", "Retraining Class Weights"]
)

with tab_reg:
    metric_opts = {
        "Spearman Rank Correlation": "rank_corr",
        "Top-5 Features Retained": "top5_retained",
        "Attribution L1 Distance": "attribution_L1",
        "Abs. Prediction Score Change": "abs_prediction_change",
        "Threshold Decision Flip Rate": "decision_changed",
    }
    sel_label = st.selectbox("Stability metric", list(metric_opts))
    m = metric_opts[sel_label]

    plot_df = stab[["experiment", "method", f"{m}_mean", f"{m}_ci_low", f"{m}_ci_high"]].copy()
    exp_order = ["explainer_seed", "input_noise", "model_seed", "bootstrap_retrain"]

    pts = (
        alt.Chart(plot_df)
        .mark_point(filled=True, size=110)
        .encode(
            x=alt.X("experiment:N", sort=exp_order, title="Stability Experiment"),
            y=alt.Y(f"{m}_mean:Q", title=f"{sel_label} (Mean & 95% Applicant-Bootstrap CI)"),
            xOffset="method:N",
            color=alt.Color(
                "method:N",
                scale=alt.Scale(domain=["SHAP", "LIME"], range=[PALETTE["shap"], PALETTE["lime"]]),
            ),
            tooltip=[
                "experiment:N",
                "method:N",
                alt.Tooltip(f"{m}_mean:Q", format=".4f", title="Mean"),
                alt.Tooltip(f"{m}_ci_low:Q", format=".4f", title="95% CI Low"),
                alt.Tooltip(f"{m}_ci_high:Q", format=".4f", title="95% CI High"),
            ],
        )
    )
    ci_bars = (
        alt.Chart(plot_df)
        .mark_rule(strokeWidth=2.2)
        .encode(
            x=alt.X("experiment:N", sort=exp_order),
            y=alt.Y(f"{m}_ci_low:Q", title=""),
            y2=f"{m}_ci_high:Q",
            xOffset="method:N",
            color=alt.Color(
                "method:N",
                scale=alt.Scale(domain=["SHAP", "LIME"], range=[PALETTE["shap"], PALETTE["lime"]]),
            ),
        )
    )
    st.altair_chart((ci_bars + pts).properties(height=350), width="stretch")

    st.dataframe(stab, hide_index=True, width="stretch")
    st.caption(protocol["stability"])

with tab_dist:
    col_e, col_m = st.columns(2)
    sel_exp = col_e.selectbox("Experiment", ["input_noise", "explainer_seed", "bootstrap_retrain", "model_seed"])
    sel_dist_metric = col_m.selectbox("Per-applicant metric", ["rank_corr", "top5_retained", "attribution_L1"])

    sub = stab_app[stab_app["experiment"] == sel_exp]
    hist = (
        alt.Chart(sub)
        .mark_bar(opacity=0.65)
        .encode(
            x=alt.X(f"{sel_dist_metric}:Q", bin=alt.Bin(maxbins=18), title=sel_dist_metric),
            y=alt.Y("count()", title="Applicants (n=100)"),
            color=alt.Color(
                "method:N",
                scale=alt.Scale(domain=["SHAP", "LIME"], range=[PALETTE["shap"], PALETTE["lime"]]),
            ),
            tooltip=["method:N", alt.Tooltip("count()", title="Applicants")],
        )
        .properties(height=280)
    )
    st.altair_chart(hist, width="stretch")

    render_figure(
        "stability_boxplot.png",
        "Per-applicant mean Spearman rank correlation under valid 1% continuous input noise (fixed seed).",
    )

with tab_wt:
    st.markdown(
        "Bootstrap resampling changes the class balance slightly across resampled training sets. "
        "`run_all.py` recomputes `scale_pos_weight = negative_count / positive_count` for each "
        "retraining target rather than carrying over the original split weight."
    )
    st.dataframe(weights, hide_index=True, width="stretch")
    st.info(
        "TreeSHAP is deterministic for a fixed model (`1.0000` under `explainer_seed`), but more "
        "sensitive than LIME to `bootstrap_retrain` (`0.6384` vs `0.8079`) and `model_seed` (`0.8558` vs "
        "`0.9608`), reflecting sensitivity to tree-structure variation across retrainings."
    )
