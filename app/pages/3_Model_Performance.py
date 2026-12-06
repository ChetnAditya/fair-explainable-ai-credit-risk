"""Page 3: Model performance, 5-seed uncertainty, calibration diagnostics, and base-paper notes."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import altair as alt
import pandas as pd
import streamlit as st
from ui import apply_page_config, disclaimer_banner, load_csv, load_json, page_header

apply_page_config("Model Performance · FairXAI", icon="📈")
page_header(
    "Model Performance & Calibration Diagnostics",
    "Seed-42 test evaluation, 5-seed descriptive mean ± SD across stratified 60/15/25 splits, "
    "validation-only F1 threshold tuning, PR-AUC (average precision), and 10-bin reliability curves.",
    badge="Step 2 · Models & Validation",
)
disclaimer_banner()

perf42 = load_csv("02_model_performance.csv")
perf_ms = load_csv("02_model_performance_mean_std.csv")
rep = load_csv("02_repeated_split_metrics.csv")
cal = load_csv("02_calibration_diagnostics.csv")
protocol = load_json("00_protocol.json")

best_roc_row = perf_ms.loc[perf_ms["roc_auc_mean"].idxmax()]
best_ap_row = perf_ms.loc[perf_ms["average_precision_mean"].idxmax()]
xgb42 = perf42.loc[perf42["model"] == "XGBoost"].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Best 5-Seed ROC-AUC",
    f"{best_roc_row['roc_auc_mean']:.4f} ± {best_roc_row['roc_auc_std']:.4f}",
    best_roc_row["model"],
)
c2.metric(
    "Best 5-Seed PR-AUC (AP)",
    f"{best_ap_row['average_precision_mean']:.4f} ± {best_ap_row['average_precision_std']:.4f}",
    best_ap_row["model"],
)
c3.metric("XGBoost Seed-42 Threshold", f"{xgb42['threshold']:.3f}", "Validation F1 tuned")
c4.metric("XGBoost Seed-42 Test Brier", f"{xgb42['brier_score']:.4f}", f"Val {xgb42['validation_brier']:.4f}")

tab_ms, tab_s42, tab_cal = st.tabs(
    ["5-Seed Mean ± SD", "Seed-42 & Base-Paper Context", "Calibration Diagnostics"]
)

with tab_ms:
    metric_map = {
        "ROC-AUC": "roc_auc",
        "PR-AUC (Average Precision)": "average_precision",
        "Binary F1 (Default Class)": "f1_binary",
        "Macro F1": "f1_macro",
        "Weighted F1": "f1_weighted",
        "Accuracy": "accuracy",
        "Test Brier Score (lower is better)": "brier_score",
    }
    selected_label = st.selectbox("Select metric to compare across 5 seeds (42–46)", list(metric_map))
    mkey = metric_map[selected_label]

    plot_df = perf_ms[["model", f"{mkey}_mean", f"{mkey}_std"]].copy()
    plot_df["ci_low"] = plot_df[f"{mkey}_mean"] - plot_df[f"{mkey}_std"]
    plot_df["ci_high"] = plot_df[f"{mkey}_mean"] + plot_df[f"{mkey}_std"]

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("model:N", sort="-y", title="Classifier"),
            y=alt.Y(f"{mkey}_mean:Q", title=f"{selected_label} (Mean ± Sample SD)"),
            color=alt.Color("model:N", legend=None),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip(f"{mkey}_mean:Q", format=".4f", title="Mean"),
                alt.Tooltip(f"{mkey}_std:Q", format=".4f", title="Sample SD"),
            ],
        )
    )
    err = (
        alt.Chart(plot_df)
        .mark_errorbar(color="#0F172A", thickness=2)
        .encode(
            x=alt.X("model:N", sort="-y"),
            y=alt.Y("ci_low:Q", title=""),
            y2="ci_high:Q",
        )
    )
    st.altair_chart((bars + err).properties(height=340), width="stretch")

    formatted = pd.DataFrame({"Model": perf_ms["model"]})
    for label, col in [
        ("Threshold", "threshold"),
        ("Accuracy", "accuracy"),
        ("Precision (bin)", "precision_binary"),
        ("Recall (bin)", "recall_binary"),
        ("F1 (bin)", "f1_binary"),
        ("F1 (macro)", "f1_macro"),
        ("F1 (weighted)", "f1_weighted"),
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC (AP)", "average_precision"),
        ("Test Brier", "brier_score"),
    ]:
        formatted[label] = [
            f"{m:.4f} ± {s:.4f}" for m, s in zip(perf_ms[f"{col}_mean"], perf_ms[f"{col}_std"])
        ]
    st.dataframe(formatted, hide_index=True, width="stretch")
    st.caption(
        f"PR-AUC definition: {protocol['average_precision']}. "
        f"Uncertainty note: {protocol['uncertainty']}"
    )

    with st.expander("Per-seed breakdown (`02_repeated_split_metrics.csv`, 20 runs)"):
        st.dataframe(
            rep[
                [
                    "model",
                    "seed",
                    "threshold",
                    "accuracy",
                    "precision_binary",
                    "recall_binary",
                    "f1_binary",
                    "f1_macro",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            ],
            hide_index=True,
            width="stretch",
        )

with tab_s42:
    st.markdown("**Seed-42 Test Set (`n = 7,500`)**")
    show_cols = [
        "model",
        "threshold",
        "validation_brier",
        "brier_score",
        "accuracy",
        "precision_binary",
        "recall_binary",
        "f1_binary",
        "f1_macro",
        "f1_weighted",
        "roc_auc",
        "average_precision",
    ]
    st.dataframe(perf42[show_cols], hide_index=True, width="stretch")

    st.info(
        "**Protocol Comparison vs. Base Paper (Chang et al., 2025):** "
        "Chang et al. reported Gradient Boosting (`82.49%` accuracy, `0.6605` PR-AUC, `0.80` F1 at "
        "threshold `0.27`) and Random Forest (`82.39%` accuracy, `0.6587` PR-AUC, `0.80` F1 at threshold "
        "`0.25`) using random over-sampling, a `75/25` split, and 5-fold CV without clarifying the F1 "
        "averaging scheme. Here, models are evaluated on a leak-free `60/15/25` stratified split with "
        "class weighting on the imbalanced `0.2212` default-rate test set and cleaned `EDUCATION`/`MARRIAGE` "
        "codes. Per protocol, no predictive superiority claim is made without aligned experiments."
    )

with tab_cal:
    col_m, col_p, col_s = st.columns(3)
    sel_model = col_m.selectbox("Model", sorted(cal["model"].unique()), index=3)
    sel_part = col_p.radio("Partition", ["test", "validation"], horizontal=True)
    sel_seed = col_s.selectbox("Split seed", sorted(cal["seed"].unique()), index=0)

    sub_cal = cal[(cal["model"] == sel_model) & (cal["partition"] == sel_part) & (cal["seed"] == sel_seed)].copy()

    diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    diag = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 5], color="#94A3B8")
        .encode(x=alt.X("x:Q", title="Mean Model Default Score"), y=alt.Y("y:Q", title="Observed Default Rate"))
    )
    curve = (
        alt.Chart(sub_cal)
        .mark_line(point=alt.OverlayMarkDef(size=70), color="#1D4ED8")
        .encode(
            x=alt.X("mean_score:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed_default_rate:Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("bin:N", title="Score Bin"),
                alt.Tooltip("n:Q", title="Clients"),
                alt.Tooltip("mean_score:Q", format=".4f", title="Mean Score"),
                alt.Tooltip("observed_default_rate:Q", format=".4f", title="Observed Default Rate"),
            ],
        )
    )
    st.altair_chart((diag + curve).properties(height=360), width="stretch")
    st.dataframe(sub_cal[["bin", "n", "mean_score", "observed_default_rate"]], hide_index=True, width="stretch")
    st.caption(
        "With mean model default score on the x-axis and observed default rate on the y-axis, most bins "
        "lie below the diagonal (`observed_default_rate < mean_score`), indicating that raw "
        "`predict_proba[:, 1]` outputs from these `class_weight='balanced'` / `scale_pos_weight` models "
        "overestimate empirical default rates and should be treated as model default scores rather than "
        "calibrated probabilities."
    )
