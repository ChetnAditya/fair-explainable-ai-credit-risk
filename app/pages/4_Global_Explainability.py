"""Page 4: Global SHAP vs. LIME explainability, local agreement, quality/faithfulness, and runtimes."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import altair as alt
import pandas as pd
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

apply_page_config("Global Explainability · FairXAI", icon="🔍")
page_header(
    "Global Explainability: Probability-Space SHAP vs. LIME",
    "Comparison of interventional TreeSHAP (64-row global background) and ObservedNeighbourLime "
    "(local-mean-centered ridge contributions) across 100 seed-42 test profiles.",
    badge="Step 3 · Global & Local XAI",
)
disclaimer_banner()

glob = load_csv("03_global_importance_shap_vs_lime.csv")
agree_summary = load_csv("03_shap_vs_lime_agreement.csv").set_index("Unnamed: 0")
agree_app = load_csv("03_agreement_by_applicant.csv")
quality = load_csv("03_explanation_quality.csv")
faith = load_csv("03_background_replacement_faithfulness.csv")
runtimes = load_csv("07_runtime_summary.csv")
protocol = load_json("00_protocol.json")

comp_q = quality[quality["experiment"] == "comparison"]
lime_q = comp_q[comp_q["method"] == "LIME"]
shap_q = comp_q[comp_q["method"] == "SHAP"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean Spearman Rank Corr.", f"{agree_summary.loc['mean', 'spearman_rank_corr']:.4f}", "100 test cases")
c2.metric("Mean Top-5 Jaccard", f"{agree_summary.loc['mean', 'top5_jaccard']:.4f}", "100 test cases")
c3.metric("SHAP Top-5 Sign Agreement", f"{agree_summary.loc['mean', 'sign_agreement_top5']:.4f}", "Same output space")
c4.metric("LIME Mean Local R²", f"{lime_q['local_r2'].mean():.4f}", f"Min {lime_q['local_r2'].min():.4f}")

tab_glob, tab_agree, tab_qual = st.tabs(
    ["Global Feature Importance", "Local Agreement & Surrogate Quality", "Faithfulness & Runtimes"]
)

with tab_glob:
    top_k = st.slider("Features to display", min_value=5, max_value=len(glob), value=12)
    top_glob = glob.sort_values("shap_rank").head(top_k)
    melted = top_glob.melt(
        id_vars=["feature", "shap_rank", "lime_rank"],
        value_vars=["mean_abs_shap", "mean_abs_lime"],
        var_name="method",
        value_name="mean_abs_contribution",
    )
    melted["method"] = melted["method"].map(
        {"mean_abs_shap": "SHAP (global background)", "mean_abs_lime": "LIME (weighted local mean)"}
    )

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            y=alt.Y("feature:N", sort=list(top_glob["feature"]), title="Feature"),
            x=alt.X("mean_abs_contribution:Q", title="Mean |Contribution to Model Default Score|"),
            yOffset="method:N",
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=["SHAP (global background)", "LIME (weighted local mean)"],
                    range=[PALETTE["shap"], PALETTE["lime"]],
                ),
                title="Explainer",
            ),
            tooltip=[
                alt.Tooltip("feature:N"),
                alt.Tooltip("method:N"),
                alt.Tooltip("mean_abs_contribution:Q", format=".4f"),
                alt.Tooltip("shap_rank:Q", title="SHAP Rank"),
                alt.Tooltip("lime_rank:Q", title="LIME Rank"),
            ],
        )
        .properties(height=max(320, 26 * top_k))
    )
    st.altair_chart(chart, width="stretch")

    st.dataframe(glob.sort_values("shap_rank"), hide_index=True, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        render_figure("shap_global_bar.png", "Global mean |SHAP value| across first 2,000 seed-42 test instances.")
    with col2:
        render_figure("shap_beeswarm.png", "SHAP beeswarm showing feature-value directionality on model default score.")
    render_figure("shap_vs_lime_global.png", "Static comparison of mean |SHAP| and mean |LIME| over 100 test cases.")

with tab_agree:
    st.info(protocol["references"])

    dist_metric = st.radio(
        "Agreement metric distribution (`n = 100`)",
        ["spearman_rank_corr", "top5_jaccard", "sign_agreement_top5"],
        horizontal=True,
    )
    hist = (
        alt.Chart(agree_app)
        .mark_bar(color=PALETTE["accent"], cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(f"{dist_metric}:Q", bin=alt.Bin(maxbins=16), title=dist_metric),
            y=alt.Y("count()", title="Applicants"),
            tooltip=[alt.Tooltip("count()", title="Applicants")],
        )
        .properties(height=280)
    )
    st.altair_chart(hist, width="stretch")

    st.markdown("**LIME Local Surrogate Fidelity vs. Neighbourhood Distance (`comparison`, `n = 100`)**")
    scatter = (
        alt.Chart(lime_q)
        .mark_circle(size=70, opacity=0.8)
        .encode(
            x=alt.X("mean_scaled_distance:Q", title="Mean Weighted Scaled Distance to Donors"),
            y=alt.Y("local_r2:Q", title="Weighted Local Ridge R²"),
            color=alt.Color("weighted_rmse:Q", scale=alt.Scale(scheme="orangered"), title="Weighted RMSE"),
            tooltip=[
                alt.Tooltip("applicant:Q"),
                alt.Tooltip("local_r2:Q", format=".4f"),
                alt.Tooltip("weighted_rmse:Q", format=".4f"),
                alt.Tooltip("reconstruction_error:Q", format=".4f"),
                alt.Tooltip("effective_neighbours:Q", format=".1f"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(scatter, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        render_figure(
            "shap_local_waterfall.png",
            "Local TreeSHAP waterfall for first test applicant (displayed values rounded by SHAP plot).",
        )
    with col_b:
        render_figure(
            "lime_local_example.png",
            "Local LIME probability contributions relative to kernel-weighted local mean.",
        )

    with st.expander("Explanation Quality Summary (`03_explanation_quality.csv`, `comparison`)"):
        q_summary = pd.DataFrame(
            [
                {
                    "Method": "SHAP",
                    "Mean Recon. Error": f"{shap_q['reconstruction_error'].mean():.3e}",
                    "Max Recon. Error": f"{shap_q['reconstruction_error'].max():.3e}",
                    "Mean Local R²": "–",
                    "Mean Weighted RMSE": "–",
                    "Mean Effective Neighbours": "–",
                    "Mean Cont. Corr. MAE": "–",
                },
                {
                    "Method": "LIME",
                    "Mean Recon. Error": f"{lime_q['reconstruction_error'].mean():.4f}",
                    "Max Recon. Error": f"{lime_q['reconstruction_error'].max():.4f}",
                    "Mean Local R²": f"{lime_q['local_r2'].mean():.4f}",
                    "Mean Weighted RMSE": f"{lime_q['weighted_rmse'].mean():.4f}",
                    "Mean Effective Neighbours": f"{lime_q['effective_neighbours'].mean():.1f}",
                    "Mean Cont. Corr. MAE": f"{lime_q['continuous_correlation_mae'].mean():.4f}",
                },
            ]
        )
        st.dataframe(q_summary, hide_index=True, width="stretch")

with tab_qual:
    faith_agg = (
        faith.groupby(["method", "replacement"], as_index=False)[["mean_score_change", "mean_abs_score_change"]]
        .mean()
    )
    f_chart = (
        alt.Chart(faith_agg)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("replacement:N", title="Replaced Feature Subset (64-row Background)"),
            y=alt.Y("mean_abs_score_change:Q", title="Mean |Score Change|"),
            xOffset="method:N",
            color=alt.Color(
                "method:N",
                scale=alt.Scale(domain=["SHAP", "LIME"], range=[PALETTE["shap"], PALETTE["lime"]]),
            ),
            tooltip=[
                "method:N",
                "replacement:N",
                alt.Tooltip("mean_abs_score_change:Q", format=".4f"),
                alt.Tooltip("mean_score_change:Q", format=".4f"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(f_chart, width="stretch")
    st.caption(f"Faithfulness caveat: {protocol['faithfulness']}")

    st.markdown("**Computational Runtime Summary (`07_runtime_summary.csv`)**")
    st.dataframe(runtimes, hide_index=True, width="stretch")
    st.caption(protocol["runtime"])
