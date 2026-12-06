"""Page 6: Fairness-assessment audit, credit-limit proxy analysis, and SEX/AGE ablation."""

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

apply_page_config("Fairness Audit · FairXAI", icon="⚖️")
page_header(
    "Fairness-Assessment Audit & Group Attribution Distributions",
    "Favourable (predicted non-default) and adverse (predicted default) group outcomes, "
    "risk-conditional diagnostics, matched-cohort attributions, and descriptive SEX/AGE ablation.",
    badge="Step 5 · Fairness Assessment",
)
disclaimer_banner()

st.warning(
    "**Proxy & Scope Qualification:** `LIMIT_BAL` (credit-limit group, derived from training terciles) "
    "is a proxy reflecting lender-granted credit access and prior credit policy—the dataset contains no "
    "income measurement. Predicted non-default and default outcomes are model classifications, not "
    "observed loan approvals, and this audit does not establish fairness."
)

fair_m = load_csv("05_fairness_metrics.csv")
fair_g = load_csv("05_fairness_by_group.csv")
cond = load_csv("05_risk_conditional_groups.csv")
attr_dist = load_csv("05_group_attribution_distributions.csv")
protocol = load_json("00_protocol.json")

fav = fair_m[fair_m["outcome"] == "favourable_nondefault"].set_index("attribute")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Gender DP Ratio (Fav.)", f"{fav.loc['gender', 'demographic_parity_ratio']:.4f}", f"DP diff {fav.loc['gender', 'demographic_parity_diff']:.4f}")
c2.metric("Age Group DP Ratio (Fav.)", f"{fav.loc['age_group', 'demographic_parity_ratio']:.4f}", f"DP diff {fav.loc['age_group', 'demographic_parity_diff']:.4f}")
c3.metric("Credit Limit DP Ratio (Fav.)", f"{fav.loc['credit_limit_group', 'demographic_parity_ratio']:.4f}", f"DP diff {fav.loc['credit_limit_group', 'demographic_parity_diff']:.4f}")
c4.metric("Credit Limit EO Diff", f"{fav.loc['credit_limit_group', 'equalized_odds_diff']:.4f}", "Adverse & Favourable")

tab_groups, tab_ablation, tab_cond = st.tabs(
    ["Group Outcomes & Rates", "SEX/AGE Ablation", "Risk-Conditional & Attributions"]
)

with tab_groups:
    col_a, col_o = st.columns(2)
    sel_attr = col_a.selectbox("Attribute", ["credit_limit_group", "age_group", "gender"])
    sel_outcome = col_o.radio(
        "Outcome framing",
        ["favourable_nondefault", "adverse_default"],
        horizontal=True,
    )

    sub_g = fair_g[fair_g["attribute"] == sel_attr].copy()
    rate_col = "favourable_selection_rate" if sel_outcome == "favourable_nondefault" else "adverse_selection_rate"
    ci_low_col = "favourable_ci_low" if sel_outcome == "favourable_nondefault" else "adverse_ci_low"
    ci_high_col = "favourable_ci_high" if sel_outcome == "favourable_nondefault" else "adverse_ci_high"

    plot_rows = pd.DataFrame(
        {
            "group": list(sub_g["group"]) * 2,
            "Metric": ["Model Selection Rate"] * len(sub_g) + ["Actual Default Rate"] * len(sub_g),
            "Rate": list(sub_g[rate_col]) + list(sub_g["actual_default_rate"]),
            "ci_low": list(sub_g[ci_low_col]) + list(sub_g["actual_default_ci_low"]),
            "ci_high": list(sub_g[ci_high_col]) + list(sub_g["actual_default_ci_high"]),
        }
    )

    bars = (
        alt.Chart(plot_rows)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("group:N", title=sel_attr),
            y=alt.Y("Rate:Q", scale=alt.Scale(domain=[0, 1]), title="Rate (95% Wilson CI)"),
            xOffset="Metric:N",
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Model Selection Rate", "Actual Default Rate"],
                    range=[
                        PALETTE["favourable"] if sel_outcome == "favourable_nondefault" else PALETTE["adverse"],
                        PALETTE["neutral"],
                    ],
                ),
            ),
            tooltip=[
                "group:N",
                "Metric:N",
                alt.Tooltip("Rate:Q", format=".4f"),
                alt.Tooltip("ci_low:Q", format=".4f", title="Wilson CI Low"),
                alt.Tooltip("ci_high:Q", format=".4f", title="Wilson CI High"),
            ],
        )
    )
    errs = (
        alt.Chart(plot_rows)
        .mark_errorbar(color="#0F172A", thickness=2)
        .encode(
            x=alt.X("group:N"),
            y=alt.Y("ci_low:Q", title=""),
            y2="ci_high:Q",
            xOffset="Metric:N",
        )
    )
    st.altair_chart((bars + errs).properties(height=320), width="stretch")

    st.markdown("**Group-Level Performance & Selection Table (`05_fairness_by_group.csv`)**")
    st.dataframe(
        fair_g[
            [
                "attribute",
                "group",
                "n",
                "actual_default_rate",
                "favourable_selection_rate",
                "adverse_selection_rate",
                "TPR_default",
                "FPR_default",
                "mean_abs_shap_SEX",
                "mean_abs_shap_AGE",
            ]
        ],
        hide_index=True,
        width="stretch",
    )

    st.markdown("**Aggregate Fairness Metrics (`05_fairness_metrics.csv`)**")
    st.dataframe(fair_m, hide_index=True, width="stretch")

    render_figure(
        "fairness_by_group.png",
        "Favourable (predicted non-default) and adverse (predicted default) selection rates by group.",
    )

with tab_ablation:
    st.info(
        f"**Feature-and-Operating-Point Ablation:** {protocol['ablation']} "
        f"Full XGBoost threshold = `{fair_m['threshold_full'].iloc[0]:.3f}` "
        f"(ROC-AUC `{fair_m['auc_full'].iloc[0]:.4f}`); without `SEX`/`AGE` threshold = "
        f"`{fair_m['threshold_without_SEX_AGE'].iloc[0]:.3f}` "
        f"(ROC-AUC `{fair_m['auc_without_SEX_AGE'].iloc[0]:.4f}`)."
    )

    ab_rows = []
    for _, r in fair_m[fair_m["outcome"] == "favourable_nondefault"].iterrows():
        ab_rows.append({"attribute": r["attribute"], "metric": "DP Diff", "Model": "Full XGBoost", "value": r["demographic_parity_diff"]})
        ab_rows.append({"attribute": r["attribute"], "metric": "DP Diff", "Model": "Without SEX & AGE", "value": r["dp_diff_without_SEX_AGE"]})
        ab_rows.append({"attribute": r["attribute"], "metric": "EO Diff", "Model": "Full XGBoost", "value": r["equalized_odds_diff"]})
        ab_rows.append({"attribute": r["attribute"], "metric": "EO Diff", "Model": "Without SEX & AGE", "value": r["eo_diff_without_SEX_AGE"]})
    ab_df = pd.DataFrame(ab_rows)

    ab_chart = (
        alt.Chart(ab_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("attribute:N", title="Attribute"),
            y=alt.Y("value:Q", title="Disparity Difference"),
            xOffset="Model:N",
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=["Full XGBoost", "Without SEX & AGE"], range=[PALETTE["shap"], PALETTE["lime"]]),
            ),
            column=alt.Column("metric:N", title=None),
            tooltip=["attribute:N", "metric:N", "Model:N", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(width=280, height=300)
    )
    st.altair_chart(ab_chart, width="content")
    st.caption(
        "Disparities by credit-limit group (and age EO diff) persist and widen slightly after omitting "
        "SEX and AGE and re-tuning the threshold; this ablation does not establish fairness or rule out proxy effects."
    )

with tab_cond:
    col1, col2 = st.columns(2)
    c_attr = col1.selectbox("Conditioned attribute", sorted(cond["attribute"].unique()), index=1)
    c_type = col2.radio("Conditioning variable", ["actual_outcome", "model_score_quintile"], horizontal=True)

    sub_c = cond[(cond["attribute"] == c_attr) & (cond["condition"] == c_type)]
    st.dataframe(sub_c, hide_index=True, width="stretch")
    st.caption("Descriptive conditioning does not identify causal fairness.")

    st.markdown("**Matched-Cohort Group Attribution Distributions (`05_group_attribution_distributions.csv`, `n = 100`)**")
    col_x, col_y, col_z = st.columns(3)
    a_attr = col_x.selectbox("Attribution attribute", ["credit_limit_group", "age_group", "gender"])
    a_meth = col_y.radio("Explainer", ["SHAP", "LIME"], horizontal=True)
    a_feat = col_z.selectbox("Feature", sorted(attr_dist["feature"].unique()), index=list(sorted(attr_dist["feature"].unique())).index("LIMIT_BAL"))

    sub_a = attr_dist[
        (attr_dist["attribute"] == a_attr) & (attr_dist["method"] == a_meth) & (attr_dist["feature"] == a_feat)
    ]
    st.dataframe(
        sub_a[
            [
                "group",
                "n",
                "mean_signed",
                "mean_signed_ci_low",
                "mean_signed_ci_high",
                "mean_abs",
                "signed_median",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
