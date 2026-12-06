"""Applicant inputs and local explanations, using the shared core contract."""

import math
from pathlib import Path
import sys

import altair as alt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import (FEATURES, FEATURE_INFO, default_applicant, sample_applicants,
                  predict, explain_shap, explain_lime, compare_explanations)
from ui import apply_page_config


apply_page_config("Applicant assessment | FairXAI")
st.title("Applicant assessment")
st.caption("Inspect a model score and the features behind it. Research prototype; not a lending decision tool.")


def feature_label(feature):
    return f"{FEATURE_INFO[feature].get('label', feature)} ({feature})"


def chart_explanation(frame, score_name="model score"):
    chart = alt.Chart(frame.head(12)).mark_bar().encode(
        x=alt.X("contribution:Q", title=f"Contribution to the {score_name}"),
        y=alt.Y("feature:N", sort=list(frame.head(12)["feature"]), title=None),
        color=alt.condition(alt.datum.contribution > 0,
                            alt.value("#B5473C"), alt.value("#176B87")),
        tooltip=["feature:N", "value:N", alt.Tooltip("contribution:Q", format=".4f")],
    ).properties(height=340)
    st.altair_chart(chart, width="stretch")
    st.caption(f"Positive contributions raise the {score_name}; negative contributions lower it. Showing up to 12 features.")


def metric_text(value, percent=False):
    try:
        return (f"{float(value):.1%}" if percent else f"{float(value):.3f}") if math.isfinite(float(value)) else "Unavailable"
    except (TypeError, ValueError):
        return "Unavailable"


try:
    if "applicant" not in st.session_state:
        st.session_state.applicant = default_applicant()
    current = dict(st.session_state.applicant)
    samples = sample_applicants(n=10, seed=42)
except Exception as exc:
    st.error(f"Applicant data could not be loaded: {exc}")
    st.stop()

# Synchronize form fields when another page changes the shared applicant.
if st.session_state.get("assessment_source") != current:
    for feature in FEATURES:
        st.session_state[f"assessment_{feature}"] = (float(current[feature])
            if FEATURE_INFO[feature]["kind"] == "continuous" else current[feature])
    st.session_state.assessment_source = current.copy()

with st.container(border=True):
    st.subheader("Choose a starting profile")
    preset = st.selectbox("Preset", ["Current applicant", "Typical applicant"] +
                          [f"Test applicant {i + 1}" for i in range(len(samples))])
    if st.button("Load profile"):
        if preset == "Typical applicant":
            selected = default_applicant()
        elif preset.startswith("Test applicant "):
            selected = samples.iloc[int(preset.rsplit(" ", 1)[1]) - 1][FEATURES].to_dict()
        else:
            selected = current
        st.session_state.applicant = selected
        for feature in FEATURES:
            st.session_state[f"assessment_{feature}"] = (float(selected[feature])
                if FEATURE_INFO[feature]["kind"] == "continuous" else selected[feature])
        st.session_state.assessment_source = selected.copy()
        current = selected

groups = {
    "Demographics": [f for f in FEATURES if f in ("SEX", "EDUCATION", "MARRIAGE", "AGE")],
    "Credit limit": [f for f in FEATURES if f == "LIMIT_BAL"],
    "Repayment status": [f for f in FEATURES if f.startswith("PAY_") and not f.startswith("PAY_AMT")],
    "Bill amounts": [f for f in FEATURES if f.startswith("BILL_AMT")],
    "Payment amounts": [f for f in FEATURES if f.startswith("PAY_AMT")],
}
covered = {f for group in groups.values() for f in group}
groups["Other features"] = [f for f in FEATURES if f not in covered]
edited = {}
with st.form("applicant_form"):
    for heading, features in groups.items():
        if not features:
            continue
        st.subheader(heading)
        if heading == "Repayment status":
            st.caption("Status codes: −2 no consumption; −1 paid in full; 0 revolving credit; positive values indicate months of delay.")
        columns = st.columns(3)
        for i, feature in enumerate(features):
            info = FEATURE_INFO[feature]
            with columns[i % 3]:
                key = f"assessment_{feature}"
                if info["kind"] == "categorical":
                    allowed = info.get("values", info.get("allowed_values", info.get("allowed", [])))
                    edited[feature] = st.selectbox(feature_label(feature), list(allowed), key=key,
                                                  format_func=lambda v, labels=info.get("value_labels", {}): f"{v}: {labels[v]}" if v in labels else str(v),
                                                  help=info.get("description"))
                else:
                    edited[feature] = st.number_input(
                        feature_label(feature), min_value=float(info["min"]),
                        max_value=float(info["max"]), key=key,
                        step=1.0, help=info.get("description"),
                    )
    submitted = st.form_submit_button("Assess applicant", type="primary")

if submitted:
    try:
        predict(edited)  # Validate before publishing the shared profile.
    except Exception as exc:
        st.error(f"Check the applicant inputs: {exc}")
        st.stop()
    st.session_state.applicant = edited.copy()
    st.session_state.assessment_source = edited.copy()
    current = edited.copy()

try:
    result = predict(current)
except Exception as exc:
    st.error(f"The applicant could not be assessed: {exc}")
    st.stop()

st.subheader("Assessment")
score_col, threshold_col, decision_col = st.columns(3)
score_col.metric("Model score", f"{result['score']:.3f}")
threshold_col.metric("Decision threshold", f"{result['threshold']:.3f}")
decision_col.metric("Model decision", result["decision"])
st.caption(f"Signed distance from threshold: {result['margin']:+.3f}. Scores at or above the threshold indicate predicted default.")
st.caption("The assessment uses the last submitted profile. Submit the form to assess edited values.")

if st.button("Explain this assessment", type="primary"):
    with st.spinner("Computing SHAP and LIME explanations…"):
        try:
            shap_frame = explain_shap(current)
            lime_frame = explain_lime(current, seed=42)
            agreement = compare_explanations(shap_frame, lime_frame)
            st.session_state.assessment_explanation = (current.copy(), shap_frame, lime_frame, agreement)
        except Exception as exc:
            st.error(f"Explanations could not be computed: {exc}")

explanation = st.session_state.get("assessment_explanation")
if explanation is not None and explanation[0] == current:
    _, shap_frame, lime_frame, agreement = explanation
    left, right = st.columns(2)
    with left:
        st.subheader("SHAP contributions")
        chart_explanation(shap_frame)
        st.metric("SHAP background baseline", metric_text(shap_frame.attrs.get("base_value")))
        st.caption("The SHAP background baseline plus all SHAP contributions reconstructs the applicant’s model score.")
    with right:
        st.subheader("LIME local approximation")
        chart_explanation(lime_frame, score_name="local surrogate score")
        attrs = lime_frame.attrs
        reliable = attrs.get("reliable")
        r2_text = metric_text(attrs.get("r2"))
        if reliable is not None and not bool(reliable):
            st.warning(attrs.get("reliability_note") or
                       "This local explanation is unreliable. Inspect the diagnostics before interpreting its contributions.")
            r2_text += " (unreliable)"
        elif reliable is None:
            st.caption("Reliability diagnostics are unavailable for this explanation.")
        st.metric("Local fidelity R²", r2_text)
        st.metric("LIME local baseline", metric_text(attrs.get("base_value")))
        st.metric("LIME local prediction", metric_text(attrs.get("local_prediction")))
        st.metric("Applicant reconstruction error", metric_text(attrs.get("reconstruction_error")))
        st.metric("Effective neighbours", metric_text(attrs.get("effective_neighbours")))
        st.caption("The LIME local baseline plus all LIME contributions sums to its surrogate score (the local prediction). This is an approximation and can differ from the model score. Its weighted local baseline differs from the SHAP background baseline.")
        st.caption("Applicant reconstruction error measures the gap between the local prediction and the applicant’s model score. Effective neighbours is the Kish effective sample size of donor weights, excluding the applicant query.")
        variance = attrs.get("weighted_target_var")
        variance_text = "Unavailable" if variance is None else f"{float(variance):.3g}"
        st.caption(f"Weighted target variance: {variance_text}. Reliability requires at least 30 effective neighbours, variance of at least 1e-8, and applicant reconstruction error no greater than 0.1.")
        st.caption(f"Local approximation RMSE: {metric_text(lime_frame.attrs.get('rmse'))}. Low R² means the local explanation may be unreliable.")
    st.subheader("Explanation agreement")
    columns = st.columns(3)
    for column, label, key in zip(columns,
            ["Rank correlation", "Top-five overlap", "Top-five sign agreement"],
            ["spearman", "top5_jaccard", "sign_agreement_top5"]):
        column.metric(label, metric_text(agreement.get(key), percent=key != "spearman"))
    st.caption("Agreement measures consistency between explanations; it does not establish fairness or causality.")
else:
    st.info("Choose ‘Explain this assessment’ to inspect the current applicant’s SHAP and LIME contributions.")
