"""Constrained hypothetical profile edits and live model rescoring."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import FEATURES, FEATURE_INFO, default_applicant, predict, counterfactuals
from ui import apply_page_config


apply_page_config("What-if profile edits | FairXAI")
st.title("What-if profile edits")
st.caption("Explore hypothetical profile edits for the applicant saved in Applicant Assessment.")
st.info("These are model scenarios, not financial advice or a guarantee of an outcome. Historical associations do not establish causal effects.")

try:
    if "applicant" not in st.session_state:
        st.session_state.applicant = default_applicant()
    applicant = dict(st.session_state.applicant)
    original = predict(applicant)
except Exception as exc:
    st.error(f"The current applicant could not be loaded: {exc}")
    st.stop()

columns = st.columns(3)
columns[0].metric("Current model score", f"{original['score']:.3f}")
columns[1].metric("Decision threshold", f"{original['threshold']:.3f}")
columns[2].metric("Current model decision", original["decision"])
with st.expander("Current applicant"):
    st.dataframe(pd.DataFrame([applicant], columns=FEATURES), hide_index=True, width="stretch")

st.subheader("Search for hypothetical profile edits")
st.write("Search holds demographics, older histories and the granted credit limit fixed. Current recorded bill (BILL_AMT1), payment (PAY_AMT1) and repayment status (PAY_1) are edited hypothetically. Payment changes are capped, and current repayment status cannot regress.")
if st.button("Find hypothetical profile edits", type="primary"):
    with st.spinner("Searching constrained profiles…"):
        try:
            search = counterfactuals(applicant, n=3)
            st.session_state.cf_search = (applicant.copy(), search)
        except Exception as exc:
            st.error(f"The search could not be completed: {exc}")

saved = st.session_state.get("cf_search")
if saved is not None and saved[0] == applicant:
    search = saved[1]
    status = search.get("status")
    if status == "not_needed":
        st.success("This profile already has a predicted non-default decision.")
    elif status == "no_cf_found":
        st.warning("No valid profile edits were found within the search constraints. This does not prove that no such profile exists.")
    elif status == "error":
        st.error("The hypothetical profile search could not be completed. Review the search notes below.")
    for note in search.get("notes", []):
        st.caption(str(note))
    candidates = search.get("candidates", pd.DataFrame())
    if candidates is not None and not candidates.empty:
        summary_columns = [c for c in ("changes", "new_score", "cost", "valid") if c in candidates]
        st.dataframe(candidates[summary_columns], hide_index=True, width="stretch")
        for i, (_, candidate) in enumerate(candidates.iterrows(), start=1):
            with st.expander(f"Profile edit {i}: before and after", expanded=i == 1):
                changes = candidate.get("change_details", candidate.get("changes", {}))
                if not isinstance(changes, dict) and isinstance(candidate.get("profile"), dict):
                    changes = {f: {"before": applicant[f], "after": candidate["profile"][f]}
                               for f in FEATURES if candidate["profile"].get(f, applicant[f]) != applicant[f]}
                if isinstance(changes, dict):
                    rows = []
                    for feature, change in changes.items():
                        if isinstance(change, dict):
                            before = change.get("before", change.get("from", applicant.get(feature)))
                            after = change.get("after", change.get("to", change.get("new")))
                        elif isinstance(change, (list, tuple)) and len(change) == 2:
                            before, after = change
                        else:
                            before, after = applicant.get(feature), change
                        rows.append({"Feature": feature, "Before": before, "After": after})
                    if rows:
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                        st.write("Hypothetical changes: " + "; ".join(
                            f"{row['Feature']} from {row['Before']} to {row['After']}" for row in rows) + ".")
                else:
                    st.write(str(changes))
                st.write(f"Resulting model score: {candidate['new_score']:.3f}; threshold: {original['threshold']:.3f}.")
                st.caption(f"Constraint valid: {candidate.get('valid', 'unknown')}. Search cost: {candidate.get('cost', 'unavailable')}.")
elif saved is not None:
    st.caption("The applicant changed. Run a new search for the current profile.")

st.subheader("Adjust mutable features")
st.caption("Sliders re-score immediately. The saved applicant remains the baseline. These manual scenarios use the same payment cap and repayment non-regression constraints.")
if st.session_state.get("what_if_source") != applicant:
    for feature in FEATURES:
        st.session_state.pop(f"what_if_{feature}", None)
    st.session_state.what_if_source = applicant.copy()

scenario = applicant.copy()
mutable = [feature for feature in FEATURES if FEATURE_INFO[feature].get("mutable", False)]
for feature in mutable:
    info = FEATURE_INFO[feature]
    value = applicant[feature]
    label = f"{info.get('label', feature)} ({feature})"
    key = f"what_if_{feature}"
    if info["kind"] == "categorical":
        values = list(info.get("values", info.get("allowed_values", info.get("allowed", []))))
        if feature == "PAY_1":
            values = [v for v in values if v == value or
                      (value != -2 and v == -1) or (value > 0 and v == 0)]
        if len(values) > 1:
            scenario[feature] = st.select_slider(label, options=values, value=value, key=key,
                                                 format_func=lambda v, labels=info.get("value_labels", {}): f"{v}: {labels[v]}" if v in labels else str(v),
                                                 help=info.get("description"))
        else:
            st.caption(f"{label}: {value} (no permitted change)")
    else:
        lower, upper = float(info["min"]), float(info["max"])
        if feature == "PAY_AMT1":
            lower = max(lower, float(value))
            upper = min(upper, max(float(value), max(0.0, float(applicant["BILL_AMT1"])) + 1000))
        elif feature == "BILL_AMT1":
            lower = max(lower, min(float(value), 0.0))
            upper = min(upper, float(value))
        if lower < upper:
            scenario[feature] = st.slider(label, min_value=lower, max_value=upper,
                                          value=float(value), key=key, help=info.get("description"))
        else:
            st.caption(f"{label}: {value} (no permitted change)")

if st.button("Reset sliders"):
    for feature in mutable:
        st.session_state.pop(f"what_if_{feature}", None)
    st.rerun()

covered_reduction = (float(applicant.get("BILL_AMT1", 0)) - float(scenario.get("BILL_AMT1", 0))
                     <= float(scenario.get("PAY_AMT1", 0)) - float(applicant.get("PAY_AMT1", 0)) + 1e-6)
if not covered_reduction:
    st.warning("This scenario violates the linked-edit constraint: the added payment must cover the bill reduction. Increase the payment or reduce the bill edit.")
    st.stop()

try:
    updated = predict(scenario)
except Exception as exc:
    st.error(f"Check the hypothetical inputs: {exc}")
else:
    columns = st.columns(2)
    columns[0].metric("Hypothetical model score", f"{updated['score']:.3f}",
                      delta=f"{updated['score'] - original['score']:+.3f}", delta_color="inverse")
    columns[1].metric("Hypothetical model decision", updated["decision"])
    changed = [{"Feature": f, "Before": applicant[f], "After": scenario[f]}
               for f in FEATURES if applicant[f] != scenario[f]]
    if changed:
        st.dataframe(pd.DataFrame(changed), hide_index=True, width="stretch")
    else:
        st.caption("Move a slider to compare a hypothetical profile with the current applicant.")
