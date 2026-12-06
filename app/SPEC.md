# FairXAI Credit Risk App — build spec (shared contract for all agents)

Streamlit multi-page app over the existing project. Run: `.venv\Scripts\streamlit run app/Home.py` from `D:\BABU\project`.
Python venv: `.venv` (streamlit 1.68, shap, lime, dice-ml, xgboost, fairlearn installed). Do not install new packages without need.

## Ownership (edit ONLY your own files)
| Owner | Files |
|---|---|
| codex-fix | `export_model.py`, `models/*`, `app/core.py`, `app/tests/test_core.py` |
| codex-app | `app/pages/1_Applicant_Assessment.py`, `app/pages/2_What_If_Counterfactuals.py` |
| agy | `app/Home.py`, `app/pages/3_Model_Performance.py`, `app/pages/4_Global_Explainability.py`, `app/pages/5_Explanation_Stability.py`, `app/pages/6_Fairness_Audit.py`, `app/ui.py` (shared styling helpers) |
| codex-review | read-only QA |
Never edit `run_all.py`, `results/`, `figures/`, `report/`.

## Model artifacts (codex-fix)
`export_model.py` retrains ONLY the seed-42 XGBoost exactly as `run_all.py` does (same split(42), preprocessing, params, scale_pos_weight, validation-tuned threshold — must reproduce `results/00_protocol.json` xgboost_threshold 0.655) and saves to `models/`:
`xgb.joblib`, `meta.json` (threshold, feature list, feature dtypes, training ranges/quantiles, seed), `background.csv` (the 64-row SHAP background), `train_sample.csv` (training rows LIME/DiCE need).

## app/core.py API (codex-fix implements; pages import `from core import ...` after adding the app dir to sys.path)
```python
FEATURES: list[str]                       # model feature order
FEATURE_INFO: dict[str, dict]             # label, description, kind ('categorical'|'continuous'), allowed values or min/max, mutable bool
load_artifacts() -> dict                  # cached; core itself must not import streamlit
default_applicant() -> dict               # median/mode applicant for form defaults
sample_applicants(n=10, flagged_only=False, seed=42) -> pd.DataFrame   # from test split
predict(applicant: dict) -> dict          # {'score', 'threshold', 'decision': 'predicted default'|'predicted non-default', 'margin'}
explain_shap(applicant) -> pd.DataFrame   # columns: feature, value, contribution (probability space), sorted by |contribution| desc; attrs['base_value']
explain_lime(applicant, seed=42) -> pd.DataFrame   # same columns; attrs r2, rmse (same ObservedNeighbourLime method as run_all.py)
compare_explanations(shap_df, lime_df) -> dict     # spearman, top5_jaccard, sign_agreement_top5
counterfactuals(applicant, n=3) -> dict   # {'status': 'success'|'no_cf_found'|'error'|'not_needed', 'candidates': DataFrame(changes, new_score, cost, valid), 'notes': [...]}
                                          # identical constraints to run_all.py (immutable history/LIMIT_BAL, payment cap, PAY_1 non-regression)
```
Validate inputs (unknown feature, out-of-range values -> ValueError with message).

## Pages
- Home: title "Fair and Explainable AI for Financial Risk Management: SHAP, LIME and Counterfactual Analysis", framework diagram (st.graphviz_chart from Flowchart 2), navigation cards, disclaimer (research prototype, not a lending decision tool).
- 1 Applicant Assessment: input form (preset picker from sample_applicants + manual edit, grouped: demographics, credit limit, repayment status PAY_1..6, bills, payments), score vs threshold, SHAP chart, LIME chart + fidelity R2, agreement metrics.
- 2 What-If: counterfactual search for current applicant (st.session_state['applicant'] shared with page 1), candidate table before/after, plain-language explanation, sliders for mutable features with live re-score.
- 3-6 Dashboards: read results/*.csv and figures/*.png (project root via Path(__file__).resolve().parents[...]); st.dataframe / st.bar_chart / altair (plotly not installed); interpretive text consistent with README limitations (no "fair" claim; credit limit is a proxy).

## Conventions
- Session state: st.session_state['applicant'] (dict keyed by FEATURES).
- Wording: "predicted default"/"predicted non-default", "model score" not "probability", counterfactuals = "hypothetical profile edits".
- When done: hc send t1m '<name> done: <files>'.
