# Independent Verification of `run_all.py` Against `notes/codex_review.md`

Independent static review of [run_all.py](file:///D:/BABU/project/run_all.py) against all 10 findings in [codex_review.md](file:///D:/BABU/project/notes/codex_review.md), cross-checked against [run_all.v1.py](file:///D:/BABU/project/notes/run_all.v1.py), [fix_changelog.md](file:///D:/BABU/project/notes/fix_changelog.md), and regenerated outputs in `results/`.

---

## Summary Verdict

| # | Severity | Finding | Verdict | Key Evidence |
|---|---|---|---|---|
| 1 | High | Fairness statistics assigned to wrong groups | **FIXED** | `run_all.py:410-427`; `results/05_fairness_by_group.csv:2-9` |
| 2 | High | SHAP/LIME agreement compares different quantities | **FIXED** | `run_all.py:145-147, 190-196, 209-230, 646-650` |
| 3 | High | LIME synthetic neighbourhood contains invalid applicants | **FIXED** | `run_all.py:58-62, 150-181, 220-229` |
| 4 | High | Counterfactuals do not establish feasible future recourse | **FIXED** | `run_all.py:497-564, 567-601, 724-726`; `results/06_recommendations.txt:1-16` |
| 5 | High | Fairness ratios measure the adverse class | **FIXED** | `run_all.py:408-435, 467-472, 488-494`; `results/05_fairness_metrics.csv:2-7` |
| 6 | High | Stability mixes input sensitivity with explainer randomness | **FIXED** | `run_all.py:287-370`; `results/04_explanation_stability.csv:2-9`, `04_retraining_class_weights.csv` |
| 7 | Medium | Counterfactual selection and failure reporting weaken quality claims | **FIXED** | `run_all.py:607-703, 727, 738-739`; `results/06_candidate_audit.csv`, `06_search_status.csv` |
| 8 | Medium | Wealth and legitimacy conclusions exceed the evidence | **FIXED** (code/results; README rewritten separately) | `run_all.py:370-372, 418-458, 463-477, 722-723` |
| 9 | Medium | Chapter 2 promises explanation quality and computational behaviour absent | **FIXED** | `run_all.py:44-46, 193-196, 217-230, 271-285, 386-388, 446-458, 666-667, 705-708` |
| 10 | Medium | Validation and base-paper comparisons remain incomplete | **FIXED** (minor caveat: fixed hyperparameters, un-recalibrated scores) | `run_all.py:65-138, 709-714, 728` |

*(All four follow-up bugs/subtleties identified in the earlier review have now been **FIXED** in [run_all.py](file:///D:/BABU/project/run_all.py); see the "Follow-Up Verification of Previously Spotted Bugs" section below.)*

---

## Finding-by-Finding Verification

### 1. High — Fairness statistics are assigned to the wrong groups
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:410-414`: `MetricFrame` output `mf.by_group` is indexed by `'group'` and joined to `aligned.groupby('group', observed=True).agg(...)` via `join(stats, how='left', validate='one_to_one')` instead of positional `.values`.
  - `run_all.py:421-424`: `mean_abs_shap_SEX` and `mean_abs_shap_AGE` are grouped on `label` and joined by group index with `validate='one_to_one'`.
  - `run_all.py:425-427`: Runtime assertions verify `t.n.sum() == len(X_te)` and `np.isclose(t.loc[group, 'actual_default_rate'], g.actual.mean())` for every group.
  - `results/05_fairness_by_group.csv:2-9`: Actual default rates now match the true seed-42 group rates (`<30`: `0.2265`, `30-45`: `0.2073`, `>45`: `0.2549`, `low`: `0.2948`, `mid`: `0.2009`, `high`: `0.1576`).

### 2. High — SHAP/LIME "agreement" compares different quantities
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:145-147`: `make_tree` initializes `shap.TreeExplainer(model, data=background, model_output='probability', feature_perturbation='interventional')`, placing SHAP in probability/model-score space rather than log-odds.
  - `run_all.py:191-196`: SHAP reconstruction error against `model.predict_proba(...)[:, 1]` is asserted `< 1e-5` (mean `5.49e-08` in `comparison` per `results/03_explanation_quality.csv`).
  - `run_all.py:211-216`: LIME linear slopes are converted into contributions relative to the kernel-weighted local mean: `reference = np.average(z, axis=0, weights=weights)`, `contributions = slopes*(z[0]-reference)`, with `assert np.isclose(baseline + contributions.sum(), local_prediction)`.
  - `run_all.py:222-229`: Logs `local_r2` (mean `0.6507`, min `0.1899`, max `0.9130` in `comparison`), `weighted_rmse` (mean `0.1000`), and `reconstruction_error` (mean `0.0697`).
  - `run_all.py:646-650` (`results/00_protocol.json`): Explicitly documents differing baselines (global training background vs. weighted local mean) and frames agreement as descriptive rather than equivalence.

### 3. High — LIME's synthetic neighbourhood contains invalid applicants
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:58-62, 159-161`: Declares `CATS = ['SEX', 'EDUCATION', 'MARRIAGE'] + [f'PAY_{i}' for i in range(1, 7)]` as `categorical_features=CAT_IDX` and defines `NONNEG = ['LIMIT_BAL', 'AGE'] + [f'PAY_AMT{i}' for i in range(1, 7)]`.
  - `run_all.py:150-181`: Subclasses `LimeTabularExplainer` as `ObservedNeighbourLime`, overriding `_LimeTabularExplainer__data_inverse` to sample whole observed training profiles from the nearest `min(1500, len(distance))` training rows under joint scaled continuous + categorical mismatch distance.
  - `run_all.py:172-177`: Asserts `NONNEG >= 0` and valid observed training categories for all `CAT_IDX`, and encodes categoricals via equality indicator `(inverse[:, CAT_IDX] == data_row[CAT_IDX]).astype(float)`.
  - `run_all.py:227-229`: Logs `mean_scaled_distance`, `effective_neighbours`, and `continuous_correlation_mae` in `results/03_explanation_quality.csv`.

### 4. High — Counterfactuals do not establish feasible future recourse
- **Verdict:** **FIXED** *(latent range/validator edge cases noted below)*
- **Evidence:**
  - `run_all.py:487-492`: Narrows `ACTIONABLE = ['BILL_AMT1', 'PAY_AMT1', 'PAY_1']`; freezes older histories (`BILL_AMT2..6`, `PAY_AMT2..6`, `PAY_2..6`), demographics, and `LIMIT_BAL` in `IMMUTABLE`.
  - `run_all.py:543, 555-556`: Passes `continuous_features=CONT` (not `FEATS`) to `dice_ml.Data` and formats `CATS` as categorical string values in `q`.
  - `run_all.py:512-539`: Enforces `IMMUTABLE` equality (`line 523`), valid categories (`line 526`), `PAY_1` in `(-1, 0)` if changed (`line 528`), `BILL_AMT1` reduction only (`line 530`), `PAY_AMT1` cap `max(0, BILL_AMT1) + 1000` (`line 532`), and linked reduction/payment coverage `row.BILL_AMT1 - candidate.BILL_AMT1 <= candidate.PAY_AMT1 - row.PAY_AMT1 + 1e-6` (`line 537`).
  - `run_all.py:548-552, 655-656` & `results/06_recommendations.txt:1-5`: Explicitly frames outputs as hypothetical profile edits (not loan approvals or verified future recourse), states `PAY_1=-1` means paid in full and `0` means revolving credit, and labels the payment cap as an assumption.

### 5. High — Fairness ratios measure the adverse class
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:408-420`: Separates `adverse_selection_rate` (`yh == 1`) and `favourable_selection_rate` (`1 - adverse_selection_rate`, `yh == 0`) with counts and Wilson 95% CIs in `results/05_fairness_by_group.csv`.
  - `run_all.py:431-435, 467-472`: Evaluates both `outcome='adverse_default'` (`y_te, yh`) and `outcome='favourable_nondefault'` (`1 - y_te, 1 - yh`) in `results/05_fairness_metrics.csv:2-7` (e.g., `gender` DP ratio `0.8065` adverse vs. `0.9526` favourable; `age_group` `0.7183` vs. `0.9251`; `credit_limit_group` `0.2460` vs. `0.7607`).
  - `run_all.py:478-484`: `figures/fairness_by_group.png` plots both `favourable_selection_rate` and `adverse_selection_rate`.

### 6. High — Stability mixes input sensitivity with explainer randomness
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:287-338`: Separates four experiments on the identical 100 test clients (`sample`), fixed SHAP background, and fixed LIME training reference:
    - `input_noise` (`lines 304-316`): 10 replicates of 1% SD continuous noise clipped to training bounds (`NONNEG >= 0`, `AGE` rounded, `CATS` asserted unchanged at `line 313`), with **fixed** explainer seed (`SEED=42`) for both SHAP and LIME.
    - `explainer_seed` (`lines 317-321`): unperturbed `sample` across 5 seeds (`42..46`) for both SHAP (`rank_corr=1.0`, `L1=0.0`) and LIME.
    - `bootstrap_retrain` (`lines 322-337`): 5 bootstrap training resamples with fixed model seed (`42`) and fixed explainer seed (`42`), evaluating **both** SHAP and LIME.
    - `model_seed` (`lines 322-337`): fixed `X_tr` across 5 model seeds (`42..46`) and fixed explainer seed (`42`), evaluating **both** SHAP and LIME.
  - `run_all.py:294-301, 341-355`: Records `prediction_change`, `abs_prediction_change`, and `decision_changed` alongside explanation metrics; averages replicates per applicant first (`04_stability_by_applicant.csv`) and computes 1,000-resample applicant-bootstrap 95% CIs (`04_explanation_stability.csv`).

### 7. Medium — Counterfactual selection and failure reporting weaken the quality claims
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:567-596`: Evaluates both `example.final_cfs_df` (`dense`) and `example.final_cfs_df_sparse` (`sparse`), deduplicates via `seen`, revalidates every candidate with `validate_cf` and `p1 < THRESHOLD`, and logs all unique audited candidates in `results/06_candidate_audit.csv`.
  - `run_all.py:608-615`: Sorts accepted candidates by `(L1_dist_scaled, n_features_changed, p_default_after)` and records `rank` 1..k in `results/06_counterfactuals.csv` and rank-1 edits in `results/06_recommendations.txt`.
  - `run_all.py:597-605, 626-635, 667-668`: Distinguishes DiCE finite-search exhaustion (`status='no_cf_found'`) from unexpected exceptions (`status='error'`, raising `RuntimeError` if `errors > 0`), and reports requested (`30`), returned dense (`30`), returned sparse (`30`), unique (`34`), valid (`24`), applicant success (`9/10 = 0.9`), and unique candidate validity (`24/34 = 0.7059`) in `results/06_search_status.csv` and `results/summary.json`.

### 8. Medium — Wealth and legitimacy conclusions exceed the evidence
- **Verdict:** **FIXED** *(in code and regenerated `results/`; `README.md` rewritten in Part B)*
- **Evidence:**
  - `run_all.py:370-372`: Computes `credit_limit_group` terciles on `X_tr` (fixing test-set leakage from v1) and documents them as lender credit-access strata rather than measured income/wealth (`run_all.py:370, 653`).
  - `run_all.py:412-420`: Adds group sample sizes `n`, counts, and Wilson 95% CIs (`results/05_fairness_by_group.csv`).
  - `run_all.py:436-443`: Adds `results/05_risk_conditional_groups.csv` conditioned on `actual_outcome` and `model_score_quintile`, noting descriptive conditioning does not establish causal fairness.
  - `run_all.py:444-458`: Adds `results/05_group_attribution_distributions.csv` covering all 23 features (signed/unsigned means, quantiles, and 500-resample bootstrap CIs) for both SHAP and LIME on the matched 100-client cohort.
  - `run_all.py:463-477, 654`: Qualifies `SEX`/`AGE` removal as a descriptive ablation; under tuned thresholds, `age_group` EO diff actually increases (`0.0611 -> 0.0726`) and `credit_limit_group` DP diff increases (`0.2220 -> 0.2514`).

### 9. Medium — Chapter 2 promises explanation quality and computational behaviour that are absent
- **Verdict:** **FIXED**
- **Evidence:**
  - `run_all.py:44-46, 193, 217, 379, 607, 637-639`: Logs 12,710 per-explanation / per-applicant timings in `results/07_explanation_runtimes.csv` and summarizes them in `results/07_runtime_summary.csv`.
  - `run_all.py:195-196, 222-229, 636`: Logs 5,200 explanation-quality rows in `results/03_explanation_quality.csv` (SHAP reconstruction error; LIME `local_r2`, `weighted_rmse`, `reconstruction_error`, locality, and correlation MAE).
  - `run_all.py:271-285`: Adds `results/03_background_replacement_faithfulness.csv` comparing `top5` vs. `random5` background-feature replacement for both SHAP (`mean_abs_score_change` `0.2303` vs. `0.0952`) and LIME (`0.1988` vs. `0.0952`), explicitly noting off-distribution hybrid caveats.
  - `run_all.py:446-458`: Provides full aligned group attribution distributions (`results/05_group_attribution_distributions.csv`).

### 10. Medium — Validation and base-paper comparisons remain incomplete
- **Verdict:** **FIXED** *(minor caveat noted below)*
- **Evidence:**
  - `run_all.py:65-68, 103-138`: Implements 60/15/25 stratified train/validation/test splits across 5 seeds (`42..46`), saving `results/02_repeated_split_metrics.csv` (20 rows) and `results/02_model_performance_mean_std.csv`.
  - `run_all.py:84-89, 110`: Tunes classification thresholds exclusively on validation binary-default F1 (`0.05..0.95`, step `0.005`), leaving test sets untouched.
  - `run_all.py:113-122, 135`: Records validation and test Brier scores plus 10-bin calibration tables in `results/02_calibration_diagnostics.csv`, and relabels weighted outputs as `model default score` (`run_all.py:645`).
  - `run_all.py:92-100, 712`: Reports `average_precision` (explicitly defined as `sklearn.metrics.average_precision_score`) and `binary`/`macro`/`weighted` precision, recall, and F1.
  - `run_all.py:728`: Explicitly notes `"Protocol differs from base paper; no predictive improvement claim without aligned experiments."`
- **Minor caveat:** Validation data is used for threshold tuning and calibration diagnostics, not for hyperparameter selection or post-hoc probability recalibration (e.g., Platt/isotonic scaling). Consequently, weighted-model scores remain visibly shifted above observed default rates (e.g., XGBoost seed-42 test bin `(0.6, 0.7]` has `mean_score=0.6510` vs. `observed_default_rate=0.3690` in `results/02_calibration_diagnostics.csv:76`), though `00_protocol.json` explicitly disclaims calibrated-risk interpretation.

---

## Follow-Up Verification of Previously Spotted Bugs

All four bugs/subtleties spotted during the initial review of `run_all.py` have now been verified as **FIXED** in [run_all.py](file:///D:/BABU/project/run_all.py) and the regenerated `results/`:

1. **Contradictory `PAY_AMT1` range vs. validator cap when `PAY_AMT1 > max(0, BILL_AMT1) + 1000` — FIXED**
   - **Evidence:** `run_all.py:522-524, 537-541, 557, 567-576`; `results/06_recommendations.txt:3`; `results/00_protocol.json` (`affordability`).
   - Unified `payment_cap(row) = max(float(row.PAY_AMT1), max(0., float(row.BILL_AMT1)) + AFFORDABILITY_MARGIN)` is used identically in `ranges_for(row)` (`line 540`) and `validate_cf(row, candidate)` (`line 557`). Embedded regression test `self_check_counterfactual_constraints()` (`lines 568-576`) asserts consistency on a synthetic high-payment profile (`BILL_AMT1=100, PAY_AMT1=5000`) and confirms candidates exceeding the cap fail `payment_scenario_cap`.
2. **`ranges_for` omits `row.PAY_1` and allows `-1 -> 0` status regression — FIXED**
   - **Evidence:** `run_all.py:527-534, 541, 553, 577-585`; `results/06_recommendations.txt:4, 13`; `results/00_protocol.json` (`status_domain`).
   - Added `permitted_pay_statuses(row)` (`sorted({current} | {status for status in (-1, 0) if status <= current})`), shared by both `ranges_for(row)` (`line 541`) and `validate_cf` (`line 553`). No-consumption (`-2`) stays `{-2}`, paid-in-full (`-1`) stays `{-1}` (cannot regress to `0`), `0` allows `{-1, 0}`, and overdue statuses allow `{-1, 0, current}`. Embedded checks (`lines 577-585`) verify all four regimes and reject `-1 -> 0` with `'status_must_improve_or_stay'`. In the regenerated results, applicant `23069` (`PAY_1 = -1`) now keeps `PAY_1 = -1` and only edits `PAY_AMT1: 0 -> 1,269` (`results/06_recommendations.txt:13`).
3. **Deduplication before audit denominator mismatch — FIXED**
   - **Evidence:** `run_all.py:607-609, 624-627, 657-665, 686-703, 727`; `results/06_search_status.csv`; `results/summary.json`; `results/run_log.txt`.
   - Explicitly separates raw totals (`returned_dense=30`, `returned_sparse=30`, `returned_total=60`), first-occurrence deduplicated counts (`unique_dense=30`, `unique_sparse=8`, `unique_candidates=38`), `duplicate_candidates=22`, and `candidate_validity_numerator=27` / `candidate_validity_denominator=38` (`candidate_validity = 27/38 = 0.7105`), with runtime assertions `unique_candidates == len(audits)` and `len(cf_tab) == sum(a['valid'] for a in audits)` (`lines 688-689`) plus explicit `candidate_validity_definition` in `summary.json` and `candidate_accounting` in `00_protocol.json`.
4. **`bootstrap_retrain` class-weight carry-over — FIXED**
   - **Evidence:** `run_all.py:322-347`; `results/04_retraining_class_weights.csv:1-11`; `results/04_explanation_stability.csv:2-3`; `results/00_protocol.json` (`stability`).
   - Recomputes `resample_weight = negative_count / positive_count` from each retraining `target` (`lines 330-335`), passes `scale_pos_weight=resample_weight` to `XGBClassifier`, asserts equality, and logs all 10 retraining counts/weights to `results/04_retraining_class_weights.csv` (bootstrap weights `3.4543–3.5977` vs. `3.5203` on full `X_tr`). Regenerated `bootstrap_retrain` stability reflects the per-resample weights (SHAP rank corr `0.6384`, LIME `0.8079`).
