# Fair and Explainable AI for Financial Risk Management: SHAP, LIME and Counterfactual Analysis

Final-year project. It extends Chang et al. (2025), *Prediction of bank credit worthiness through credit risk analysis: an explainable machine learning study*, Annals of Operations Research 354:247–271. It implements "Flowchart 2: Proposed Framework".

## Overview
Machine learning models predict credit default well, but a bare score does not tell an applicant, a loan officer or a regulator *why*. Explanation methods such as SHAP and LIME are widely used, yet they are rarely tested for stability or fairness, and they seldom say what could change the outcome. This project evaluates **five dimensions together on one model and one dataset**:

1. **Prediction**: Logistic Regression, Decision Tree, Random Forest and XGBoost, scored with accuracy, precision, recall, F1, ROC-AUC and PR-AUC.
2. **Explanation**: SHAP (global and local) compared with LIME (instance level) on the same model output, with agreement and local-fidelity measures.
3. **Stability**: how much explanations move under small input noise, LIME seed changes, and model retraining.
4. **Fairness**: group-wise performance and parity metrics by gender, age group and credit-limit group.
5. **Actionability**: counterfactual "hypothetical profile edits" under declared constraints (DiCE).

It ships as a reproducible analysis pipeline, a written report (chapters 3–6), and an interactive Streamlit app.

### Headline results (seed 42; 5-run mean ± SD from `results/`)
- XGBoost: ROC-AUC 0.778 ± 0.006, PR-AUC 0.554 ± 0.011. Decision threshold tuned on validation data only.
- SHAP vs LIME: rank correlation 0.3706, top-5 overlap (Jaccard) 0.3839, sign agreement on the top-5 features 0.8320. Both rank current repayment status (`PAY_1`) first and `LIMIT_BAL` second.
- Counterfactuals: valid hypothetical edits found for 9 of 10 flagged applicants; 27 of 38 unique candidates passed all constraint checks.
- Fairness: gaps by gender and age are small; the largest gap is between credit-limit groups. `LIMIT_BAL` is only a proxy because the dataset has no income field. These are disparity measurements, not a fairness guarantee.

### Quick start
```
git clone https://github.com/ChetnAditya/fair-explainable-ai-credit-risk.git
cd fair-explainable-ai-credit-risk
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt streamlit joblib
run_app.bat
```
Then open http://localhost:8501. The trained model is included in `models/`, so the app runs without retraining.

## Dataset
UCI *Default of Credit Card Clients* (Taiwan, 2005): 30,000 clients, 23 features, 0.2212 (22.12%) default rate (`01_dataset_summary.csv`). Stratified 60/15/25 split gives 18,000 training, 4,500 validation, and 7,500 test records. This is the same 30,000-record dataset used in the base paper (Kaggle mirror `praveengovi/credit-risk-classification-dataset`).
File: `data/credit_default.csv`. Source: https://archive.ics.uci.edu/dataset/350

## Run
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt streamlit joblib
run_pipeline.bat            # full analysis, about 20 min -> results/, figures/
run_pipeline.bat --fast     # quick check -> results_fast/, figures_fast/ (never overwrites full results)
.venv\Scripts\python export_model.py   # rebuild models/ for the app
run_app.bat                 # interactive app at http://localhost:8501
.venv\Scripts\python app\tests\test_core.py   # app core self-tests
```
Outputs: `results/*.csv`, `results/00_protocol.json`, `results/summary.json`, `results/06_recommendations.txt`, `results/run_log.txt`, `figures/*.png`.

## Project structure
| Path | Contents |
|---|---|
| `run_all.py` | Full research pipeline (models, SHAP/LIME, stability, fairness, counterfactuals) |
| `export_model.py` | Rebuilds the seed-42 XGBoost used by the app into `models/` |
| `app/` | Streamlit app: `Home.py`, `pages/1-6`, shared `core.py`, `ui.py`, `tests/`, build contract `SPEC.md` |
| `data/` | UCI Default of Credit Card Clients dataset (30,000 rows) |
| `models/` | Exported model, threshold metadata, SHAP background, train/test samples |
| `results/`, `figures/` | Full-run tables and charts cited in the report |
| `report/` | Report chapters 3-6 and unified `references.md` (Chapter 2 is in `references/`) |
| `references/` | Source PDFs: Chapter 2 literature review, Chang et al. 2025 base paper, Yeo et al. 2025 survey, framework flowchart |
| `notes/paper_text/` | Extracted text of the three PDFs |
| `notes/paper_summaries/` | Structured summaries of the base paper and the survey |
| `notes/reviews/` | Code, results and report review findings and the fix changelog |
| `notes/archive/` | First-version code/README and agent logs |

## Interactive app
Seven pages: Home, Applicant Assessment (score, SHAP vs LIME with reliability diagnostics), What-If counterfactuals (hypothetical profile edits under the analysis constraints), Model Performance, Global Explainability, Explanation Stability, Fairness Audit. Research prototype, not a lending decision tool.

## Pipeline (`run_all.py`)
| Step | What | Output |
|---|---|---|
| 1 Preprocessing | Fold undocumented `EDUCATION`/`MARRIAGE` codes, stratified 60/15/25 train/val/test split across 5 seeds (`42–46`), class-imbalance weighting | `01_dataset_summary.csv` |
| 2 Models | Logistic Regression, Decision Tree, Random Forest, XGBoost; validation F1-tuned thresholds, validation/test Brier & calibration bins, accuracy, binary/macro/weighted precision/recall/F1, ROC-AUC, PR-AUC (average precision), 5-seed mean ± SD | `02_model_performance.csv`, `02_repeated_split_metrics.csv`, `02_model_performance_mean_std.csv`, `02_calibration_diagnostics.csv` |
| 3 SHAP vs LIME | Probability-output interventional TreeSHAP vs observed-neighbourhood LIME (local-mean-centered contributions) on 100 test cases; agreement, local $R^2$/RMSE/reconstruction error, top-5 vs random-5 background replacement, timings | `03_*.csv`, `07_*.csv`, `shap_*.png`, `lime_local_example.png`, `shap_vs_lime_global.png` |
| 4 Stability | Separated experiments on identical 100 clients: `input_noise` (1% continuous SD ×10, fixed seed), `explainer_seed` (5 seeds), `bootstrap_retrain` (5 resamples, fixed seeds), `model_seed` (5 seeds); applicant-bootstrap 95% CIs and prediction/decision changes | `04_*.csv`, `stability_boxplot.png` |
| 5 Fairness | Gender, age group (`<30`, `30-45`, `>45`), training-tercile `credit_limit_group` (proxy for granted credit access); favourable non-default & adverse default selection, Wilson 95% CIs, risk-conditional outcomes, SHAP & LIME group attribution distributions, descriptive `SEX`/`AGE` ablation | `05_*.csv`, `fairness_by_group.png` |
| 6 Counterfactuals | DiCE hypothetical profile edits on 10 rejected applicants (`BILL_AMT1`, `PAY_AMT1`, `PAY_1` only; history & `LIMIT_BAL` immutable; status keeps current or improves to `-1`/`0`; assumed payment cap `max(observed PAY_AMT1, max(BILL_AMT1,0)+1,000)` NT$); dense+sparse audit, validation, scaled L1 ranking | `06_counterfactuals.csv`, `06_candidate_audit.csv`, `06_search_status.csv`, `06_recommendations.txt` |

## Key results

**Model performance (seed 42 test set, 7,500 clients; weighted model default scores)**

| Model | Threshold | Accuracy | Precision (bin) | Recall (bin) | F1 (bin) | F1 (macro) | ROC-AUC | PR-AUC (AP) | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.580 | 0.7864 | 0.5182 | 0.4895 | 0.5034 | 0.6837 | 0.7171 | 0.5005 | 0.2087 |
| Decision Tree | 0.575 | 0.7787 | 0.4997 | 0.5244 | 0.5118 | 0.6843 | 0.7542 | 0.5122 | 0.1909 |
| Random Forest | 0.475 | 0.7632 | 0.4730 | 0.6184 | 0.5361 | 0.6885 | 0.7757 | 0.5517 | 0.1762 |
| XGBoost | 0.655 | 0.8051 | 0.5727 | 0.4678 | 0.5149 | 0.6965 | 0.7737 | 0.5521 | 0.1776 |

**Model performance over 5 seeds (seeds 42–46, descriptive mean ± sample SD)**

| Model | Threshold | Accuracy | Precision (bin) | Recall (bin) | F1 (bin) | F1 (macro) | ROC-AUC | PR-AUC (AP) | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.5840 ± 0.0156 | 0.7946 ± 0.0085 | 0.5431 ± 0.0262 | 0.4714 ± 0.0306 | 0.5035 ± 0.0092 | 0.6870 ± 0.0045 | 0.7208 ± 0.0083 | 0.4980 ± 0.0100 | 0.2072 ± 0.0018 |
| Decision Tree | 0.5810 ± 0.0531 | 0.7820 ± 0.0090 | 0.5079 ± 0.0193 | 0.5290 ± 0.0245 | 0.5177 ± 0.0115 | 0.6884 ± 0.0077 | 0.7512 ± 0.0061 | 0.5104 ± 0.0092 | 0.1895 ± 0.0012 |
| Random Forest | 0.5310 ± 0.0472 | 0.7843 ± 0.0127 | 0.5145 ± 0.0272 | 0.5599 ± 0.0543 | 0.5339 ± 0.0161 | 0.6967 ± 0.0076 | 0.7782 ± 0.0054 | 0.5524 ± 0.0097 | 0.1749 ± 0.0011 |
| XGBoost | 0.5550 ± 0.0614 | 0.7798 ± 0.0181 | 0.5078 ± 0.0415 | 0.5667 ± 0.0640 | 0.5317 ± 0.0130 | 0.6937 ± 0.0073 | 0.7777 ± 0.0056 | 0.5536 ± 0.0109 | 0.1753 ± 0.0019 |

PR-AUC (`average_precision`) is sklearn's non-interpolated step-weighted precision-recall area for the positive default class (`00_protocol.json`). Weighted-model outputs are model default scores rather than calibrated probabilities (validation Brier for seed-42 XGBoost: `0.1763`).

**SHAP vs LIME agreement, quality, and runtime (100 test cases, seed 42 XGBoost)**
- **Descriptive agreement** (`03_shap_vs_lime_agreement.csv`): mean Spearman rank correlation `0.3706` (SD `0.1794`), top-5 Jaccard overlap `0.3839` (SD `0.1459`), top-5 sign agreement `0.8320` (SD `0.1651`). Both explain `predict_proba[:, 1]`, but against different references (64-row global training background for SHAP vs kernel-weighted local mean for LIME).
- **Global rankings** (`03_global_importance_shap_vs_lime.csv`): both rank `PAY_1` 1st (`0.0900` SHAP, `0.0569` LIME) and `LIMIT_BAL` 2nd (`0.0554` SHAP, `0.0244` LIME); `BILL_AMT1` is 3rd for SHAP (`0.0427`) vs 5th for LIME (`0.0189`), while LIME ranks `PAY_2` 3rd (`0.0237`, SHAP 13th) and `PAY_3` 4th (`0.0191`, SHAP 8th).
- **Local quality & faithfulness** (`03_explanation_quality.csv`, `03_background_replacement_faithfulness.csv`, `07_runtime_summary.csv`): SHAP reconstruction error averages `5.49e-08` (all `< 1e-5`); LIME achieves mean weighted local $R^2$ `0.6507` (min `0.1899`, max `0.9130`), weighted RMSE `0.1000`, reconstruction error `0.0697`, `1955.2` effective neighbours, and continuous correlation MAE `0.1187`. Replacing top-5 vs random-5 features with background values yields mean $|\Delta\text{score}|$ of `0.2303` vs `0.0952` (SHAP) and `0.1988` vs `0.0952` (LIME). Mean per-client runtime in `comparison` is `0.0227` s (SHAP) and `0.0390` s (LIME).

**Stability (100 test clients; mean and 95% applicant-bootstrap CI, `04_explanation_stability.csv`)**

| Experiment | Method | Rank corr. (95% CI) | Top-5 retained | Attribution L1 | Abs. pred. change | Decision flip rate |
|---|---|---|---|---|---|---|
| `input_noise` (1% SD, fixed seed) | SHAP | 0.8737 (0.8548–0.8914) | 0.8588 | 0.1084 | 0.0480 | 0.0270 |
| `input_noise` (1% SD, fixed seed) | LIME | 0.8491 (0.8323–0.8631) | 0.8380 | 0.0786 | 0.0480 | 0.0270 |
| `explainer_seed` (5 seeds, fixed input) | SHAP | 1.0000 (1.0000–1.0000) | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| `explainer_seed` (5 seeds, fixed input) | LIME | 0.8895 (0.8750–0.9015) | 0.8756 | 0.0607 | 0.0000 | 0.0000 |
| `bootstrap_retrain` (5 resamples) | SHAP | 0.6384 (0.6191–0.6563) | 0.7124 | 0.2401 | 0.0567 | 0.0220 |
| `bootstrap_retrain` (5 resamples) | LIME | 0.8079 (0.7918–0.8227) | 0.7824 | 0.0938 | 0.0567 | 0.0220 |
| `model_seed` (5 model seeds) | SHAP | 0.8558 (0.8441–0.8671) | 0.8816 | 0.0995 | 0.0214 | 0.0100 |
| `model_seed` (5 model seeds) | LIME | 0.9608 (0.9540–0.9666) | 0.9396 | 0.0240 | 0.0214 | 0.0100 |

**Fairness (seed-42 XGBoost at threshold `0.655`; ablation without `SEX`/`AGE` at threshold `0.580`)**

| Attribute | Outcome | DP diff | DP ratio | EO diff | DP diff (no `SEX`/`AGE`) | EO diff (no `SEX`/`AGE`) |
|---|---|---|---|---|---|---|
| Gender | Favourable (non-default) | 0.0396 | 0.9526 | 0.0352 | 0.0276 | 0.0220 |
| Gender | Adverse (default) | 0.0396 | 0.8065 | 0.0352 | 0.0276 | 0.0220 |
| Age group | Favourable (non-default) | 0.0629 | 0.9251 | 0.0611 | 0.0550 | 0.0726 |
| Age group | Adverse (default) | 0.0629 | 0.7183 | 0.0611 | 0.0550 | 0.0726 |
| Credit-limit group | Favourable (non-default) | 0.2220 | 0.7607 | 0.2715 | 0.2514 | 0.2747 |
| Credit-limit group | Adverse (default) | 0.2220 | 0.2460 | 0.2715 | 0.2514 | 0.2747 |

Across `05_fairness_by_group.csv`, low-credit-limit clients (`n = 2,741`) have an observed default rate of `0.2948` and favourable non-default selection rate of `0.7056`, compared with `0.2009` / `0.8403` for mid (`n = 2,329`) and `0.1576` / `0.9276` for high (`n = 2,430`) credit limits. Because `LIMIT_BAL` reflects lender-granted credit access and prior credit policy rather than measured income, this disparity reflects credit-limit stratification rather than direct income measurement. Removing `SEX` and `AGE` changes test ROC-AUC from `0.7737` to `0.7728` and slightly lowers gender DP/EO gaps, while `age_group` EO diff rises (`0.0611` to `0.0726`) and `credit_limit_group` DP diff rises (`0.2220` to `0.2514`); proxy correlations remain (`05_fairness_metrics.csv`, `05_risk_conditional_groups.csv`).

**Counterfactual hypothetical profile edits (`summary.json`, `06_counterfactuals.csv`, `06_search_status.csv`, `06_recommendations.txt`)**
- Valid hypothetical profile edits were found for **9 of 10** (`0.9` / `90%`) sampled rejected applicants (`1` `no_cf_found` in finite search, which does not establish infeasibility; `0` errors).
- Across `30` requested candidates (`30` dense and `30` sparse returned; `60` total raw rows, `38` deduplicated unique profiles—`30` dense, `8` sparse—and `22` duplicates), `27` unique candidates passed all constraint and threshold checks (`candidate_validity = 27/38 = 0.7105`), with mean `1.7778` features changed, mean scaled L1 proximity `0.9866`, and mean DiCE search runtime `3.0237` s/applicant.
- Edits vary only `BILL_AMT1`, `PAY_AMT1`, and `PAY_1` (`-1` = paid in full, `0` = revolving credit; current status may stay unchanged or improve to `-1`/`0`, `-1` cannot regress to `0`, and `-2` stays unchanged) while keeping older history, demographics, and `LIMIT_BAL` fixed, subject to bill-reduction coverage by incremental payment and an assumed cap of `max(observed PAY_AMT1, max(BILL_AMT1, 0) + 1,000)` NT$. These are hypothetical profile edits under the trained model, not loan approvals or verified future recourse.

## Limitations
- `LIMIT_BAL` is a proxy for granted credit access and lender policy, not measured applicant income; the dataset has no income or expense fields.
- Weighted-model outputs (`class_weight='balanced'` / `scale_pos_weight`) are uncalibrated default scores (`02_calibration_diagnostics.csv`), and experimental protocols differ from Chang et al. (2025), so predictive metrics are not directly comparable without aligned tuning.
- Counterfactual outputs are hypothetical profile edits constrained by an assumed payment cap (`max(observed PAY_AMT1, max(BILL_AMT1, 0) + 1,000)` NT$) and lack causal or temporal state-transition verification; one applicant (`14588`) had no valid candidate found within finite search.
- Background-replacement faithfulness hybrids can lie off-distribution, and repeated 5-seed splits overlap on the same 30,000-client Taiwanese dataset.
