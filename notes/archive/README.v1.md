# Fair and Explainable AI for Financial Risk Management: SHAP, LIME and Counterfactual Analysis

Final-year project. It extends Chang et al. (2025), *Prediction of bank credit worthiness through credit risk analysis: an explainable machine learning study*, Annals of Operations Research 354:247–271. It implements "Flowchart 2: Proposed Framework".

## Dataset
UCI *Default of Credit Card Clients* (Taiwan, 2005): 30,000 clients, 23 features, 22.1% default rate. This is the same 30,000-record data used in the base paper (Kaggle mirror `praveengovi/credit-risk-classification-dataset`).
File: `data/credit_default.csv`. Source: https://archive.ics.uci.edu/dataset/350

## Run
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py          # full run, about 5-10 min
.venv\Scripts\python run_all.py --fast   # quick check
```
Outputs: `results/*.csv`, `results/summary.json`, `results/06_recommendations.txt`, `figures/*.png`.

## Pipeline (run_all.py)
| Step | What | Output |
|---|---|---|
| 1 Preprocessing | Clean undocumented EDUCATION/MARRIAGE codes, stratified 75/25 split, class-imbalance weighting | `01_dataset_summary.csv` |
| 2 Models | Logistic Regression, Decision Tree, Random Forest, XGBoost; accuracy, precision, recall, F1, ROC-AUC | `02_model_performance.csv` |
| 3 SHAP vs LIME | Global + local explanations of XGBoost; rank correlation, top-5 overlap, sign agreement on 100 test cases | `03_*.csv`, `shap_*.png`, `lime_local_example.png`, `shap_vs_lime_global.png` |
| 4 Stability | (a) 1% Gaussian input noise ×10 per case, (b) LIME re-runs with new seeds, (c) SHAP global ranking after bootstrap retraining | `04_explanation_stability.csv`, `stability_boxplot.png` |
| 5 Fairness | Gender, age group (<30, 30-45, >45), credit-limit tercile (income proxy); per-group accuracy/TPR/FPR, demographic parity, equalized odds; SHAP weight of SEX/AGE per group; comparison with a model trained without SEX and AGE | `05_*.csv`, `fairness_by_group.png` |
| 6 Counterfactuals | DiCE on 10 rejected applicants; only actionable features change (current repayment status, repayments, current bill, credit limit up to 2×); validity, sparsity, proximity | `06_counterfactuals.csv`, `06_recommendations.txt` |

## Key results (seed 42)
**Model performance (test set, 7,500 clients)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.680 | 0.369 | 0.631 | 0.465 | 0.716 |
| Decision Tree | 0.774 | 0.490 | 0.558 | 0.522 | 0.759 |
| Random Forest | 0.775 | 0.493 | 0.595 | 0.539 | 0.777 |
| XGBoost | 0.760 | 0.468 | 0.620 | 0.533 | 0.777 |

**SHAP vs LIME agreement:** mean Spearman rank correlation 0.45. Top-5 Jaccard overlap 0.43. Sign agreement on SHAP's top-5 features 0.47. The two methods agree only moderately. Both rank LIMIT_BAL, BILL_AMT1, PAY_AMT1/2 high. SHAP ranks current repayment status PAY_1 first, but LIME ranks it 5th.

**Stability**

| | Rank corr. under 1% noise | Top-5 retained | Same-input re-run | Bootstrap retrain (global) |
|---|---|---|---|---|
| SHAP | 0.869 | 0.847 | 1.000 (deterministic) | 0.768 |
| LIME | 0.902 | 0.916 | 0.952 | – |

**Fairness (XGBoost)**

| Attribute | DP diff | DP ratio | EO diff | DP diff without SEX/AGE | EO diff without SEX/AGE |
|---|---|---|---|---|---|
| Gender | 0.052 | 0.84 | 0.049 | 0.030 | 0.024 |
| Age group | 0.074 | 0.79 | 0.064 | 0.048 | 0.062 |
| Credit-limit group | 0.283 | 0.35 | 0.252 | 0.282 | 0.239 |

Removing SEX and AGE lowers the gender and age gaps. ROC-AUC drops only from 0.777 to 0.776. The large credit-limit gap stays, because credit limit is a strong legitimate risk signal and a wealth proxy. Disparity by wealth is the main fairness finding.

**Counterfactuals:** valid counterfactuals were found for 10 of 10 rejected applicants. Validity 100%, mean 1.8 features changed. Typical advice: clear the current overdue status (PAY_1 → paid on time) and raise the next repayment amount.

## Limitations
- LIMIT_BAL is a proxy for income. The dataset has no income field.
- Counterfactual repayment amounts can be large relative to the applicant's history. Tighter bounds or cost weights would make them more realistic.
- Single dataset and single seed. Repeat with several seeds for confidence intervals.
