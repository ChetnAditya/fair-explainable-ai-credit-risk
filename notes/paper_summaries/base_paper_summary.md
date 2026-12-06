# Summary of Base Paper: Chang et al. (2025)

**Citation:** Chang, V., Xu, Q. A., Akinloye, S. H., Benson, V., & Hall, K. (2025). *Prediction of bank credit worthiness through credit risk analysis: an explainable machine learning study*. **Annals of Operations Research**, 354:247–271. https://doi.org/10.1007/s10479-024-06134-x (Received: 24 March 2023 / Accepted: 20 June 2024 / Published online: 8 July 2024).

---

## 1. Dataset Details

- **Source cited:** Kaggle (`https://www.kaggle.com/datasets/praveengovi/credit-risk-classification-dataset`).
- **Sample size:** **30,000** bank client/account records (Table 1 reports `Count = 30,000` for every continuous/ordinal feature).
- **Geography & currency discrepancy in the paper:** Sections 4.1 and 4.2 describe the dataset as loan default cases across different banks in the **United Kingdom** and report credit limits in **pounds (£)** (`£167,484.30` mean, `£10,000` to `£1,000,000` range). However, Appendix A explicitly defines `BILL_AMT1`–`BILL_AMT6` and `PAY_AMT1`–`PAY_AMT6` as amounts **"in NT dollar"** for **April to September 2005**—confirming this is the UCI *Default of Credit Card Clients* (Taiwan, 2005) dataset.
- **Target distribution (Section 4.2):**
  - Non-defaults: **over 22,500 (75%)** of transactions did not have loan defaults.
  - Defaults: **well over 7,000** out of 30,000 transactions resulted in loan defaults.
  - Demographic default likelihoods reported in Section 5.1: male customers had a **14%** likelihood of defaulting vs. **9%** for female customers; customers aged **18 to 33** were the most likely to default, while those aged **54 and older** were the least likely.
- **Features described:**
  - **Demographics / Credit Limit:** `LIMIT_BAL` (credit limit, individual + supplementary credit), `SEX` (gender), education level, marital status, `AGE` (in years). *(Note: Section 4.3 states features were anonymized as `X1` to `X20` in the feature importance plots for privacy, though original column names are used throughout the text and Table 1.)*
  - **Repayment Status (`PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`):** Six monthly repayment statuses from September 2005 (`PAY_0`) back to April 2005 (`PAY_6`). Scale (Appendix A): `-2` = no consumption; `-1` = paid in full; `0` = use of revolving credit; `1` = 1-month payment delay; `2` = 2-month delay; …; `8` = 8+ months delay.
  - **Bill Statements (`BILL_AMT1`–`BILL_AMT6`):** Monthly bill statement amount (NT dollar) from September (`BILL_AMT1`) to April 2005 (`BILL_AMT6`).
  - **Previous Payments (`PAY_AMT1`–`PAY_AMT6`):** Monthly payment amount (NT dollar) from September (`PAY_AMT1`) to April 2005 (`PAY_AMT6`).

### Exact Descriptive Statistics (Table 1)

| Feature | Count | Mean | SD | Min | Max |
|---|---:|---:|---:|---:|---:|
| `LIMIT_BAL` | 30,000 | 167,484.3 | 129,747.7 | 10,000 | 1,000,000 |
| `AGE` | 30,000 | 35.4855 | 9.217904 | 21 | 79 |
| `PAY_0` | 30,000 | -0.0167 | 1.123802 | -2 | 8 |
| `PAY_2` | 30,000 | -0.1338 | 1.197186 | -2 | 8 |
| `PAY_3` | 30,000 | -0.1662 | 1.196868 | -2 | 8 |
| `PAY_4` | 30,000 | -0.2207 | 1.169139 | -2 | 8 |
| `PAY_5` | 30,000 | -0.2662 | 1.133187 | -2 | 8 |
| `PAY_6` | 30,000 | -0.2911 | 1.149988 | -2 | 8 |
| `BILL_AMT1` | 30,000 | 51,223.33 | 73,635.86 | -165,580 | 964,511 |
| `BILL_AMT2` | 30,000 | 49,179.08 | 71,173.77 | -69,777 | 983,931 |
| `BILL_AMT3` | 30,000 | 47,013.15 | 69,349.39 | -157,264 | 1,664,089 |
| `BILL_AMT4` | 30,000 | 43,262.95 | 64,332.86 | -170,000 | 891,586 |
| `BILL_AMT5` | 30,000 | 40,311.4 | 60,797.16 | -81,334 | 927,171 |
| `BILL_AMT6` | 30,000 | 38,871.76 | 59,554.11 | -339,603 | 961,664 |
| `PAY_AMT1` | 30,000 | 5,663.581 | 16,563.28 | 0 | 873,552 |
| `PAY_AMT2` | 30,000 | 5,921.164 | 23,040.87 | 0 | 1,684,259 |
| `PAY_AMT3` | 30,000 | 5,225.682 | 17,606.96 | 0 | 896,040 |
| `PAY_AMT4` | 30,000 | 4,826.077 | 15,666.16 | 0 | 621,000 |
| `PAY_AMT5` | 30,000 | 4,799.388 | 15,278.31 | 0 | 426,529 |
| `PAY_AMT6` | 30,000 | 5,215.503 | 17,777.47 | 0 | 528,666 |

*(Note: Section 4.2 prose rounds a few figures slightly differently, e.g., `PAY_0` = `-0.016`, `PAY_AMT1` SD = `16,563.87`, `PAY_AMT6` mean = `5,215.53`, `AGE` SD = `9.21`.)*

---

## 2. Preprocessing & Experimental Protocol

1. **Missing values:** "There were no missing values found." (No cleaning of undocumented `EDUCATION` or `MARRIAGE` codes is reported.)
2. **Categorical encoding:** "All categorical variables were translated to numeric equivalents, with a unique number given to each category."
3. **Scaling:** Z-score standardization applied to the whole dataset, "only required for the logistic regression."
4. **Class imbalance handling:** "Owing to time and technology restrictions, a **random over-sampling** strategy was used for the target variable" (SMOTE, KNN, and Tomek Links were mentioned but not used).
5. **Train/test split & CV:**
   - Randomly divided into a **75% training / 25% test split** *(written in Section 4.1 immediately after random over-sampling, creating potential train/test leakage if over-sampling was applied before splitting)*.
   - **Stratified 5-fold cross-validation** used to select the highest-performing model for each class (Section 4.3).
6. **Hyperparameter & threshold optimization:**
   - Due to computational/temporal constraints, grid search and threshold tuning were performed **only on the two top models**: **Random Forest** and **Gradient Boosting** (selected by F1 score and Precision-Recall AUC).
   - Discrimination thresholds were tuned (rather than using the default `0.50`) to maximize F1 score while considering the queue rate:
     - **Fig. 1 illustration:** threshold = **`0.28`**, queue rate = **`0.21`** (top 21% flagged as risky).
     - **Gradient Boosting optimal threshold:** **`0.27`**.
     - **Random Forest optimal threshold:** **`0.25`**.
   - Section 5.1 states that hyperparameter/threshold optimization enabled Gradient Boosting to beat Random Forest with **"the F1-score increasing by 2.7%"**.

---

## 3. Models Evaluated and Exact Reported Metrics

All 10 classifiers reported in **Table 2** (Section 4.3, p. 261), plus exact higher-precision values reported in the accompanying prose:

| Algorithm | Precision | Recall | F1 Score | Accuracy | AUC (PR-AUC*) | Prose / Extra Exact Numbers Reported |
|---|---:|---:|---:|---:|---:|---|
| **Logistic Regression** | 0.61 | 0.78 | 0.68 | 0.78 | 0.50 | "over 70% accuracy" (Sec. 5.1) |
| **Decision Tree** | 0.80 | 0.81 | 0.80 | 0.81 | 0.66 | Recall `81%`, joint highest F1 (`80%`) |
| **KNN** | 0.70 | 0.75 | 0.71 | 0.75 | 0.54 | — |
| **Random Forest** | 0.81 | 0.82 | 0.80 | 0.82 | 0.66 | Accuracy **`82.39%`**, AUC **`0.6587`**, Precision `81%`, Recall `82%`, F1 `80%`; tuned threshold **`0.25`** |
| **Naïve Bayes** | 0.74 | 0.39 | 0.39 | 0.39 | 0.56 | — |
| **LGBM** | 0.77 | 0.79 | 0.78 | 0.79 | 0.63 | — |
| **ADABoost** | 0.81 | 0.82 | 0.79 | 0.82 | 0.64 | Accuracy **`82.11%`**, Precision `81%`, Recall `82%`, F1 `79%` |
| **Gradient Boost** | 0.81 | 0.82 | 0.80 | 0.82 | 0.66 | **Best overall:** Accuracy **`82.49%`**, AUC **`0.6605`**, Precision `81%`, Recall `82%`, F1 `80%`; tuned threshold **`0.27`** |
| **LDA** | 0.80 | 0.81 | 0.78 | 0.81 | 0.61 | Recall `81%` |
| **MLP** | 0.72 | 0.74 | 0.73 | 0.74 | 0.59 | — |

*\*Note on AUC & metrics:* Section 3.2 mentions ROC-AUC curves, but Section 4.3 explicitly states the AUC metric evaluated is **Precision-Recall (PR) AUC** (`0.6605` for Gradient Boost, `0.6587` for Random Forest, and `> 0.5` across models). Also note that the reported Precision/Recall/F1/Accuracy values (`0.78`–`0.82`) reflect weighted/macro averaging or evaluation on oversampled data rather than minority-class default F1 on the raw imbalanced split.

---

## 4. XAI Methods Used and Top Features Found

### Methods Actually Applied in Results (Section 4)
1. **Correlation Matrix Heatmap (Fig. 3, Sec. 4.2.1):** Pairwise Pearson/linear correlations across features and with `default`.
   - `PAY`-related features correlate moderately with each other (late payers remain late).
   - `BILL_AMT` features correlate highly with each other.
   - `PAY_AMT` features are relatively less correlated with each other.
   - **Correlation ordering with `default`:** `PAY`-related features > `BILL_AMT`-related features > `AGE` > `PAY_AMT`-related features and `LIMIT_BAL`.
2. **Global Feature Importance Ranking Plots (Figs. 4 & 5, Sec. 4.3):** Model-intrinsic feature importance extracted for the two best classifiers (**Gradient Boost** and **Random Forest**), anonymized in plots as `X1`–`X20`.
3. **Discrimination Threshold Plots (Figs. 1, 4, 5, Sec. 3.2.1 & 4.3):** Visualizing precision, recall, F1, and queue rate across probability thresholds (`0.27` for GB, `0.25` for RF).

*(Important gap: Although Sections 5.2 and 5.3 discuss **SHAP values** and **partial dependence plots** as part of the proposed conceptual framework for global and borrower-level explanations, **no SHAP, LIME, PDP, or local instance-level explanation outputs are actually computed or reported in Section 4**.)*

### Top Features Found (Section 4.3)
- **Both Gradient Boost and Random Forest** produce similar importance orderings:
  1. **`PAY_0`** (September 2005 repayment status) and **`PAY_2`** (August 2005 repayment status) are the top two predictors in both models, with the most recent month (`PAY_0`) far exceeding other features.
  2. **Exact `PAY` ranking:** `PAY_0` > `PAY_2` > `PAY_3` > `PAY_4` > `PAY_5` > `PAY_6` — the last three months of repayment status are the most important features overall.
- **Full feature-group ranking for Gradient Boosting:**
  1. **Repayment status (`PAY_0`–`PAY_6`)** — highest contribution.
  2. **Overdraft / credit limit (`LIMIT_BAL`)** — second highest.
  3. **Monthly repayment amount (`PAY_AMT1`–`PAY_AMT6`)** — ranked higher than bill amounts.
  4. **Monthly bill amount (`BILL_AMT1`–`BILL_AMT6`)**.
  5. **Gender (`SEX`)** — scored **"near zero and representing almost irrelevant."**

---

## 5. Limitations Stated by the Authors

From **Section 4.5** (and supporting remarks in Sections 4.1, 4.3, 5.1, and 5.2):
1. **Insufficient features / limited dimensionality (Sec. 4.5):** The dataset lacked enough features to capture richer hidden feature interactions and improve predictive accuracy.
2. **Limited preprocessing and feature engineering (Sec. 4.5):** More preprocessing and feature engineering could have improved performance, but lack of appropriate features slowed the process.
3. **No future profit estimation (Sec. 4.5):** Estimating future profits was outside the scope of the study despite being critical to banking decisions.
4. **Time, computational, and technology constraints (Sec. 4.1 & 4.3):**
   - Forced reliance on basic **random over-sampling** instead of SMOTE, KNN, or Tomek Links (Sec. 4.1).
   - Prevented hyperparameter tuning for all 10 models; only Random Forest and Gradient Boosting were tuned (Sec. 4.3).
5. **Class imbalance, overfitting, and binary framing (Sec. 5.1):** Unbalanced data complicates modeling and raises overfitting concerns; additionally, creditworthiness is a continuous spectrum rather than a pure binary decision.
6. **Unstandardized XAI definitions & stakeholder evaluation (Sec. 5.2):** Open theoretical questions remain on how to define and measure "transparency," "explainability," and "responsibility," and how understandable explanations are to different stakeholder audiences.

---

## 6. Future Work Stated by the Authors

From **Section 5.4** (Recommendations) and **Sections 4.3, 5.1, 5.2**:
1. **Richer datasets and feature engineering (Sec. 5.4 #1 & #3):** Perform analysis on datasets with many more features (e.g., monthly transactional account information) to support feature engineering and optimal subset selection.
2. **More advanced imbalance handling (Sec. 5.1):** Apply advanced resampling/testing techniques such as **SMOTE** on imbalanced credit datasets.
3. **Profit-function-based model evaluation (Sec. 4.3 & 4.5):** Evaluate models using a profit function weighing TP (profit) against FP (cost) to jointly optimize accuracy and recall.
4. **Deep learning + XAI blended architectures (Sec. 5.4 #4):** Investigate deep learning models paired with XAI in a blended approach to retain predictive performance while overcoming neural network opacity.
5. **Expanded XAI frameworks & measurement (Sec. 5.2 & 5.4 #2):** Combine global and local explanations (e.g., SHAP, partial dependence plots) in complex financial data analysis, and develop theoretical/empirical measures of transparency, explainability, responsibility, and stakeholder understandability.

---

## 7. What Our Project (`README.md`) Must Compare Against to Show Improvement

Comparing `README.md` against Chang et al. (2025) highlights both **direct metric/methodological comparisons** needed and **new XAI, fairness, stability, and recourse capabilities** where our project advances beyond the base paper:

### A. Predictive Performance & Metric Alignment
| Dimension | Chang et al. (2025) Baseline | Our Project (`README.md`) | What We Must Compare / Align |
|---|---|---|---|
| **Models** | 10 models; top 2: **Gradient Boost** & **Random Forest**; also **Decision Tree**, **Logistic Regression**, **LGBM**, **AdaBoost**, **KNN**, **NB**, **LDA**, **MLP** | 4 models: **Logistic Regression**, **Decision Tree**, **Random Forest**, **XGBoost** | Compare our XGBoost & RF directly against Chang et al.'s Gradient Boost (`82.49%` Acc, `0.80` F1, `0.6605` PR-AUC) and RF (`82.39%` Acc, `0.80` F1, `0.6587` PR-AUC), plus LR and DT. |
| **AUC Metric** | **PR-AUC** (`0.6605` GB, `0.6587` RF, `0.50` LR, `0.66` DT) | **ROC-AUC** (`0.777` XGBoost & RF, `0.759` DT, `0.716` LR) | **Must compute & report PR-AUC alongside ROC-AUC** (and vice versa) so the AUC comparison against `0.6605` is strictly apples-to-apples. |
| **Classification Metrics** | Precision `0.81`, Recall `0.82`, F1 `0.80`, Acc `82.49%` (GB, likely weighted/oversampled) | Default-class F1 `0.539` (RF), `0.533` (XGB), Acc `0.775` / `0.760` | Clarify averaging scheme (binary default class vs. weighted/macro) and report both so our numbers are not misread as lower than Chang et al.'s `0.80` F1. |
| **Threshold & CV** | Stratified 5-fold CV + threshold tuning (`0.27` GB, `0.25` RF; `+2.7%` F1) | Single stratified 75/25 split (seed 42), default threshold | Compare threshold-tuned XGBoost/RF (and multi-seed / 5-fold CV) against Chang et al.'s `0.27`/`0.25` tuned thresholds and single-seed limitation. |

### B. Preprocessing & Leak-Free Methodology
- **Data cleaning:** Chang et al. did not clean undocumented `EDUCATION`/`MARRIAGE` codes; our project explicitly cleans them.
- **Imbalance without leakage:** Chang et al. used **random over-sampling** (and may have applied it prior to the 75/25 split); our project uses a **stratified 75/25 split** + **class-imbalance weighting**, avoiding synthetic/duplicate sample leakage into the test set. We should explicitly benchmark class-weighting vs. random over-sampling on the same stratified test set.

### C. Explainability Depth (Global-Only vs. Multi-Method Local + Global)
- Chang et al. only reported **global feature importance** (`PAY_0`, `PAY_2` > `LIMIT_BAL` > `PAY_AMT` > `BILL_AMT` > `SEX`) and mentioned SHAP/PDPs only conceptually.
- Our project computes **both SHAP and LIME** (global + local on 100 test cases) and must compare:
  1. **Feature ranking alignment:** Does SHAP (`PAY_1` 1st, `LIMIT_BAL`, `BILL_AMT1`, `PAY_AMT1/2`) corroborate Chang et al.'s global ranking (`PAY_0` 1st), whereas LIME (`PAY_1` 5th) diverges?
  2. **Inter-method disagreement:** Quantify why relying on a single explanation method is insufficient (Spearman `0.45`, top-5 Jaccard `0.43`, sign agreement `0.47`).

### D. Explanation Stability (Absent in Chang et al.)
- Chang et al. did not test whether explanations remain consistent under input perturbations or model resampling.
- Our project adds quantitative stability metrics (**1% Gaussian noise:** SHAP `0.869` rank corr / `0.847` top-5 retained vs. LIME `0.902` / `0.916`; **re-run determinism:** `1.000` vs. `0.952`; **bootstrap retraining:** SHAP `0.768`), showing an essential reliability check missing from the base paper.

### E. Algorithmic Fairness & Proxy-Bias Auditing (Absent in Chang et al.)
- Chang et al. observed `SEX` had near-zero feature importance and reported descriptive default rates (`14%` male vs. `9%` female; age `18–33` highest), assuming low importance implied fairness.
- Our project proves why low `SEX` importance is **not** sufficient for fairness:
  - Baseline XGBoost exhibits **DP diff `0.052` / EO diff `0.049`** (Gender), **`0.074` / `0.064`** (Age group), and **`0.283` / `0.252`** (Credit-limit tercile).
  - Dropping `SEX` and `AGE` cuts gender/age gaps (`0.052 → 0.030` DP diff; `0.074 → 0.048` DP diff) with virtually zero ROC-AUC cost (`0.777 → 0.776`), yet **credit-limit (wealth-proxy) disparity persists (`0.283 → 0.282`)**.

### F. Actionable Counterfactual Recourse (Absent in Chang et al.)
- Chang et al. cited legal requirements for adverse action notices (GDPR / fair lending laws) but gave rejected applicants no actionable recourse.
- Our project adds **DiCE counterfactuals** on 10 rejected applicants (**100% validity**, **1.8 mean features changed**, constrained to actionable features like `PAY_1` and repayment amounts), demonstrating how to fulfill the regulatory transparency goal Chang et al. left unimplemented.
