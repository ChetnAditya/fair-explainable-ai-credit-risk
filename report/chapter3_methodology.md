# Chapter 3: Methodology

## I. Framework Overview

This study evaluates predictive performance, explanation behaviour, group disparities and hypothetical changes to a credit-default prediction within a common experimental framework. It extends the comparative setting of Chang et al. [10] by applying SHAP, LIME, stability assessment, fairness analysis and constrained counterfactual search to the same principal model. The contribution lies in their joint evaluation rather than in a new explanation algorithm. The experimental design follows the distinction between predictive discrimination, explanation fidelity and group fairness established in the literature review [4], [5], [12], [23], [24].

Table 3.1 maps the operational sequence of Flowchart 2 to the implemented analysis. Prediction quality is assessed before the explanations are interpreted. Explanation agreement is then examined alongside fidelity and stability, rather than being treated as evidence of correctness by itself. Fairness analysis is conducted independently of attribution agreement, because plausible explanations need not reveal all forms of model bias [15]. Counterfactual search concludes the sequence by examining constrained alternatives to the model's adverse prediction.

**Table 3.1. Operational mapping of the Flowchart 2 framework.**

| Framework stage | Methodological operation | Principal evidence |
|---|---|---|
| Dataset preparation | Remove identifiers, normalise category codes and define feature domains | `results/01_dataset_summary.csv` |
| Model development and evaluation | Fit the comparator models, select thresholds using validation data and evaluate repeated stratified splits | `results/02_repeated_split_metrics.csv`; `results/02_model_performance_mean_std.csv` |
| Local and global explanations | Explain the same default-score output using interventional SHAP and a local LIME surrogate | `results/03_global_importance_shap_vs_lime.csv`; `results/03_explanation_quality.csv` |
| Explanation comparison and stability | Compare attribution rankings and signs; separate input sensitivity, explainer randomness and retraining effects | `results/03_agreement_by_applicant.csv`; `results/04_explanation_stability.csv` |
| Fairness and attribution analysis | Examine favourable and adverse outcomes, group supports and attribution distributions | `results/05_fairness_by_group.csv`; `results/05_group_attribution_distributions.csv` |
| Hypothetical profile edits | Generate, validate, deduplicate and rank constrained alternatives | `results/06_candidate_audit.csv`; `results/06_search_status.csv`; `results/06_counterfactuals.csv` |
| Integrated reporting | Retain the protocol, computational timings, tables and figures | `results/summary.json`; `results/07_runtime_summary.csv`; `figures/` |

The final quantitative sources used in this chapter are the completed full-run CSV files and `results/summary.json`, whose protocol records `fast=false`. Reported empirical values are reproduced at their stored precision, without conversion to rounded percentages. Equation constants, citation identifiers, feature names and table or figure identifiers are mathematical or structural notation rather than experimental estimates.

## II. Dataset and Preprocessing

### A. Dataset Representation

The repository contains the Taiwanese credit-card default dataset in `data/credit_default.csv`. Its predictors describe granted credit, demographic characteristics, repayment-status histories, bill statements and previous payments. The dataset interpretation follows the repository's base-paper summary; in particular, the granted credit limit is not an observed measure of income. The historical payment and bill variables also do not directly record future actions. These distinctions determine the interpretation of fairness groups and counterfactual edits.

The dataset contains 30000 profiles and 23 predictors. Its observed default fraction is 0.2212. These values are transcribed from `results/01_dataset_summary.csv`; the fraction is retained in its stored form rather than converted into a rounded percentage.

**Table 3.2. Dataset and partition sizes, copied from `results/01_dataset_summary.csv`.**

| Quantity | Stored value |
| --- | --- |
| rows | 30000 |
| features | 23 |
| default_rate | 0.2212 |
| train | 18000 |
| validation | 4500 |
| test | 7500 |

Let the dataset be \(\mathcal D=\{(x_i,y_i)\}_{i=1}^{n}\), where \(x_i\) is an applicant profile and \(y_i\in\{0,1\}\). The adverse outcome \(y_i=1\) denotes default, while \(y_i=0\) denotes non-default. Neither label represents an observed lending decision. The principal model produces a default-class score \(p(x)\) through its probability-output interface. Class weighting can shift this score relative to the observed default frequency; consequently, it is described as a **model default score**, not a calibrated individual risk estimate.

### B. Cleaning and Domain Definitions

The identifier `ID` is removed before modelling. The target is renamed `DEFAULT`, and the current repayment-status variable `PAY_0` is renamed `PAY_1` to provide a consistent feature naming scheme. Undocumented education and marriage codes are mapped to their respective other categories. A runtime assertion checks that the resulting data contain no missing values; the pipeline does not silently impute missing observations.

The categorical feature set comprises `SEX`, `EDUCATION`, `MARRIAGE` and `PAY_1` through `PAY_6`. These numeric codes are treated as categories when constructing the LIME neighbourhood and the DiCE data interface. The predictive estimators themselves receive the cleaned numeric representation. Thus, categorical handling in the explanation interfaces does not imply that the classifiers were fitted with one-hot encoding or native categorical splits.

Credit limits, age and payment amounts have non-negative domains. Negative bill balances are retained because they can represent recorded credit balances. Feature scales, explanation reference profiles and credit-limit group boundaries are obtained from training data. Standardisation for logistic regression is fitted within its training pipeline; the tree models use the cleaned feature values without this scaling step.

## III. Predictive Models and Evaluation Protocol

### A. Comparator Models and Class Imbalance

The comparator set consists of logistic regression, a decision tree, a random forest and XGBoost. Logistic regression provides a linear reference, the decision tree represents a single nonlinear partitioning model, and the ensemble models assess more flexible interactions. XGBoost is the prespecified principal model for the explanation, fairness and counterfactual analyses. It is not selected after inspecting test-set performance.

The scikit-learn comparators use balanced class weights. XGBoost uses the ratio of training non-defaults to defaults as its positive-class weight:

\[
w_{+}=\frac{n_{y=0,\mathrm{train}}}{n_{y=1,\mathrm{train}}}.
\tag{3.1}
\]

For bootstrap retraining, this ratio is recomputed from the resampled target rather than carried over from the original training set. Model hyperparameters are fixed in `make_models`; this experiment does not perform a hyperparameter search or claim the same optimisation protocol as the base study [10].

### B. Stratified Splits and Validation-Only Threshold Selection

The recorded protocol uses 60% train / 15% validation / 25% test, stratified. Five stratified splits use seeds `42, 43, 44, 45, 46`. The main explanation and fairness analyses use the split with seed `42`. Each split allocates 18000 observations to training, 4500 to validation and 7500 to testing, as recorded in the dataset summary. Reference data and learned preprocessing statistics are fitted on the training partition; validation determines the classification threshold.

For a threshold \(\tau\), the adverse prediction is

\[
\widehat y_i(\tau)=\mathbf 1\{p(x_i)\geq\tau\}.
\tag{3.2}
\]

Each fitted model has its own validation-selected threshold. Let \(\mathcal T\) denote the threshold grid defined in the saved protocol. Threshold selection maximises default-class validation F1:

\[
\tau^{*}=\max\!\left\{\tau\in\mathcal T:
F_{1,\mathrm{val}}(\tau)=\max_{t\in\mathcal T}F_{1,\mathrm{val}}(t)\right\}.
\tag{3.3}
\]

The outer maximum expresses the implemented tie rule: select the higher threshold when validation F1 values are equal. Test labels do not enter this selection. The saved threshold protocol is: **Validation binary-default F1 maximisation over 0.05..0.95, step 0.005; test untouched**. The main XGBoost threshold is `0.6549999999999999`, copied from the XGBoost row of `results/02_model_performance.csv`; its stored floating-point representation is retained.

### C. Predictive Metrics

With default as the positive class, predictive performance is described by the confusion-matrix quantities true positives \(TP\), true negatives \(TN\), false positives \(FP\) and false negatives \(FN\):

\[
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\qquad
P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad
F_1=\frac{2PR}{P+R}.
\tag{3.4}
\]

Undefined precision, recall or F1 cases receive the implementation's zero-division value. Binary scores describe default detection. Macro scores average the class-specific results equally, whereas weighted scores use observed class supports:

\[
M_{\mathrm{macro}}=\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}M_c,
\qquad
M_{\mathrm{weighted}}=\sum_{c\in\mathcal C}\frac{n_c}{n}M_c.
\tag{3.5}
\]

ROC-AUC assesses discrimination across score thresholds and is defined by the area under the true-positive-rate versus false-positive-rate curve. Writing \(T(u)\) for the ROC ordinate at false-positive rate \(u\), average precision is the separately reported precision-recall area measure:

\[
\mathrm{ROC\!\!\!-AUC}=\int_0^1 T(u)\,du,
\qquad
\mathrm{AP}=\sum_j(R_j-R_{j-1})P_j.
\tag{3.6}
\]

AP follows `average_precision_score`: it is the non-interpolated, recall-increment-weighted precision measure, rather than a separately computed trapezoidal precision-recall area. Validation and test Brier scores and reliability-bin summaries provide calibration diagnostics:

\[
\mathrm{Brier}=\frac{1}{n}\sum_i\bigl(p(x_i)-y_i\bigr)^2.
\tag{3.7}
\]

The pipeline does not fit a post-hoc probability calibrator. Reliability tables therefore assess the existing score outputs rather than demonstrate that recalibration has been performed.

For a metric \(M\) observed over \(S\) split seeds, the reported descriptive mean and sample standard deviation are

\[
\overline M=\frac{1}{S}\sum_sM_s,\qquad
s_M=\sqrt{\frac{\sum_s(M_s-\overline M)^2}{S-1}}.
\tag{3.8}
\]

The repeated splits overlap. Their standard deviations describe variation under this repeated-split protocol and are not standard errors from independent external datasets. The outputs retain both the seed-specific results and the mean and standard deviation columns.

## IV. SHAP and LIME Explanations

### A. Interventional SHAP in Probability-Output Space

SHAP expresses the model output as a reference value plus feature contributions [4]:

\[
p(x)=\phi_0+\sum_{j=1}^{d}\phi_j(x).
\tag{3.9}
\]

The implementation uses `TreeExplainer` with `model_output='probability'` and `feature_perturbation='interventional'`. A fixed sample of training profiles supplies the background; its original row indices are recorded in `results/summary.json`. The same background is retained when the model is retrained, so an attribution change is not confounded by a newly drawn SHAP reference sample. Probability-space additivity is checked against the model's probability-output interface.

The interventional reference defines how features are replaced, but it does not establish causal effects. Correlated credit-history variables can yield feature combinations that are uncommon in the observed data. SHAP values are therefore interpreted as model-output contributions under the specified background distribution.

### B. LIME with an Observed Joint Neighbourhood

LIME fits an interpretable local surrogate to the same default-class output [5]. The implemented `ObservedNeighbourLime` retains LIME's proximity kernel, ridge surrogate and weighted coefficient of determination, while replacing independent Gaussian feature generation with joint sampling of nearby observed training profiles. The candidate donor pool consists of the nearest profiles under a distance combining training-standardised continuous differences and categorical mismatches. The saved protocol identifies the nearest-profile pool as `1500` observed training profiles. Sampling whole profiles preserves valid categorical values and the joint histories within each donor profile. It does not demonstrate that a donor profile is a feasible future state of the explained applicant.

Categorical surrogate coordinates indicate whether the donor's category equals the applicant's category. Continuous coordinates are standardised using the explainer's training statistics. For transformed neighbourhood coordinate \(z\), the surrogate has the form

\[
g_x(z)=\beta_0+\sum_j\beta_jz_j.
\tag{3.10}
\]

A raw slope \(\beta_j\) is not directly compared with a SHAP contribution. Instead, the kernel-weighted neighbourhood mean \(\overline z_w\) defines centred local contributions:

\[
\overline z_w=\frac{\sum_kw_kz_k}{\sum_kw_k},\qquad
\ell_j(x)=\beta_j\bigl(z_j(x)-\overline z_{w,j}\bigr),\qquad
\ell_0=\beta_0+\sum_j\beta_j\overline z_{w,j}.
\tag{3.11}
\]

Consequently, \(g_x(z(x))=\ell_0+\sum_j\ell_j(x)\). Both methods now explain the same default-score output space. Their baselines remain different: SHAP uses the global training background, whereas LIME uses a weighted local reference. Attribution agreement is therefore descriptive and does not imply identical explanation targets relative to identical reference distributions.

### C. Fidelity, Locality and Agreement

LIME's weighted local fit is assessed separately from its agreement with SHAP. Let \(p_k\) denote the model output in the neighbourhood, \(g_k\) the corresponding surrogate prediction and \(\overline p_w\) the weighted mean model output:

\[
R_w^2=1-\frac{\sum_kw_k(p_k-g_k)^2}{\sum_kw_k(p_k-\overline p_w)^2},
\qquad
\mathrm{RMSE}_w=\sqrt{\frac{\sum_kw_k(p_k-g_k)^2}{\sum_kw_k}}.
\tag{3.12}
\]

The applicant-level reconstruction errors are

\[
e_{\mathrm{LIME}}(x)=|g_x(z(x))-p(x)|,\qquad
e_{\mathrm{SHAP}}(x)=\left|\phi_0+\sum_j\phi_j(x)-p(x)\right|.
\tag{3.13}
\]

Locality diagnostics include weighted neighbourhood distance, effective neighbour count \((\sum_kw_k)^2/\sum_kw_k^2\), and the absolute difference between sampled-neighbourhood and training continuous-feature correlation matrices. These diagnostics identify weak local support or changed correlation structure without treating agreement as a substitute for fidelity.

Let \(a\) and \(b\) be the contribution vectors from the explanation methods and \(T_k(a)\) the indices of the largest absolute contributions. Agreement is assessed using the Spearman correlation of absolute-contribution ranks, top-feature Jaccard overlap and sign agreement on the SHAP-selected top-feature set:

\[
\rho=\mathrm{corr}\bigl(\mathrm{rank}|a|,\mathrm{rank}|b|\bigr),\quad
J_k=\frac{|T_k(a)\cap T_k(b)|}{|T_k(a)\cup T_k(b)|},\quad
A_k=\frac{1}{k}\sum_{j\in T_k(a)}\mathbf1\{\mathrm{sign}(a_j)=\mathrm{sign}(b_j)\}.
\tag{3.14}
\]

The implementation uses a top-five set. Global comparison averages absolute contributions over the shared explanation cohort. A background-replacement diagnostic compares score changes when the leading features are replaced with training-background values against replacement of a random feature set of equal size. This is a model-sensitivity diagnostic; hybrid profiles may be outside the observed joint distribution and do not identify causal faithfulness.

![Global SHAP and LIME comparison](../figures/shap_vs_lime_global.png)

*Figure 3.1. Mean absolute probability-output contributions for SHAP and LIME. Source: `figures/shap_vs_lime_global.png`. The methods use different documented reference distributions.*

![Local SHAP waterfall](../figures/shap_local_waterfall.png)

*Figure 3.2. Applicant-level SHAP decomposition from the background reference to the model default score. Source: `figures/shap_local_waterfall.png`.*

![Local LIME contribution example](../figures/lime_local_example.png)

*Figure 3.3. LIME contributions relative to the weighted local neighbourhood mean. Source: `figures/lime_local_example.png`.*

## V. Explanation Stability Protocol

The stability design separates sources of variability that otherwise become confounded [12], [23]. The full-run explanation cohort contains 100 test applicants, as recorded in the `applicants` fields of the stability entries in `results/summary.json`. Both explainers use these same applicants in every stability experiment, and their reference data remain fixed.

**Table 3.3. Controlled stability experiments.**

| Experiment | Changed component | Components held fixed |
|---|---|---|
| `input_noise` | Small continuous-feature perturbations proportional to training standard deviations | Fitted model, categorical values, explainer seed and reference data |
| `explainer_seed` | Explainer random seed from the recorded seed set | Applicant profiles, fitted model and reference data |
| `bootstrap_retrain` | Training observations resampled with replacement; class weight recomputed from each resample | Applicant profiles, model random seed, explainer seed and reference data |
| `model_seed` | XGBoost random seed from the recorded seed set | Original training observations, applicant profiles, explainer seed and reference data |

Input perturbations use Gaussian noise with a standard deviation equal to one percent of the corresponding training feature standard deviation, as specified by the input-noise loop in `run_all.py`. Values are clipped to training feature bounds; non-negative domains are enforced and age is rounded. Repayment-status and demographic categories are asserted unchanged. SHAP is reevaluated in the fixed-input seed experiment even though the selected TreeSHAP configuration is deterministic. Bootstrap retraining evaluates both SHAP and LIME on each resampled model rather than examining SHAP alone.

For applicant \(i\) and replicate \(r\), explanation changes are measured by absolute-rank correlation, retained top-feature proportion and attribution distance:

\[
H_{k,ir}=\frac{|T_k(a_i)\cap T_k(a_{ir})|}{k},\qquad
D_{ir}=\sum_j|a_{ir,j}-a_{i,j}|.
\tag{3.15}
\]

Prediction sensitivity is reported alongside attribution sensitivity:

\[
\Delta p_{ir}=p_r(x_{ir})-p(x_i),\qquad
C_{ir}=\mathbf1\{\widehat y_r(x_{ir};\tau^*)\neq\widehat y(x_i;\tau^*)\}.
\tag{3.16}
\]

The decision threshold remains fixed at the main model's validated threshold during stability experiments. Repeated observations are first averaged within each applicant. The cross-applicant mean, sample standard deviation and applicant-bootstrap percentile intervals are then reported. Resampling applicants after within-applicant aggregation avoids treating dependent perturbations or seed repetitions as independent uncertainty units.

![Stability under valid input noise](../figures/stability_boxplot.png)

*Figure 3.4. Distribution of per-applicant mean absolute-rank correlations under fixed-seed input perturbations. Source: `figures/stability_boxplot.png`.*

## VI. Fairness and Group Attribution Analysis

### A. Group Definitions and Outcome Orientation

Fairness is evaluated by recorded sex category, age group and granted-credit-limit stratum, following the separation of outcome disparities from explanatory evidence in credit-scoring research [13], [14], [24]. The saved age-group labels are `<30`, `30-45` and `>45`. Credit-limit strata use training-derived quantile boundaries and are labelled `low`, `mid` and `high`. They describe granted credit access and lender policy, not measured income or personal financial resources.

The favourable prediction is non-default, while the adverse prediction is default. For group \(g\),

\[
q_g^{\mathrm{adv}}=\Pr(\widehat y=1\mid G=g),\qquad
q_g^{\mathrm{fav}}=\Pr(\widehat y=0\mid G=g)=1-q_g^{\mathrm{adv}}.
\tag{3.17}
\]

Both orientations are reported explicitly. Group tables retain sample sizes, actual class supports, selection counts and observed default rates. Rates and attribution means are joined by group label, not assigned by positional order.

### B. Fairness Metrics and Uncertainty

For either stated outcome orientation, demographic-parity difference and ratio are

\[
\mathrm{DPD}=\max_g q_g-\min_g q_g,\qquad
\mathrm{DPR}=\frac{\min_g q_g}{\max_g q_g}.
\tag{3.18}
\]

For adverse default classification,

\[
\mathrm{TPR}_g=\Pr(\widehat y=1\mid y=1,G=g),\qquad
\mathrm{FPR}_g=\Pr(\widehat y=1\mid y=0,G=g),
\]
\[
\mathrm{EOD}=\max\!\left\{\max_g\mathrm{TPR}_g-\min_g\mathrm{TPR}_g,
\max_g\mathrm{FPR}_g-\min_g\mathrm{FPR}_g\right\}.
\tag{3.19}
\]

Favourable-class equalized-odds metrics complement both true and predicted labels. Complementing both outcomes preserves the theoretical absolute difference measures but changes selection-rate ratios; recorded floating-point values are retained rather than forced to be identical. Adverse-class FPR describes predicted default among actual non-defaulters and should not be described as an observed rejection rate.

Wilson intervals accompany selection and actual-default rates. With sample proportion \(\widehat q\), support \(n_g\), and normal critical value \(z\), the interval is

\[
\frac{\widehat q+z^2/(2n_g)\ \pm\ z\sqrt{\widehat q(1-\widehat q)/n_g+z^2/(4n_g^2)}}{1+z^2/n_g}.
\tag{3.20}
\]

Risk-conditional tables stratify group comparisons by actual outcome and by model-score quintile. Attribution distributions report signed and absolute means, quantiles and bootstrap intervals for every feature on the matched SHAP/LIME cohort. The separate outcome table includes full-test SHAP magnitude means for `SEX` and `AGE`. These are distinct analysis populations and should not be conflated.

An additional model is fitted without `SEX` and `AGE` and receives its own validation-selected threshold. Differences in this ablation are descriptive; they combine a changed feature set and its selected operating point. Removing sensitive features does not establish the removal of proxy bias [22].

![Favourable and adverse group selection](../figures/fairness_by_group.png)

*Figure 3.5. Group selection rates shown separately for favourable non-default and adverse default predictions. Source: `figures/fairness_by_group.png`.*

## VII. Constrained Hypothetical Profile Edits

### A. Interpretation and Candidate Generation

DiCE generates alternative profiles for applicants receiving the main model's adverse prediction [25]. As the source dataset records historical measurements, the results are labelled **hypothetical profile edits**. They are not observed loan approvals, established future repayment transitions or verified causal recourse. This qualification distinguishes the implemented scenario search from a prospective intervention model [18].

The only mutable features are `BILL_AMT1`, `PAY_AMT1` and `PAY_1`. Current balance, next-payment and current-status interpretations are scenario proxies. Older bill, payment and status histories, all demographics and `LIMIT_BAL` remain immutable. Categorical fields are explicitly categorical in the DiCE data interface.

### B. Constraints and Cost

Let \(B\), \(A\) and \(s\) denote the observed current bill, observed payment and current status, and let primed symbols denote candidate values. With scenario margin \(m\),

\[
\min(B,0)\leq B'\leq B,\qquad
A\leq A'\leq\max\{A,\max(B,0)+m\},\qquad
B-B'\leq A'-A.
\tag{3.21}
\]

The saved protocol specifies `m=1000` NT$. The maximum with the observed payment ensures that a payment already above the bill-based cap remains admissible without requiring a decrease. The linked constraint requires a bill reduction to be covered by incremental payment. This cap is an explicit scenario assumption; personal income and expenses are unavailable.

The status candidate can remain unchanged or move to an allowed paid-in-full or revolving-credit code without worsening the coded status. Paid-in-full `-1` cannot change to revolving credit `0`; no-consumption `-2` remains unchanged. Status changes do not, by themselves, establish an observed repayment transition. Candidate predictions must satisfy \(p(x')<\tau^*\), and all remaining feature domains and immutable values are rechecked.

Candidate proximity is ranked using training-standardised continuous changes plus a unit penalty for each changed categorical feature:

\[
\mathrm{Cost}(x,x')=
\sum_{j\in\mathcal A\cap\mathcal R}\frac{|x'_j-x_j|}{\sigma_{j,\mathrm{train}}}
+\sum_{j\in\mathcal A\cap\mathcal C}\mathbf1\{x'_j\neq x_j\}.
\tag{3.22}
\]

Here \(\mathcal A\) is the mutable set, \(\mathcal R\) the continuous set and \(\mathcal C\) the categorical set. This is a transparent ranking convention, not an estimate of monetary effort or proof of minimum recourse. Ties are resolved by the number of changed features and then by the resulting model default score.

### C. Validation, Deduplication and Search Outcomes

Both dense and post-hoc sparse DiCE candidates are evaluated. Profiles are deduplicated within each applicant across their union; a repeated profile is attributed to its first occurrence, with dense candidates considered first. Raw dense and sparse return counts are retained separately from unique counts. Let \(U\) be the total unique-candidate count and \(V\) the valid unique-candidate count:

\[
\mathrm{Candidate\ validity}=\frac{V}{U},\qquad
\mathrm{Applicant\ success}=\frac{\sum_i\mathbf1\{\text{applicant }i\text{ has a valid candidate}\}}{N_{\mathrm{queried}}}.
\tag{3.23}
\]

The validity ratio is undefined when no unique candidates are returned. Requested counts, raw returns, duplicates, unique candidates, valid candidates and applicant outcomes are reported independently. A finite search with no accepted candidate is distinguished from a configuration or runtime error and does not establish infeasibility. These accounting rules permit the quality claims to be audited without changing their denominator.

## References

Reference identifiers retain the numbering used in Chapter 2; no new literature references are introduced.

[4] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4765–4774.

[5] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?' Explaining the predictions of any classifier," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min., 2016, pp. 1135–1144, doi: 10.1145/2939672.2939778.

[10] V. Chang, Q. A. Xu, S. H. Akinloye, V. Benson, and K. Hall, "Prediction of bank credit worthiness through credit risk analysis: An explainable machine learning study," Ann. Oper. Res., vol. 354, pp. 247–271, 2025, doi: 10.1007/s10479-024-06134-x.

[12] L. Lin and Y. Wang, "SHAP stability in credit risk management: A case study in credit card default model," Risks, vol. 13, no. 12, Art. no. 238, 2025, doi: 10.3390/risks13120238.

[13] D. Kumar, C. L. Bairwa, M. Kumar, A. Hegde, and B. Bhowmik, "Assessing fairness and transparency in credit scoring using explainable AI," in Proc. Control Instrum. Syst. Conf. (CISCON), Bengaluru, India, 2025, doi: 10.1109/CISCON66933.2025.11337606.

[14] Y. Chen, P. Giudici, K. Liu, and E. Raffinetti, "Measuring fairness in credit ratings," Expert Syst. Appl., vol. 258, Art. no. 125184, 2024, doi: 10.1016/j.eswa.2024.125184.

[15] D. Slack, S. Hilgard, E. Jia, S. Singh, and H. Lakkaraju, "Fooling LIME and SHAP: Adversarial attacks on post hoc explanation methods," in Proc. AAAI/ACM Conf. AI, Ethics, Soc. (AIES), 2020, pp. 180–186, doi: 10.1145/3375627.3375830.

[18] A. C. Bueff, M. Cytryński, R. Calabrese, M. Jones, J. Roberts, J. Moore, and I. Brown, "Machine learning interpretability for a stress scenario generation in credit scoring based on counterfactuals," Expert Syst. Appl., vol. 202, Art. no. 117271, 2022, doi: 10.1016/j.eswa.2022.117271.

[22] C. N. Nwafor, O. Nwafor, and S. Brahma, "Enhancing transparency and fairness in automated credit decisions: An explainable novel hybrid machine learning approach," Sci. Rep., vol. 14, Art. no. 25174, 2024, doi: 10.1038/s41598-024-75026-8.

[23] G. Visani, E. Bagli, F. Chesani, A. Poluzzi, and D. Capuzzo, "Statistical stability indices for LIME: Obtaining reliable explanations for machine learning models," J. Oper. Res. Soc., vol. 73, no. 1, pp. 91–101, 2022, doi: 10.1080/01605682.2020.1865846.

[24] N. Kozodoi, J. Jacob, and S. Lessmann, "Fairness in credit scoring: Assessment, implementation and profit implications," Eur. J. Oper. Res., vol. 297, no. 3, pp. 1083–1094, 2022, doi: 10.1016/j.ejor.2021.06.023.

[25] R. K. Mothilal, A. Sharma, and C. Tan, "Explaining machine learning classifiers through diverse counterfactual explanations," in Proc. ACM Conf. Fairness, Accountability, Transparency (FAT*), 2020, pp. 607–617, doi: 10.1145/3351095.3372850.
