# V. Results and Discussion

This chapter reports the empirical results produced by the unified evaluation pipeline (`run_all.py`) on the UCI *Default of Credit Card Clients* dataset (`30000` records, `23` features, overall default rate `0.2212`; stratified `60%`/`15%`/`25%` split into `18000` training, `4500` validation, and `7500` test records across seeds `42`–`46`, `01_dataset_summary.csv` and `00_protocol.json`). All quantitative values from this study are transcribed verbatim or recomputed from the specified `results/*.csv`, `results/summary.json`, and `results/06_recommendations.txt` outputs (`fast=false`), while baseline figures for Chang et al. [10] are cited from the published study; all figures correspond to the regenerated plots in `../figures/`.

---

## A. Predictive Performance, Calibration, and Comparison with the Base Paper

Four classifiers—Logistic Regression, Decision Tree, Random Forest, and XGBoost—were trained with class-imbalance weighting (`class_weight='balanced'` or `scale_pos_weight = 3.5203415369161224` on seed `42`). Discrimination thresholds were tuned exclusively on validation binary-default F1 over `0.05`–`0.95` (step `0.005`), leaving the test partition untouched (`00_protocol.json`). Because class-imbalance weighting shifts predicted scores upward, outputs are treated as *model default scores* rather than calibrated probabilities, accompanied by validation and test Brier scores and 10-bin reliability diagnostics (`02_calibration_diagnostics.csv`).

Table 5.1 summarizes the seed-42 test-set performance (`02_model_performance.csv`), and Table 5.2 reports descriptive means and sample standard deviations (`ddof=1`) across the five repeated stratified splits (`42`–`46`, `02_model_performance_mean_std.csv`). Both ROC-AUC and PR-AUC (`average_precision`, defined as `sklearn.metrics.average_precision_score`, i.e., non-interpolated step-weighted precision–recall area for the positive default class) are reported alongside binary, macro, and weighted F1 scores.

**Table 5.1. Seed-42 Test-Set Predictive Performance (`n = 7500`, `02_model_performance.csv`)**

| Model | Threshold | Val Brier | Test Brier | Accuracy | Precision (bin) | Recall (bin) | F1 (bin) | F1 (macro) | F1 (weighted) | ROC-AUC | PR-AUC (AP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.58 | 0.21060652358943516 | 0.20873730788247247 | 0.7864 | 0.5181876196553925 | 0.48945147679324896 | 0.5034097954122753 | 0.6836736423978311 | 0.7841887634769771 | 0.7170843094464634 | 0.5004807366632676 |
| Decision Tree | 0.575 | 0.19168166318382027 | 0.19086639683988596 | 0.7786666666666666 | 0.4997128087306146 | 0.5244122965641953 | 0.5117647058823529 | 0.6843306288032454 | 0.7805533874239351 | 0.7542348114113829 | 0.5122186890823478 |
| Random Forest | 0.4749999999999999 | 0.17500021022797158 | 0.1761639960294602 | 0.7632 | 0.4730290456431535 | 0.6184448462929476 | 0.5360501567398119 | 0.6885406530208189 | 0.7735693537471086 | 0.7757262761553686 | 0.5516712756330547 |
| XGBoost | 0.6549999999999999 | 0.17627578973770142 | 0.17758937180042267 | 0.8050666666666667 | 0.5726937269372694 | 0.46775165762507537 | 0.5149303251493033 | 0.6964773434523422 | 0.7977079608581168 | 0.7737329775519005 | 0.5521486166626416 |

**Table 5.2. Five-Seed Repeated-Split Performance (Mean ± Sample SD, Seeds `42`–`46`, `02_model_performance_mean_std.csv`)**

| Model | Threshold | Accuracy | Precision (bin) | Recall (bin) | F1 (bin) | F1 (macro) | F1 (weighted) | ROC-AUC | PR-AUC (AP) | Test Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.584 ± 0.015572411502397451 | 0.7945866666666667 ± 0.008530520369694827 | 0.543127894947609 ± 0.026174950126117244 | 0.4713682941531043 ± 0.03059034613183697 | 0.5035275166518148 ± 0.009224337562337023 | 0.6869711118961678 ± 0.004481945205650435 | 0.789259260604419 ± 0.004996282172314932 | 0.7207554132677496 ± 0.008324297455314471 | 0.4980412077430231 ± 0.01003311882287429 | 0.2072449110514701 ± 0.001786697362680485 |
| Decision Tree | 0.581 ± 0.05308012810836089 | 0.7820266666666666 ± 0.008993528537540527 | 0.507944295481054 ± 0.019273445448891514 | 0.5289933694996986 ± 0.02450180422363222 | 0.517698539075847 ± 0.011530416622200697 | 0.6884165203955366 ± 0.00766101384466572 | 0.7836088667793957 ± 0.006813067228242711 | 0.7512056641857113 ± 0.006079703767680372 | 0.5103928776420382 ± 0.00918246642854046 | 0.1895451920580579 ± 0.0012302495900021633 |
| Random Forest | 0.5309999999999999 ± 0.04722287581247041 | 0.7843466666666666 ± 0.012745578754131874 | 0.5144853517731408 ± 0.027197308409351362 | 0.5598553345388788 ± 0.054342228781114714 | 0.533887476719191 ± 0.01608858713674871 | 0.6966755805983282 ± 0.007622141493046308 | 0.7874462273213354 ± 0.00803828056273486 | 0.7782157761346775 ± 0.00540243895898396 | 0.552383453494274 ± 0.00965330085879909 | 0.17491778964127036 ± 0.0011389238398136303 |
| XGBoost | 0.5549999999999999 ± 0.06144102863722254 | 0.7797866666666666 ± 0.018083657447172233 | 0.5078445910641414 ± 0.041534053874669116 | 0.5667269439421337 ± 0.06397120212938148 | 0.5317269331540248 ± 0.013033666594981832 | 0.6936691418360239 ± 0.007324179449575323 | 0.7839681173971067 ± 0.011204303139395825 | 0.777679616941578 ± 0.005569701709327267 | 0.5536345007128102 ± 0.01092949879039889 | 0.17525339126586914 ± 0.0019231964473107564 |

Across all five splits, the two tree ensembles—Random Forest and XGBoost—consistently outperform Logistic Regression and the single Decision Tree on ranking and probability-scoring criteria (`ROC-AUC` `0.7782157761346775` and `0.777679616941578`; `PR-AUC` `0.552383453494274` and `0.5536345007128102`; test Brier `0.17491778964127036` and `0.17525339126586914`, respectively). On seed `42`, XGBoost achieves the highest test accuracy (`0.8050666666666667`), weighted F1 (`0.7977079608581168`), macro F1 (`0.6964773434523422`), and PR-AUC (`0.5521486166626416`), with Random Forest slightly higher on ROC-AUC (`0.7757262761553686` vs. `0.7737329775519005`) and binary default F1 (`0.5360501567398119` vs. `0.5149303251493033`). Calibration diagnostics (`02_calibration_diagnostics.csv`) confirm that weighted-model scores are shifted above empirical default rates: for seed-42 XGBoost on the test set, scores in `(0.4, 0.5]` (`n = 940`) average `0.44494232535362244` against an observed default rate of `0.19361702127659575`, and scores in `(0.6, 0.7]` (`n = 496`) average `0.650955319404602` against `0.3689516129032258`.

**Comparison with the Base Paper (Chang et al. [10]):**
In Chang et al. [10], Gradient Boosting achieved `82.49%` accuracy, `0.6605` PR-AUC, `0.81` precision, `0.82` recall, and `0.80` F1 at threshold `0.27`, while Random Forest achieved `82.39%` accuracy, `0.6587` PR-AUC, and `0.80` F1 at threshold `0.25`; Decision Tree and Logistic Regression recorded `0.66` and `0.50` PR-AUC, respectively. Direct numerical comparison requires caution because the experimental protocols differ in four material ways (`00_protocol.json`):
1. Chang et al. [10] applied random over-sampling alongside a `75%`/`25%` split and `5`-fold cross-validation, whereas this study enforces a leak-free `60%`/`15%`/`25%` stratified split and evaluates strictly on the imbalanced `0.2212` default-rate test set.
2. Chang et al. [10] do not specify the exact averaging scheme for their reported `0.80` F1 score; as an inference, that value likely reflects evaluation on oversampled data or weighted/macro averaging rather than unweighted binary default-class F1 on the raw imbalanced test set (`0.5317269331540248` for XGBoost; `0.533887476719191` for Random Forest, compared with weighted F1 values of `0.7839681173971067` and `0.7874462273213354`).
3. This pipeline explicitly cleans undocumented `EDUCATION` and `MARRIAGE` codes and uses `scale_pos_weight` / `class_weight='balanced'`, which is associated with higher validation-selected thresholds (`0.5549999999999999` for XGBoost vs. `0.27` in [10]), although differences in splitting, cleaning, and objective tuning were not isolated by a controlled ablation.
4. Unlike [10], which tuned only Random Forest and Gradient Boosting and did not report multi-seed spread or Brier diagnostics, Table 5.2 quantifies split-to-split variance across five seeds. In line with `00_protocol.json`, no claim of predictive superiority over [10] is made without aligned hyperparameter search and resampling experiments.

---

## B. SHAP vs. LIME Agreement and Global Feature Importance

Both explainers are evaluated on the identical `100` randomly sampled seed-42 test clients and explain the same scalar output—XGBoost's `predict_proba[:, 1]` model default score (`00_protocol.json`). Interventional TreeSHAP (`model_output='probability'`) [4], [26] uses a fixed `64`-row training background, whereas `ObservedNeighbourLime` converts LIME ridge slopes [5] into contributions relative to the kernel-weighted local mean of sampled observed training profiles (`contributions = slopes * (z[0] - reference)`). Because the reference baselines differ, inter-method agreement is strictly descriptive rather than an equivalence or quality check [1], [27].

**Table 5.3. Local Explanation Agreement Between Probability-Space SHAP and LIME (`n = 100`, `03_shap_vs_lime_agreement.csv`)**

| Statistic | Spearman Rank Corr. | Top-5 Jaccard Overlap | Sign Agreement (SHAP Top-5) |
|---|---:|---:|---:|
| count | 100.0 | 100.0 | 100.0 |
| mean | 0.3706324110671937 | 0.38388888888888884 | 0.8319999999999999 |
| std | 0.1793539469819158 | 0.14588870468231777 | 0.16507115086678487 |
| min | -0.1422924901185771 | 0.1111111111111111 | 0.4 |
| 25% | 0.2611166007905138 | 0.25 | 0.8 |
| 50% | 0.39920948616600793 | 0.42857142857142855 | 0.8 |
| 75% | 0.495306324110672 | 0.42857142857142855 | 1.0 |
| max | 0.7460474308300395 | 1.0 | 1.0 |

Across the `100` clients (Table 5.3), once both methods explain the same probability scale via centered contributions rather than mixing log-odds SHAP with raw LIME slopes, directional sign agreement on SHAP's top-5 features averages `0.8319999999999999` (median `0.8`). However, magnitude-based ordering differs substantially: mean Spearman rank correlation is `0.3706324110671937` (ranging from `-0.1422924901185771` to `0.7460474308300395`) and mean top-5 Jaccard overlap is `0.38388888888888884`.

**Table 5.4. Global Feature Importance Comparison Across `n = 100` Test Clients (`03_global_importance_shap_vs_lime.csv`)**

| Feature | Mean \|SHAP\| | Mean \|LIME\| | SHAP Rank | LIME Rank |
|---|---:|---:|---:|---:|
| PAY_1 | 0.08998692402418534 | 0.05686198531623842 | 1 | 1 |
| LIMIT_BAL | 0.05539329291930965 | 0.024376653867887184 | 2 | 2 |
| BILL_AMT1 | 0.042704167158618536 | 0.018914071746691363 | 3 | 5 |
| PAY_AMT2 | 0.028848832113369877 | 0.01830282432634318 | 4 | 6 |
| PAY_AMT1 | 0.02443780154355912 | 0.013330634805002309 | 5 | 7 |
| PAY_AMT3 | 0.022271603254316586 | 0.007846925809418278 | 6 | 13 |
| PAY_AMT4 | 0.017794671791394583 | 0.005702551086587742 | 7 | 20 |
| PAY_3 | 0.017772370497975115 | 0.019110616607645233 | 8 | 4 |
| BILL_AMT5 | 0.0175594989988931 | 0.00700093076810581 | 9 | 17 |
| BILL_AMT4 | 0.01696452064655279 | 0.007140109379686085 | 10 | 16 |
| PAY_AMT6 | 0.014766815691333646 | 0.006590935060450783 | 11 | 19 |
| BILL_AMT2 | 0.01469946653601717 | 0.005545866458630211 | 12 | 21 |
| PAY_2 | 0.014493331306716577 | 0.023697672420568507 | 13 | 3 |
| PAY_AMT5 | 0.014008556962040787 | 0.0050289808483521894 | 14 | 22 |
| BILL_AMT6 | 0.013541383293222681 | 0.006678489468038723 | 15 | 18 |
| BILL_AMT3 | 0.011684425317095643 | 0.00925739079789294 | 16 | 11 |
| SEX | 0.011600208071525722 | 0.0117735481182525 | 17 | 9 |
| PAY_6 | 0.010303657805462331 | 0.012981250182099351 | 18 | 8 |
| AGE | 0.009220964588665956 | 0.004413448126061765 | 19 | 23 |
| MARRIAGE | 0.009158209471708666 | 0.0076158203655317565 | 20 | 14 |
| EDUCATION | 0.007016164106247596 | 0.009134491301188099 | 21 | 12 |
| PAY_4 | 0.006941375428724523 | 0.007603250077888107 | 22 | 15 |
| PAY_5 | 0.006749667336924558 | 0.010191327165427796 | 23 | 10 |

Table 5.4 shows strong consensus at the very top: both SHAP and LIME rank current repayment status `PAY_1` first (`0.08998692402418534` vs. `0.05686198531623842`) and granted credit limit `LIMIT_BAL` second (`0.05539329291930965` vs. `0.024376653867887184`), corroborating Chang et al.'s [10] finding that recent repayment status and credit limit are primary drivers. Below rank 2, SHAP emphasizes recent bills and payment amounts (`BILL_AMT1` rank 3, `PAY_AMT2` rank 4, `PAY_AMT1` rank 5, `PAY_AMT3` rank 6), whereas LIME assigns higher rank to categorical prior repayment statuses (`PAY_2` rank 3, `PAY_3` rank 4, `PAY_6` rank 8) and `SEX` (rank 9 vs. SHAP rank 17). Figures 5.1–5.5 illustrate the global SHAP summary, directional beeswarm effects, global SHAP-vs.-LIME profile, and instance-level waterfall and local LIME explanations.

![Global mean absolute SHAP importance across 2,000 test instances](../figures/shap_global_bar.png)
*Figure 5.1. Global mean absolute interventional TreeSHAP contributions (`model_output='probability'`) across the first 2,000 seed-42 test instances.*

![SHAP beeswarm plot showing feature value directionality](../figures/shap_beeswarm.png)
*Figure 5.2. Directional TreeSHAP beeswarm distribution illustrating how elevated delinquency (`PAY_1`, `PAY_3`, `PAY_2`) increases default scores while higher `LIMIT_BAL` and recent payments reduce them.*

![Comparison of global mean absolute SHAP and LIME contributions](../figures/shap_vs_lime_global.png)
*Figure 5.3. Comparison of global mean absolute probability-space attributions between SHAP and local-mean-centered LIME across `n = 100` test applicants (`03_global_importance_shap_vs_lime.csv`).*

![Local TreeSHAP waterfall explanation for the first test applicant](../figures/shap_local_waterfall.png)
*Figure 5.4. Instance-level TreeSHAP waterfall explanation decomposing the model default score relative to the global training background expectation for the first test applicant; the displayed values (`f(x) = 0.721`, `E[f(X)] = 0.431`) are rounded to three decimal places as rendered by the SHAP plotting library.*

![Local LIME probability-contribution bar chart for the first sampled test applicant](../figures/lime_local_example.png)
*Figure 5.5. Local LIME probability-space contributions relative to the kernel-weighted local mean for the first sampled explanation case (`03_explanation_quality.csv`).*

---

## C. Explanation Quality, Faithfulness, and Computational Runtime

To address the evaluation gap highlighted in [1], [3], [11], [28], local surrogate quality, background-replacement sensitivity, and wall-clock runtimes were recorded explicitly (`03_explanation_quality.csv`, `03_background_replacement_faithfulness.csv`, `07_runtime_summary.csv`).

1. **Additive Reconstruction and Surrogate Fidelity (`03_explanation_quality.csv`, `comparison`, `n = 100`):**
   - **SHAP:** Exact additive probability reconstruction error averages `5.487636322021316e-08` (SD `3.877133663281072e-08`, max `1.8410341195984614e-07`), verifying exact decomposition of `predict_proba[:, 1]` across all explanations (`< 1e-5`).
   - **LIME:** Across the `100` comparison applicants, weighted local ridge $R^2$ averages `0.6507052805882678` (SD `0.15152638055838605`, min `0.18986275033732947`, max `0.9129638492551144`), weighted surrogate RMSE averages `0.09995361082426041`, and local prediction reconstruction error (`|local_pred - model_score|`) averages `0.06974979633924341` (max `0.45242203123053526`). Sampling `2000` profiles from the `1500` nearest training donors preserves valid categorical domains and joint histories, with mean scaled distance `2.461312122379832`, mean effective sample size `1955.247959016331`, and mean continuous correlation MAE drift `0.11874766901984488`. Cases with sparser neighbourhoods and wider kernel distances exhibit lower local $R^2$ values in `03_explanation_quality.csv`, consistent with the possibility that linear local surrogates fit less accurately across non-linear boundary regions [11], [28].

2. **Background-Replacement Faithfulness Diagnostic (`03_background_replacement_faithfulness.csv`, `n = 100`):**
   - Replacing each explainer's `top5` features with the `64` background profiles alters the XGBoost default score substantially more than replacing `random5` features: mean $|\Delta\text{score}|$ is `0.23030335199999996` (signed `mean_score_change = -0.022682206195999997`) for SHAP `top5` and `0.19876061418000007` (signed `0.018138113993000006`) for LIME `top5`, compared with `0.09524765854` (signed `-0.0078802884894`) for `random5`. As noted in `00_protocol.json`, hybrid background replacements can fall off-distribution; this serves as perturbation sensitivity evidence rather than causal proof [27], [29].

3. **Computational Runtime (`07_runtime_summary.csv`):**
   - Excluding initial explainer/model construction, per-client explanation wall time in `comparison` (`count = 100`) averages `0.02361431400058791` s (SD `0.0034599965422196116` s) for TreeSHAP and `0.040574992002220825` s (SD `0.003628937706974194` s) for ObservedNeighbourLime. Across the full `7500`-client fairness audit, TreeSHAP averages `0.011494567786886668` s/client. By contrast, constrained DiCE counterfactual search and validation (`count = 10`) averages `3.0448070500046014` s/applicant (SD `1.3741316539293023` s, max `6.381789600010961` s).

---

## D. Separated Explanation Stability

To avoid conflating input perturbation sensitivity with explainer stochasticity [12], [23], four stability experiments were conducted on the same `100` test applicants with fixed background and training reference data (`04_explanation_stability.csv`). Within-applicant replicates were averaged first (`04_stability_by_applicant.csv`), and `1000`-resample applicant-level bootstrap 95% confidence intervals (CIs) were computed alongside absolute score shifts and threshold-decision flips (`0.6549999999999999`). In `bootstrap_retrain`, `scale_pos_weight` was recomputed for each bootstrap target (`3.4543429844097995` to `3.5977011494252875` vs. `3.5203415369161224` on fixed training data, `04_retraining_class_weights.csv`).

**Table 5.5. Explanation Stability Across Four Separated Perturbation and Retraining Regimes (`n = 100` Applicants, `04_explanation_stability.csv`)**

| Experiment | Method | Rank Corr. Mean (95% CI) | Top-5 Retained Mean | Attribution L1 Mean | Abs. Pred. Change Mean | Decision Flip Rate |
|---|---|---|---:|---:|---:|---:|
| `input_noise` (1% SD ×10, fixed seed) | SHAP | 0.8737411067193678 (0.8548000494071146–0.8913585474308303) | 0.8588000000000001 | 0.10843626028078786 | 0.048031256031244994 | 0.027000000000000003 |
| `input_noise` (1% SD ×10, fixed seed) | LIME | 0.8490652328367589 (0.8322973369470695–0.8630500000000001) | 0.8380000000000001 | 0.07859747646708716 | 0.048031256031244994 | 0.027000000000000003 |
| `explainer_seed` (5 seeds, fixed input) | SHAP | 1.0 (1.0–1.0) | 1.0 | 0.0 | 0.0 | 0.0 |
| `explainer_seed` (5 seeds, fixed input) | LIME | 0.8894853574723663 (0.8749798263419097–0.9014622914345886) | 0.8756 | 0.06066144681210109 | 0.0 | 0.0 |
| `bootstrap_retrain` (5 resamples) | SHAP | 0.638407114624506 (0.6190891798418973–0.656319861660079) | 0.7124000000000001 | 0.24010818881006568 | 0.05670321010053158 | 0.022000000000000002 |
| `bootstrap_retrain` (5 resamples) | LIME | 0.8079407114624507 (0.7918026185770752–0.822746195652174) | 0.7824000000000001 | 0.0938480361696743 | 0.05670321010053158 | 0.022000000000000002 |
| `model_seed` (5 model seeds) | SHAP | 0.8558359683794469 (0.844093033596838–0.8670738636363636) | 0.8815999999999999 | 0.09952979127739958 | 0.021409552793949838 | 0.01 |
| `model_seed` (5 model seeds) | LIME | 0.9607524185249703 (0.9539704027146935–0.9666471652996261) | 0.9395999999999998 | 0.023962160442012714 | 0.021409552793949838 | 0.01 |

Table 5.5 reveals a sharp structural contrast between the two methods (also illustrated for `input_noise` in Figure 5.6):
- **Explainer determinism vs. sampling variance:** With fixed inputs and model (`explainer_seed`), interventional TreeSHAP is completely deterministic (`1.0` rank correlation, `0.0` L1 drift), whereas LIME exhibits Monte Carlo neighbourhood variance (`0.8894853574723663` rank correlation, `0.06066144681210109` L1 drift).
- **Input perturbation sensitivity:** Under valid 1% continuous noise (`input_noise`, fixed explainer seed), SHAP achieves slightly higher rank stability than LIME (`0.8737411067193678` vs. `0.8490652328367589`), while LIME has lower L1 shift (`0.07859747646708716` vs. `0.10843626028078786`) under an average model score shift of `0.048031256031244994` (`2.7%` decision flips).
- **Model retraining sensitivity:** Under `bootstrap_retrain` and `model_seed`, LIME is substantially more rank-stable (`0.8079407114624507` and `0.9607524185249703`) than SHAP (`0.638407114624506` and `0.8558359683794469`). A plausible explanation—consistent with [12]—is that TreeSHAP attributions depend directly on the fitted split paths across `400` boosted trees, which can reorganize under data resampling or stochastic subsampling (`subsample=0.8`, `colsample_bytree=0.8`) even when predicted scores shift modestly (`0.05670321010053158` and `0.021409552793949838`), whereas LIME's weighted ridge fit smooths over a `1500`-neighbour observed training pool.

![Per-applicant mean rank correlation under valid 1% input noise](../figures/stability_boxplot.png)
*Figure 5.6. Distribution of per-applicant mean Spearman rank correlations (`n = 100`) under valid 1% continuous Gaussian input perturbations with fixed explainer seeds (`04_stability_by_applicant.csv`).*

---

## E. Algorithmic Fairness, Credit-Limit Proxy Strata, and Sensitive-Feature Ablation

Fairness is evaluated on the seed-42 test set (`n = 7500`) across `gender`, `age_group` (`<30`, `30-45`, `>45`), and training-derived `credit_limit_group` terciles (`low`, `mid`, `high`, `05_fairness_by_group.csv` and `05_fairness_metrics.csv`). Both borrower-favourable (`non-default`, `yh == 0`) and adverse (`default`, `yh == 1`) selection outcomes are reported explicitly; neither represents observed loan approval. Importantly, `LIMIT_BAL` measures lender-granted credit limit (reflecting lender policy and prior credit access), not measured applicant income (`00_protocol.json`).

**Table 5.6. Group-Level Performance, Outcome Rates, and SHAP Sensitive-Feature Magnitudes (Seed-42 XGBoost, `05_fairness_by_group.csv`)**

| Attribute | Group | $n$ | Actual Default Rate | Adverse Selection Rate | Favourable Selection Rate | TPR (Default) | FPR (Default) | Mean \|SHAP SEX\| | Mean \|SHAP AGE\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gender | female | 4517 | 0.21186628293114898 | 0.16493247730794774 | 0.8350675226920523 | 0.4608150470219436 | 0.0853932584269663 | 0.009835886360448142 | 0.008075419419497864 |
| gender | male | 2983 | 0.23533355682199128 | 0.20449212202480724 | 0.7955078779751927 | 0.4772079772079772 | 0.12056115738711091 | 0.015480498423444554 | 0.010091453881351822 |
| age_group | 30-45 | 3884 | 0.2072605561277034 | 0.16040164778578786 | 0.8395983522142121 | 0.4372670807453416 | 0.08801558947710296 | 0.012782882349211676 | 0.004968579805585869 |
| age_group | <30 | 2380 | 0.22647058823529412 | 0.1915966386554622 | 0.8084033613445378 | 0.49536178107606677 | 0.10266159695817491 | 0.010104347940110748 | 0.008834273687538061 |
| age_group | >45 | 1236 | 0.25485436893203883 | 0.22330097087378642 | 0.7766990291262136 | 0.4984126984126984 | 0.12920738327904452 | 0.013681199308638863 | 0.021242670796689504 |
| credit_limit_group | high | 2430 | 0.15761316872427983 | 0.07242798353909465 | 0.9275720164609054 | 0.3002610966057441 | 0.02979970688812897 | 0.010438319420150726 | 0.007705473783021798 |
| credit_limit_group | low | 2741 | 0.29478292593943817 | 0.2944180955855527 | 0.7055819044144473 | 0.5717821782178217 | 0.1784790481117434 | 0.013210647153170729 | 0.010683568144806302 |
| credit_limit_group | mid | 2329 | 0.2009446114212108 | 0.1597252039501932 | 0.8402747960498068 | 0.4252136752136752 | 0.09296077377753896 | 0.012465232052156345 | 0.007974029569895789 |

**Table 5.7. Aggregate Fairness Metrics and Sensitive-Feature Ablation (`05_fairness_metrics.csv`; Threshold `0.6549999999999999` Full vs. `0.58` Without `SEX`/`AGE`; Test ROC-AUC `0.7737329775519005` Full vs. `0.7727995105167386` Without `SEX`/`AGE`)**

| Attribute | Outcome | DP Diff | DP Ratio | EO Diff | DP Diff (no `SEX`/`AGE`) | EO Diff (no `SEX`/`AGE`) |
|---|---|---:|---:|---:|---:|---:|
| gender | favourable_nondefault | 0.039559644716859466 | 0.9526270108202401 | 0.035167898960144606 | 0.027578386593471005 | 0.022049022457132472 |
| gender | adverse_default | 0.03955964471685949 | 0.8065468521468986 | 0.03516789896014462 | 0.027578386593471033 | 0.022049022457132444 |
| age_group | favourable_nondefault | 0.06289932308799862 | 0.925084032237416 | 0.06114561766735682 | 0.054985351904252466 | 0.07258207630878438 |
| age_group | adverse_default | 0.06289932308799856 | 0.718320422692876 | 0.06114561766735682 | 0.05498535190425244 | 0.07258207630878433 |
| credit_limit_group | favourable_nondefault | 0.22199011204645813 | 0.7606761436233836 | 0.2715210816120777 | 0.25139889169643115 | 0.274739549672983 |
| credit_limit_group | adverse_default | 0.22199011204645808 | 0.2460038449574454 | 0.2715210816120776 | 0.2513988916964311 | 0.274739549672983 |

Three key findings emerge from Tables 5.6–5.7 and Figure 5.7:
1. **Modest gender and age disparities alongside substantial credit-limit disparities:** Under the favourable non-default outcome, demographic parity ratios are `0.9526270108202401` (`gender`) and `0.925084032237416` (`age_group`), versus `0.7606761436233836` for `credit_limit_group` (adverse DP ratio `0.2460038449574454`; equalized odds difference `0.2715210816120777`). Low-credit-limit clients (`n = 2741`) experience both higher observed default (`0.29478292593943817`) and much higher adverse selection (`0.2944180955855527`) than high-credit-limit clients (`n = 2430`, observed default `0.15761316872427983`, adverse selection `0.07242798353909465`).
2. **Risk-conditional disparities and group attribution distributions:** Even when conditioning on actual non-defaulters (`actual_outcome = 0`, `05_risk_conditional_groups.csv`), low-credit-limit non-defaulters (`n = 1933`) face an adverse false-positive rate of `0.1784790481117434` compared with `0.02979970688812897` for high-credit-limit non-defaulters (`n = 2047`). On the matched `100`-client attribution cohort (`05_group_attribution_distributions.csv`), `LIMIT_BAL` contributes positively toward default scores for low-limit clients (`n = 47`: SHAP `mean_signed = 0.06427532349882512`, LIME `0.02157294313958234`) and negatively for high-limit clients (`n = 35`: SHAP `mean_signed = -0.06166572817051538`, LIME `-0.02600072539891661`).
3. **Limits of feature-and-operating-point ablation:** Retraining XGBoost without `SEX` and `AGE` also alters the validation-tuned operating point (`0.6549999999999999` full vs. `0.58` without `SEX`/`AGE`, `run_all.py:474-487`), slightly reducing test ROC-AUC (`0.7737329775519005` to `0.7727995105167386`) and narrowing `gender` DP/EO differences (`0.039559644716859466` to `0.027578386593471005` and `0.035167898960144606` to `0.022049022457132472`). However, `age_group` EO difference *increases* (`0.06114561766735682` to `0.07258207630878438`) and `credit_limit_group` DP difference *increases* (`0.22199011204645813` to `0.25139889169643115`). Disparities thus persist after this feature-and-operating-point ablation, which neither demonstrates fairness nor rules out correlated proxy effects [13], [22], [24].

![Favourable non-default and adverse default selection rates by demographic and credit-limit group](../figures/fairness_by_group.png)
*Figure 5.7. Favourable (non-default) and adverse (default) selection rates across `gender`, `age_group`, and training-derived `credit_limit_group` strata (`05_fairness_by_group.csv`).*

---

## F. Counterfactual Results: Hypothetical Profile Edits

DiCE [25] was applied to `10` randomly sampled applicants flagged as predicted default (`yh == 1`, requesting `3` candidates per applicant across dense and sparse outputs). Because `BILL_AMT1`, `PAY_AMT1`, and `PAY_1` are historical snapshot measurements used here as current-period scenario proxies, older repayment histories, demographics, and `LIMIT_BAL` were frozen while only those three proxy features were permitted to vary—producing hypothetical profile edits under declared constraints rather than observed loan approvals or verified future recourse. Constraints required non-worsening status (`permitted_pay_statuses`: keep current `PAY_1` or improve to `-1`/`0`; `-1` cannot move to `0`, and `-2` stays unchanged), bill reduction covered by incremental next payment, and an assumed payment cap `max(observed PAY_AMT1, max(BILL_AMT1, 0) + 1000)` NT$ (`00_protocol.json`). Across `60` raw returned rows (`30` dense and `30` sparse), deduplication within each applicant yielded `38` unique profiles (`30` dense, `8` sparse; `22` duplicates), of which `27` passed every constraint and threshold check (`candidate_validity = 27/38 = 0.7105263157894737`), covering `9` of `10` applicants (`applicant_success_rate = 0.9`, `no_cf_found = 1`, `errors = 0`), with mean sparsity `1.7777777777777777` changed features and mean scaled L1 proximity `0.9865823846219434` (`summary.json`).

Three worked applicant examples from `06_recommendations.txt`, `06_counterfactuals.csv`, and `06_search_status.csv` illustrate the behavior and limits of these hypothetical profile edits:
1. **Single-feature payment edit (Applicant `6315`):** Starting at model default score `0.6600490808486938` (just above threshold `0.6549999999999999`, with `PAY_1 = 0`, `BILL_AMT1 = 4216.0`, `PAY_AMT1 = 2500.0`, `affordability_cap = 5216.0`), `4` of `6` unique candidates (`3` dense, `3` sparse) are valid. The rank-1 sparse candidate modifies a single feature (`PAY_AMT1: 2,500 -> 4,373`), achieving `L1_dist_scaled = 0.11139499797084211` and lowering the model default score to `0.6145946979522705`.
2. **Joint status and payment edit (Applicant `19817`):** Starting at `0.8598518371582031` (`PAY_1 = 2`, `BILL_AMT1 = 19946.0`, `PAY_AMT1 = 1593.0`, `affordability_cap = 20946.0`), `2` of `3` unique candidates are valid. Rank 1 shifts two features (`PAY_AMT1: 1,593 -> 10,165; PAY_1: 2 -> 0`), yielding `L1_dist_scaled = 1.5098120248831064` and dropping the default score to `0.3043031394481659`.
3. **Linked bill-reduction and payment edit vs. unsuccessful finite search (Applicants `24172` and `14588`):** For Applicant `24172` (initial score `0.7223392724990845`, `BILL_AMT1 = 18534.0`, `PAY_AMT1 = 0.0`, `PAY_1 = 1`), all `4` unique candidates are valid; rank 1 lowers `BILL_AMT1` (`18,534 -> 8,367`, reduction `10,167`) while increasing `PAY_AMT1` (`0 -> 12,541`) within `affordability_cap = 19534.0` (`L1_dist_scaled = 0.8848188607179183`, score `0.6302558183670044`) while leaving `PAY_1 = 1` unchanged. By contrast, for Applicant `14588`, all `3` unique candidates generated in finite search failed `balance_reduction_not_covered_by_incremental_payment` (`06_candidate_audit.csv`, `06_search_status.csv`), resulting in `no_cf_found` (`06_recommendations.txt`), which highlights that finite-search failure does not prove true infeasibility.

---

## G. Discussion Against Chapter 2 Research Questions and Contributions

Evaluating the results against the five contributions and seven dimensions framed in Chapter 2 (Table II) yields four overarching conclusions:
1. **Contribution 1 (SHAP vs. LIME alignment, quality, and runtime):** Aligning both methods in probability space reveals high directional sign agreement (`0.8319999999999999`) and consensus on the top two predictors (`PAY_1`, `LIMIT_BAL`), yet moderate rank correlation (`0.3706324110671937`) and top-5 Jaccard overlap (`0.38388888888888884`). Auditing local $R^2$ (`0.6507052805882678` mean, `0.18986275033732947` min) and reconstruction error (`0.06974979633924341`) confirms why agreement scores alone cannot measure explanation quality [1], [28].
2. **Contribution 2 (Separated stability):** Disentangling perturbation, seed, and resampling sources shows that SHAP's advantage in explainer-seed determinism (`1.0`) and 1% input-noise rank correlation (`0.8737411067193678`) reverses under model retraining (`0.638407114624506` bootstrap vs. `0.8079407114624507` for LIME), confirming that stability is regime-dependent rather than a single global ranking between explainers [12], [23].
3. **Contribution 3 (Fairness and credit-limit proxy disparities):** Whereas Chang et al. [10] reported near-zero global importance for `SEX` without conducting a formal fairness audit, formal group metrics and SHAP/LIME attribution distributions reveal substantial disparities across `credit_limit_group` (`DP ratio = 0.7606761436233836` favourable, `0.2460038449574454` adverse) that persist—and slightly widen—after the `SEX`/`AGE` feature-and-operating-point ablation (`run_all.py:474-487`), which neither demonstrates fairness nor rules out proxy effects [13], [15], [24].
4. **Contributions 4 and 5 (Constrained hypothetical edits in a unified pipeline):** Restricting DiCE to current-period bill/payment/status scenario proxies and enforcing post-hoc validation produces valid hypothetical profile edits under declared constraints for `9` of `10` applicants flagged as predicted default (`27/38` unique candidates), demonstrating both how counterfactuals complement feature attributions and how easily unconstrained counterfactual searches can propose invalid historical edits unless explicitly audited [16], [25].

All references `[1]`–`[39]` are listed in the unified bibliography [references.md](references.md).
