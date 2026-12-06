# Chapter 4: Implementation

## I. Implementation Overview and Environment

The framework is implemented as the sequential Python program `run_all.py`. It reads the cleaned-source CSV from the repository, fits the predictive models, constructs explanations and writes the resulting tables and figures. The implementation follows the methodological stages described in Chapter 3. Its explanation components implement SHAP and LIME [4], [5], while its scenario-search component uses the DiCE framework [25].

The commands below use the repository's Windows PowerShell layout and local virtual environment. No hardware specification or interpreter-version claim is inferred from measured execution times. The package pins are taken directly from `requirements.txt`; they identify the declared dependencies rather than independently verify the packages installed on every reproduction machine.

**Table 4.1. Declared library versions, transcribed from `requirements.txt`.**

| Package | Pinned version |
| --- | --- |
| fairlearn | 0.15.0 |
| lime | 0.2.0.1 |
| matplotlib | 3.11.2 |
| pandas | 3.1.2 |
| python-calamine | 0.10.0 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| shap | 0.54.1 |
| xgboost | 3.4.1 |
| dice-ml | 0.12 |

`scikit-learn` provides the comparator estimators, preprocessing pipeline, data splitting and predictive metrics. `xgboost` supplies the principal classifier. `shap`, `lime`, `fairlearn` and `dice-ml` provide the explanation, fairness and candidate-generation interfaces. `pandas` manages labelled tables, `scipy` supplies rank correlation, and `matplotlib` renders figures using the non-interactive `Agg` backend. `python-calamine` is declared in the dependency file but is not called by the CSV-based analysis script.

NumPy is imported by the program, but `requirements.txt` does not contain an explicit NumPy version pin. The file also does not specify the Python interpreter or a complete transitive dependency lock. Consequently, the listed direct-package pins support reproduction of the declared software setup without establishing a complete environment specification. The same seeds and package declarations do not imply identical wall-clock timings across hardware or process loads.

## II. Code Structure and Data Flow

The script is organised around the framework's analysis stages rather than separate executable modules. Configuration constants and helper functions precede or accompany each stage. The principal control variables are `SEED`, `SEEDS`, `N_EXPLAIN`, `N_PERTURB`, `N_CF`, `N_BOOT` and `LIME_SAMPLES`. The `FAST` flag changes the computational budgets and selected ensemble sizes; it does not disable the main kinds of analysis.

**Table 4.2. Implementation sections and their responsibilities.**

| Section | Main functions or objects | Implementation responsibility | Output family |
|---|---|---|---|
| Configuration and output setup | `FAST`, `ROOT`, `RES`, `FIG`, `save`, `timed` | Select output directories, initialise random-number generators and collect timing records | Protocol and runtime files |
| Data preparation | `df`, `X`, `y`, `FEATS`, `CATS`, `CONT`, `NONNEG` | Clean category codes, separate target and predictors, and define domains | `01_dataset_summary.csv` |
| Predictive evaluation | `split`, `make_models`, `tune_threshold`, `evaluate` | Fit each model per split, tune validation thresholds, evaluate test data and aggregate repeated splits | `02_*.csv` |
| SHAP and LIME | `make_tree`, `ObservedNeighbourLime`, `shap_vec`, `lime_vec` | Produce probability-output contributions and reconstruction/fidelity diagnostics | `03_*.csv`; explanation figures |
| Stability | `record_stability`, `retraining_weights`, `per_applicant` | Separate controlled perturbations and retraining, then aggregate by applicant | `04_*.csv`; stability figure |
| Fairness | `groups`, `MetricFrame`, `wilson`, `xgb_b` | Join group statistics by label, evaluate both outcomes and fit the sensitive-feature ablation | `05_*.csv`; fairness figure |
| Hypothetical edits | `DiceScoreModel`, `payment_cap`, `permitted_pay_statuses`, `ranges_for`, `validate_cf` | Generate candidates under scenario constraints, validate and rank them | `06_*.csv`; `06_recommendations.txt` |
| Checks and persistence | `self_check_counterfactual_constraints`, `protocol`, `summary` | Check invariant conditions and save the integrated run record | `00_protocol.json`; `summary.json`; `07_*.csv`; `run_log.txt` |

The stage ordering matters. `split` establishes the training, validation and test partitions before any estimator or training-derived feature scale is fitted. The main seed's fitted XGBoost model and validated threshold are retained after the repeated evaluation loop. Explanations and fairness then refer to that specific model, not to an average predictor assembled from the repeated splits. Bootstrap and model-seed experiments create separate fitted models only for the stability analysis.

### A. Training and Evaluation Functions

`make_models` returns the logistic-regression pipeline, decision tree, random forest and XGBoost estimators. Balanced weighting is used for the scikit-learn classifiers, while XGBoost receives a positive-class ratio calculated from the supplied target. The full and fast configurations select their estimator budgets in this function. Named controls include tree depth, ensemble size, learning rate, row subsampling, column subsampling and the model random seed. Their executable definitions remain in `run_all.py`, avoiding an alternative configuration that could diverge from the reproduction command.

`tune_threshold` evaluates the stored validation F1 grid and implements the higher-threshold tie rule. `evaluate` computes accuracy, ROC-AUC, average precision, Brier score and binary, macro and weighted precision, recall and F1. The original unqualified precision, recall and F1 column names are retained as aliases for the binary default-class measures. The seed-specific and repeated-split files therefore allow the reader to distinguish an operating-point result from variation over repeated data partitions.

The retained main split has seed `42`. Table 4.3 records each model's own validation-selected threshold from that split; the later explanation and candidate-search stages use XGBoost's recorded operating point.

**Table 4.3. Main-seed validation-selected thresholds, copied from `results/02_model_performance.csv`.**

| Model | seed | threshold |
| --- | --- | --- |
| Logistic Regression | 42 | 0.58 |
| Decision Tree | 42 | 0.575 |
| Random Forest | 42 | 0.4749999999999999 |
| XGBoost | 42 | 0.6549999999999999 |

The long decimal representations in this table are the stored CSV strings. They are not rounded display approximations. Threshold tuning is confined to validation data; test performance is subsequently computed at the selected threshold. The validation and test reliability bins in `02_calibration_diagnostics.csv` are diagnostics of the existing model outputs, not the output of a fitted probability recalibrator.

### B. Explanation Interfaces

`make_tree` explicitly requests probability-output, interventional TreeSHAP with the fixed training background [4]. `shap_vec` produces the applicant's feature vector of contributions, checks reconstruction against `predict_proba`, and records the quality and timing fields. Full-test SHAP values are additionally retained for the outcome-group analysis.

`ObservedNeighbourLime` overrides LIME's neighbourhood-generation hook while retaining the library's weighted surrogate fit [5]. It jointly samples nearby observed training profiles, encodes categorical equality to the explained applicant, and stores the transformed neighbourhood, inverse feature profiles and kernel distances. This controlled modification is important for reproduction: the resulting explanations should not be described as using LIME's default independent Gaussian neighbourhood.

`lime_vec` resets the explainer seed for each requested explanation, fits the default-output surrogate and converts its slopes into contributions centred on the weighted local mean. It records the surrogate intercept/reference term, local prediction, weighted R2, prediction reconstruction error, weighted RMSE, locality, effective neighbour count and continuous-correlation drift. The probability-output alignment permits a descriptive SHAP/LIME comparison, while the separate fidelity fields retain evidence that agreement alone cannot supply.

The global SHAP bar and beeswarm figures are generated from a leading subset of the test explanations. The cross-method global comparison instead uses the shared sampled explanation cohort. Consequently, the figures can differ in their aggregation population even though they explain the same main model. The full-test group SEX/AGE magnitude means and matched-cohort all-feature attribution distributions are likewise stored as distinct outputs.

![Global SHAP magnitude summary](../figures/shap_global_bar.png)

*Figure 4.1. Global mean absolute SHAP contributions for the plotted test subset. Source: `figures/shap_global_bar.png`.*

![SHAP contribution distribution](../figures/shap_beeswarm.png)

*Figure 4.2. Distribution of probability-output SHAP contributions across the plotted test subset. Source: `figures/shap_beeswarm.png`.*

### C. Controlled Stability and Labelled Fairness Tables

The stability loop uses the same applicant cohort for both explanation methods. Input-noise and retraining experiments reset the LIME seed to isolate the changed component, whereas `explainer_seed` changes the seed while retaining the input. The bootstrap branch recalculates `scale_pos_weight` from each sampled target and writes its class counts and resulting ratio to `04_retraining_class_weights.csv`. These records expose the fitted weighting decision rather than requiring it to be inferred from a nominal model configuration.

`record_stability` stores rank correlation, retained top-feature proportion, attribution distance, signed and absolute prediction changes, and threshold-decision changes. The subsequent grouping operation averages replicates within applicants before the uncertainty calculations. This separation implements the stability design motivated by prior LIME and SHAP studies [12], [23].

For fairness, the group-indexed `MetricFrame` table is joined with independently grouped outcomes using label-aware joins and uniqueness validation. The SEX and AGE attribution means are also grouped and joined by the same labels. This avoids assigning correctly computed statistics to the wrong group through a positional array operation. The favourable outcome uses complemented true and predicted labels, while the adverse outcome retains default as the positive class. Wilson rate intervals, group supports, conditional tables and attribution distributions accompany the aggregate disparity metrics [24].

### D. Threshold-Preserving DiCE Adapter and Candidate Accounting

DiCE's random-search implementation uses a default class boundary internally. `DiceScoreModel` supplies a monotonic score transformation so that its internal boundary corresponds to the main model's validation-selected threshold. For original score \(p\), selected threshold \(\tau\) and adapter output \(h_\tau(p)\),

\[
h_\tau(p)=
\begin{cases}
\dfrac{p}{2\tau}, & p<\tau,\\[4pt]
\dfrac{1}{2}+\dfrac{p-\tau}{2(1-\tau)}, & p\geq\tau.
\end{cases}
\tag{4.1}
\]

This transformation is used only at the search interface. Candidate validation, ranking outputs and reported before/after scores use the original XGBoost output. The adapter also converts DiCE's categorical string representation back to numeric feature values for model evaluation. It does not recalibrate the model or establish new probability estimates.

Generation and validation share `payment_cap` and `permitted_pay_statuses`. The former preserves observed payments above the assumed bill-based cap; the latter retains the current status and restricts status changes to the permitted non-regressing values. `validate_cf` independently checks the complete returned profile, including immutable fields, observed categorical domains, payment caps, bill direction and the linked bill/payment condition. DiCE's output label is not accepted as a substitute for recomputing the original model prediction.

Dense candidates are visited before sparse candidates. Numeric feature tuples identify duplicates within each applicant, and `06_candidate_audit.csv` records each unique candidate with its source, validation result, rejection reasons and full profile. `06_search_status.csv` distinguishes raw return counts from first-occurrence unique counts and duplicates. Accepted candidates are sorted by scaled cost, changed-feature count and resulting default score before rank labels and profile-edit text are written. The resulting search remains a finite candidate search without a minimum-cost or feasibility guarantee [25].

## III. Self-Checks and Failure Handling

Assertions are used to test specific invariants during the requested analysis rather than to replace the statistical evaluation. They operate at the point where data or outputs could become inconsistent.

**Table 4.4. Embedded checks and their purpose.**

| Check | Invariant examined |
|---|---|
| Prepared-data completeness | No missing value remains after the declared cleaning operations |
| LIME neighbourhood domains | Non-negative fields remain non-negative and categorical values occur in the training domains |
| SHAP reconstruction | Reference plus probability-space contributions reconstructs the model output within the coded numerical tolerance |
| LIME decomposition | The local baseline plus centred contributions reconstructs the fitted surrogate prediction |
| Input-noise category preservation | Perturbation leaves categorical and repayment-status values unchanged |
| Retraining class weights | The estimator receives the negative/positive ratio computed from the actual retraining target |
| Group joins | Group supports recover the test population and labelled actual-default rates match direct grouped calculations |
| Synthetic high-payment regression | An unchanged payment already above the bill-based margin remains admissible; a candidate above the shared cap is rejected |
| Status-domain regression | Current statuses remain admissible; paid-in-full cannot change to revolving credit |
| Candidate accounting | Duplicate counts are non-negative, unique-count totals match the audit, and valid unique counts match accepted candidates |

The synthetic payment test is implemented in `self_check_counterfactual_constraints`. It constructs a profile in which the observed payment is greater than the current bill plus the scenario margin. The generator and validator must agree on the resulting fixed payment bound. The same function checks representative repayment-status domains and the prohibited paid-in-full-to-revolving-credit transition. These checks target the edge cases directly and run before the DiCE searches.

A recognised DiCE finite-search exhaustion is recorded as `no_cf_found`. Other configuration or runtime exceptions are retained as `error`, including their exception text. The script persists search diagnostics and raises a final runtime error when any such search errors occurred. A completed process without these errors therefore indicates successful execution of the experimental pipeline; it does not imply that every applicant has an accepted edit or that an unsuccessful search proves infeasibility.

The synthetic checks, together with the numerical and group-accounting assertions, are part of the reproducible program. They do not establish complete test coverage of third-party libraries, causal validity of the scenario assumptions or portability of measured timings.

## IV. Computational Behaviour

### A. Timing Definition

Elapsed durations are recorded with `perf_counter`. For an explanation or applicant search,

\[
t_{i,m}=t_{\mathrm{end},i,m}-t_{\mathrm{start},i,m},\qquad
\overline t_m=\frac{1}{N_m}\sum_it_{i,m},\qquad
s_{t,m}=\sqrt{\frac{\sum_i(t_{i,m}-\overline t_m)^2}{N_m-1}}.
\tag{4.2}
\]

`07_explanation_runtimes.csv` contains individual timing records. The grouped runtime summary reports their count, mean, sample standard deviation, median, minimum and maximum by method and experiment. The timing unit is an explanation for SHAP or LIME and an applicant-level search for DiCE. DiCE durations must therefore not be interpreted as durations per returned candidate.

The recorded intervals exclude explainer construction and model fitting. SHAP comparison and stability calls include the additional model forward prediction used to check reconstruction; the full-test fairness SHAP loop times the explainer call alone. LIME timing includes neighbourhood generation, surrogate fitting and contribution construction, but excludes the subsequent extra prediction and correlation calculations used for some quality diagnostics. DiCE timing includes generation and candidate validation; the final sorting and report-writing operations follow the timed block. These boundaries explain why method and experiment labels must accompany any computational comparison.

### B. Recorded Full-Run Runtime

The protocol of the source snapshot records `fast=false`. Table 4.5 transcribes the final `results/07_runtime_summary.csv` values as stored, in seconds. No rounding, conversion to milliseconds, estimated hardware normalisation or inferred end-to-end runtime is applied.

**Table 4.5. Full-run explanation and search timings in seconds, copied from `results/07_runtime_summary.csv`.**

| method | experiment | count | mean | std | median | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DiCE | hypothetical_profile_edits | 10 | 3.0448070500046014 | 1.3741316539293023 | 2.644924499996705 | 1.9723822000087239 | 6.381789600010961 |
| LIME | bootstrap_retrain | 500 | 0.03849213899928145 | 0.0039181237982380095 | 0.03947334998520091 | 0.02376040001399815 | 0.0466339000267908 |
| LIME | comparison | 100 | 0.040574992002220825 | 0.003628937706974194 | 0.041235200042137876 | 0.0267265000147745 | 0.04732209997018799 |
| LIME | explainer_seed | 500 | 0.039111511198221705 | 0.004926109637868332 | 0.0401482000015676 | 0.024538600002415478 | 0.07003549998626113 |
| LIME | input_noise | 1000 | 0.04225185919983778 | 0.007591227735931858 | 0.04161494999425486 | 0.023760999960359186 | 0.09576850000303239 |
| LIME | model_seed | 500 | 0.04047971659852192 | 0.004913180748741864 | 0.041420299967285246 | 0.023529800004325807 | 0.0489540999988094 |
| SHAP | bootstrap_retrain | 500 | 0.021157884600455874 | 0.0030342775787590252 | 0.02206399998976849 | 0.011370700027327985 | 0.027288999990560114 |
| SHAP | comparison | 100 | 0.02361431400058791 | 0.0034599965422196116 | 0.02371769997989759 | 0.01283810002496466 | 0.031165099993813783 |
| SHAP | explainer_seed | 500 | 0.021693367599975318 | 0.0033518141811971886 | 0.022802149993367493 | 0.011565999942831695 | 0.02697089995490387 |
| SHAP | fairness | 7500 | 0.011494567786886668 | 0.0029810197448880125 | 0.011491150013171136 | 0.004399099969305098 | 0.17805789998965338 |
| SHAP | input_noise | 1000 | 0.020485048501228446 | 0.014904348524636601 | 0.02023185000871308 | 0.010467299958691001 | 0.47624519997043535 |
| SHAP | model_seed | 500 | 0.021234379399800673 | 0.0029662878459906492 | 0.02224854996893555 | 0.011358899995684624 | 0.0268686999916099 |

For the matched comparison cohort, the saved SHAP mean is 0.02361431400058791 seconds over 100 calls, while the LIME mean is 0.040574992002220825 seconds over 100 calls. DiCE's applicant-search mean is 3.0448070500046014 seconds over 10 searches. These values are copied directly from the corresponding rows of `07_runtime_summary.csv`; the units of the DiCE and explanation rows remain distinct.

These measurements describe the observed implementation and execution conditions. Because repeated calls share a machine and execution sequence, their standard deviations summarise variation among recorded calls rather than independent timing experiments across machines. No total training time or complete pipeline wall time is inferred by adding the listed group means.

## V. Reproduction Procedure

### A. Prepare the Environment

From the repository root in Windows PowerShell, create the local virtual environment if it is not already available, then install the declared dependency pins:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Retain the source dataset at `data/credit_default.csv` with its expected column names. The script derives paths from its own location and creates the required output directories. It has no dependency on an interactive plotting window because the `Agg` backend is selected before plotting.

### B. Run the Smoke Configuration and Full Analysis

The smoke configuration is invoked with:

```powershell
.venv/Scripts/python run_all.py --fast
```

The current implementation routes these outputs to `results_fast/` and `figures_fast/`. Its reduced computational budgets and selected ensemble sizes make it a pipeline check rather than the source of the full-run results in this report.

The full configuration is invoked separately:

```powershell
.venv/Scripts/python run_all.py
```

This configuration writes `results/` and `figures/`. It must be allowed to finish before numbers are copied into the report, because the script writes successive analysis tables during execution and writes the integrated summary near completion. Full-run reporting uses a completed `summary.json` whose protocol records `fast=false`, together with CSV files from that same completed run. Outputs from a prior run or the isolated fast directories should not be mixed into that snapshot.

### C. Verify the Generated Evidence

The dataset summary establishes the population and split sizes. The repeated-split file and its aggregate table establish the seed-specific operating points and variation. Explanation-quality, stability, fairness and candidate-audit files preserve the diagnostics underlying their respective figures and summary entries. `00_protocol.json` and the protocol embedded in `summary.json` document score interpretation, reference distributions, uncertainty units, candidate accounting and timing scope.

For counterfactual reporting, raw dense and sparse counts must reconcile with `returned_total`; first-occurrence source counts must reconcile with `unique_candidates`; and duplicates must equal raw returns minus unique profiles. The candidate-validity denominator is the unique-profile count, while applicant success uses the queried-applicant count. In the final full-run summary, raw returns are 30 dense and 30 sparse rows, with `returned_total=60`. The union contains `unique_candidates=38` and `duplicate_candidates=22`. The reported candidate-validity numerator is 27 and denominator is 38, giving the stored value 0.7105263157894737. The applicant counts are 9 with a valid edit among 10 queried, with stored applicant success 0.9, `no_cf_found=1` and `errors=0`. All values in this paragraph are transcribed from the `counterfactuals` object in `results/summary.json`.

Reproduction should also inspect `04_retraining_class_weights.csv` and the individual explanation timings, rather than relying exclusively on the combined summary. A successful program exit and passed embedded checks establish execution and declared invariants. Interpretation remains bounded by the documented limits: uncalibrated weighted-model scores, observational feature histories, local-surrogate approximation and finite constrained search.

## References

Reference identifiers retain the numbering used in Chapter 2; no new literature references are introduced.

[4] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4765–4774.

[5] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?' Explaining the predictions of any classifier," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min., 2016, pp. 1135–1144, doi: 10.1145/2939672.2939778.

[12] L. Lin and Y. Wang, "SHAP stability in credit risk management: A case study in credit card default model," Risks, vol. 13, no. 12, Art. no. 238, 2025, doi: 10.3390/risks13120238.

[23] G. Visani, E. Bagli, F. Chesani, A. Poluzzi, and D. Capuzzo, "Statistical stability indices for LIME: Obtaining reliable explanations for machine learning models," J. Oper. Res. Soc., vol. 73, no. 1, pp. 91–101, 2022, doi: 10.1080/01605682.2020.1865846.

[24] N. Kozodoi, J. Jacob, and S. Lessmann, "Fairness in credit scoring: Assessment, implementation and profit implications," Eur. J. Oper. Res., vol. 297, no. 3, pp. 1083–1094, 2022, doi: 10.1016/j.ejor.2021.06.023.

[25] R. K. Mothilal, A. Sharma, and C. Tan, "Explaining machine learning classifiers through diverse counterfactual explanations," in Proc. ACM Conf. Fairness, Accountability, Transparency (FAT*), 2020, pp. 607–617, doi: 10.1145/3351095.3372850.
