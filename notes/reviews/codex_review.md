• The main problems are mislabelled fairness results, incompatible SHAP/LIME comparisons, and historical
  edits presented as actionable counterfactual advice. Most README numbers match the CSVs; their
  interpretation is the larger issue.

  1. High — Fairness statistics are assigned to the wrong groups.
     run_all.py:178 (/D:/babu/project/run_all.py:178) assigns grouped .values positionally, although their
     order differs from MetricFrame rows. The same problem affects SEX/AGE attribution means at lines 179–
     180.

     I recreated the seed-42 split. Actual default rates are:

      Group                Correct rate
     ━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━
      <30                        0.2265
     ───────────────────  ──────────────
      30–45                      0.2073
     ───────────────────  ──────────────
      >45                        0.2549
     ───────────────────  ──────────────
      Low credit limit           0.2948
     ───────────────────  ──────────────
      Mid credit limit           0.2009
     ───────────────────  ──────────────
      High credit limit          0.1576

     05_fairness_by_group.csv:7 (/D:/babu/project/results/05_fairness_by_group.csv:7) incorrectly assigns
     0.2948 to high credit limits. Fix: join grouped statistics by group label, then regenerate outputs.
     The directly computed accuracy, TPR/FPR and aggregate DP/EO metrics are unaffected by this assignment
     bug.

  2. High — SHAP/LIME “agreement” compares different quantities.
     run_all.py:78 (/D:/babu/project/run_all.py:78) produces SHAP contributions in XGBoost log-odds space.
     run_all.py:96 (/D:/babu/project/run_all.py:96) extracts LIME regression coefficients for predicted
     probabilities.

     A coefficient’s sign describes the effect of increasing a feature; a SHAP sign describes the observed
     feature’s contribution relative to a background. Opposite signs need not indicate contradictory
     explanations. Consequently, the 0.468 sign agreement and rank comparisons cannot support the
     interpretation in README.md:38 (/D:/babu/project/README.md:38). Normalising plotted bars does not fix
     this.

     Fix: explain the same output, document reference/background choices, compare contributions rather
     than slopes, and assess fidelity separately. See the SHAP output definitions and LIME implementation.

  3. High — LIME’s synthetic neighbourhood contains invalid applicants.
     run_all.py:87 (/D:/babu/project/run_all.py:87) disables discretisation without declaring categorical
     features. SEX, EDUCATION, MARRIAGE and repayment-status codes therefore receive continuous Gaussian
     perturbations. Independent sampling also breaks related bill/payment histories and can create
     negative payments. Default sampling is centred on training means.

     Fix: specify categorical/status domains, constrain valid neighbourhoods, investigate correlations and
     locality, and report weighted surrogate R² plus prediction reconstruction error. Otherwise, apparent
     disagreement may reflect unrealistic neighbourhoods.

  4. High — Counterfactuals do not establish feasible future recourse.
     run_all.py:206 (/D:/babu/project/run_all.py:206) permits changes to already recorded payments, bills
     and repayment status, as well as lender-controlled credit limits. Their historical meanings are
     documented in base_paper_summary.md:18 (/D:/babu/project/notes/base_paper_summary.md:18).

     06_recommendations.txt:1 (/D:/babu/project/results/06_recommendations.txt:1) asks an applicant to
     change historical PAY_AMT2 from 2,400 to 74,482 and PAY_1 from 2 to −2. Here, −2 means “no
     consumption”; it is not simply “paid on time.” Thus “only actionable features” and “next repayment”
     in README.md:26 (/D:/babu/project/README.md:26) and README.md:57 (/D:/babu/project/README.md:57) are
     unsupported.

     Fix: describe these as hypothetical profile edits, or introduce a prospective observation horizon,
     immutable histories, linked payment/balance/status transitions, affordability constraints and lender
     approval constraints. Declare feature domains correctly instead of making every feature continuous at
     line 208. desired_class=0 is correctly oriented towards non-default, but a non-default prediction is
     not an observed loan approval.

  5. High — Fairness ratios measure the adverse class.
     run_all.py:170 (/D:/babu/project/run_all.py:170) treats 1 = predicted default as selection. The
     borrower-favourable class is 0 = predicted non-default. Current ratios are valid default-selection
     ratios, not approval ratios.

     From the group CSV, favourable-selection ratios are approximately 0.929 gender, 0.899 age, and 0.666
     credit limit, rather than 0.841, 0.786 and 0.352.

     Fix: label both outcomes explicitly or calculate favourable metrics using 1-y and 1-yh. Absolute DP
     difference and maximum EO difference remain unchanged when both labels are complemented. Current FPR
     represents false rejection among actual non-defaulters. This follows Fairlearn’s selection-rate
     definition.

  6. High — Stability mixes input sensitivity with explainer randomness.
     run_all.py:140 (/D:/babu/project/run_all.py:140) changes both the input and LIME’s seed, while SHAP
     remains deterministic. The separate rerun check uses only two seeds and at most 30 clients. Bootstrap
     retraining evaluates SHAP only, despite both-method coverage promised in chapter2.txt:80 (/D:/babu/
     project/notes/chapter2.txt:80).

     Fix: separate fixed-seed input perturbations, fixed-input seed variation, training resampling and
     model-seed variation; evaluate both explainers on identical clients. Constrain perturbations to valid
     domains and report prediction changes alongside explanation changes. Calculate uncertainty by
     applicant, recognising repeated perturbations are dependent.

  7. Medium — Counterfactual selection and failure reporting weaken the quality claims.
     run_all.py:224 (/D:/babu/project/run_all.py:224) reads final_cfs_df, overlooking DiCE’s separately
     generated sparse results. Line 238 selects the first candidate without ranking cost. Applicant 0’s
     first candidate has scaled distance 7.089, versus 3.931 for the second: 06_counterfactuals.csv:2 (/
     D:/babu/project/results/06_counterfactuals.csv:2).

     Lines 225–226 classify every exception as “no feasible counterfactual,” although configuration errors
     or finite search failure do not prove infeasibility. Validity averages only returned candidates.

     Fix: evaluate sparse candidates, revalidate constraints/predictions, rank by justified cost,
     distinguish errors from unsuccessful searches, and report requested/returned counts and applicant
     success. The README’s 10/10 success and 1.8 changed features are supported descriptively, not as
     feasibility or minimality guarantees.

  8. Medium — Wealth and legitimacy conclusions exceed the evidence.
     README.md:55 (/D:/babu/project/README.md:55) calls credit limit a “legitimate” signal and identifies
     wealth disparity. Granted credit reflects lender policy and prior credit access; no income or wealth
     is measured. Predictive usefulness does not establish legitimacy.

     Fix: call these credit-limit-group disparities, qualify the proxy, and add group supports,
     uncertainty and risk-conditional analysis. Dropping SEX/AGE demonstrates descriptive reductions on
     this split; it does not establish removal of proxy bias.

  9. Medium — Chapter 2 promises explanation quality and computational behaviour that are absent.
     chapter2.txt:78 (/D:/babu/project/notes/chapter2.txt:78) promises explanation quality, computational
     behaviour and group attribution analysis. The code discards LIME fidelity and records no timings.
     Agreement is not quality. run_all.py:179 (/D:/babu/project/run_all.py:179) reports only unsigned SHAP
     magnitudes for SEX/AGE, rather than broader attribution patterns across groups.

     Fix: add timing, local fidelity/reconstruction, defensible faithfulness evaluation, and aligned
     attribution distributions with uncertainty. Explicitly narrow “income” to credit-limit strata.
     Evaluate plausibility and affordability to substantiate the feasible-recourse promise.

  10. Medium — Validation and base-paper comparisons remain incomplete.
     run_all.py:50 (/D:/babu/project/run_all.py:50) uses one split, fixed settings and threshold 0.5.
     Weighted-model outputs are printed as P(default) without calibration evidence. The base summary
     identifies CV, threshold tuning and PR-AUC, while this code reports ROC-AUC: base_paper_summary.md:59
     (/D:/babu/project/notes/base_paper_summary.md:59).

     Fix: use validation data for model/threshold selection and calibration, report repeated-split
     uncertainty, explicitly defined PR-AUC/AP, and binary/macro/weighted metrics. Align experimental
     protocols before claiming predictive improvement. The README performance numbers themselves match the
     CSV.

  No files were edited; verification consisted of static review and read-only group-rate recalculation. I
