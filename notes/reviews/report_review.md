# codex-review findings on report chapters (3 parts)
1. MEDIUM ch6:3,25, ch5:182 - fairness/proxy-bias overclaim. Say: disparities persist after a feature-and-operating-point ablation (threshold changed 0.655->0.58, run_all.py:474-487); does not demonstrate fairness nor rule out proxy effects. Call it a fairness-assessment pipeline.
2. MEDIUM ch5:191,206, ch6:28 - "rejected applicants" -> "applicants flagged as predicted default"; CFs are hypothetical profile edits under declared constraints (BILL_AMT1/PAY_AMT1/PAY_1 are also historical measurements used as scenario proxies).
3. MEDIUM ch5:91,94,97,100,103,146,184 - image links figures/*.png -> ../figures/*.png.
4. MEDIUM ch5:31 - calibration values must match results/02_calibration_diagnostics.csv verbatim: 0.44494232535362244, 0.19361702127659575 (CSV:76), 0.650955319404602 (CSV:78).
5. LOW - numbering: ch5 Figs 1-7 -> Figure 5.1-5.7, TABLE I-VII -> Table 5.1-5.7 (update prose refs); keep chapter2 "Table II" distinct (ch5:202).
6. LOW - references: new refs [26]+ must be numbered by first citation (currently [34],[27],[29],[37] in ch5:44,110,117); one bibliography report/references.md (chapter2 [1]-[25] + new), remove duplicated lists ch5:212-225 and ch6:54-67.
7. MEDIUM ch5:114, ch5:144, ch6:19, ch6:35, ch5:37 - mechanisms asserted without controlled evidence; report associations, qualify explanations as possible.
8. MEDIUM ch5:36, ch5:205 - Chang F1=0.80 averaging is uncertain (inference); Chang reports near-zero SEX importance without formal fairness audit, don't claim they inferred fairness.
9. LOW ch5:3 - provenance: say "transcribed or recomputed from specified files"; caption ch5:101 values are rounded as displayed.
PASSED: 470 numeric cells exact; ch3/4 match code.
