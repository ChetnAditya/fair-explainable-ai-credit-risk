# Summary of Yeo et al. (2025) — *A Comprehensive Review on Financial Explainable AI*

**Citation:** W. J. Yeo, W. Van Der Heever, R. Mao, E. Cambria, R. Satapathy, and G. Mengaldo, "A comprehensive review on financial explainable AI," *Artificial Intelligence Review*, vol. 58, Art. no. 189, 2025, doi: [10.1007/s10462-024-11077-7](https://doi.org/10.1007/s10462-024-11077-7). (Source: [survey.txt](file:///D:/BABU/project/notes/survey.txt))

**Scope of Survey:** Queries Google Scholar and Scopus, reviewing over 100 papers and providing a detailed breakdown of **68 FinXAI papers** across three financial task areas: credit evaluation (Table 1), financial prediction (Table 2), and financial analytics (Table 3) (**Section 1.1: Contribution**; **Section 2.4: Approach of FinXAI**).

---

## 1. Survey Taxonomy of XAI Methods

Yeo et al. (2025) situate XAI within three pillars of AI transparency—AI awareness, AI model explainability, and AI outcome explainability (**Section 1: Introduction**; **Section 2.1: Definition of XAI**)—distinguishing *interpretability* (how and why a model works) from *explainability* (explaining results in human terms). They classify FinXAI approaches along seven core dimensions (**Section 2.4: Approach of FinXAI**, Tables 1–3, Figs. 4–5):

1. **Modeling Injection Stage** (Mellon 2021, Fig. 4):
   - *Pre-modeling*: domain-knowledge feature mapping before model construction (e.g., Islam et al. 2019).
   - *Modeling*: architectural or objective constraints to build inherently transparent models (Section 6).
   - *Post-modeling*: external explanations applied after training; accounts for the majority of reviewed papers.
2. **Transparency**:
   - *Intrinsic (`Int`)*: inherently transparent white-box models (linear/logistic regression, decision trees, fuzzy logic, NAM/GGNAMS/EBM, interpretable ReLU networks), which exhibit hierarchical transparency classes—simulatability, decomposability, and algorithmic transparency (**Section 2.1**; **Section 6**)—and are inherently model-specific.
   - *Post-hoc (`PH`)*: external tools applied to black-box models; can be model-agnostic or model-specific.
3. **Proximity**:
   - *Local (`Loc`)*: explains an individual prediction/region of the dataset (preferred by end-users).
   - *Global (`Glo`)*: explains overall model weights, features, and decision logic (preferred by developers, domain experts, and regulators).
4. **Explanation Procedure** (Arrieta et al. 2020; **Sections 2.4, 3–5**):
   - *Visual Explanation (`Vis` / VE)*: model-specific (deconvolution/CLEAR, Grad-CAM, attention heatmaps, knowledge graphs) and model-agnostic (PDP, ALE, ICE).
   - *Explanation by Simplification (`Simp` / ES)*: interpretable surrogate approximations (LIME, SP-LIME, LIMER, logical rule extraction, policy distillation).
   - *Feature Relevance (`FR`)*: feature contribution scores (SHAP, TreeSHAP, RESHAPE, GIRP+SHAP, LRP, permutation importance, QII, ATE causal feature relevance); largest category in the survey.
   - *Explanation by Example (`Ex` / EE)*: representative dataset instances/prototypes (ProtoDash, KNN prototype selection).
   - *Text Explanation (`Text` / TE)*: natural-language generation or word substitution (GAN style transfer, SCD, GPT-2 SC-DBA, RL-aligned LLMs).
5. **Audience** (**Section 2.2: Distinction between FinXAI and XAI**, Fig. 2):
   - *End-Users (`EU`)* (low scrutiny, local proximity), *Developers (`Dev`)*, *Domain Experts (`DE`)*, and *Regulatory Authorities (`Reg`)* (highest scrutiny, global proximity, encompassing data traceability, design guidelines, and accountable personnel).
6. **Data Type**:
   - *Numerical* (Section 3, dominant), *Textual* (Section 4, minority), *Hybrid/Multimodal* (Section 5), and *Image* (only 1 study: Chen et al. 2020 on candlestick charts).
7. **Explanation Type** (Miller 2019) & **Evaluation (`Eval`)**:
   - *Factual (`Fact`)* ("Why X -> Y"), *Contrastive* ("Why X -> Y instead of Z"), and *Counterfactual (`CF`)* ("How to achieve Z by changing X"), paired with an *iterative evaluation* step in their audience-centric sequential selection framework (Fig. 5).

> **Citable sentence (Section 2.4: Approach of FinXAI; Section 2.2: Distinction between FinXAI and XAI):**
> Yeo et al. (2025) establish an audience-centric FinXAI taxonomy that classifies methods by modeling stage (pre-modeling, modeling, post-modeling), transparency (intrinsic vs. post-hoc), proximity (local vs. global), explanation procedure (visual, simplification, feature relevance, example-based, and textual), data modality, explanation type (factual, contrastive, counterfactual), and target audience scrutiny (Section 2.2, *Distinction between FinXAI and XAI*; Section 2.4, *Approach of FinXAI*).

---

## 2. What the Survey Says About Specific Topics

### 2.1 SHAP
- **Classification & Mechanism (Section 3.3: Feature relevance):** SHAP (Lundberg and Lee 2017) is a game-theoretic post-hoc *Feature Relevance* (`FR`) method computing additive Shapley values across feature coalitions (Eq. 2). Its popularity derives from three properties: complete additive approximation of $f(x)$, zero attribution for non-contributing features, and consistency tracking outcome contributions.
- **Prevalence & Financial Variants (Section 3.3; Section 5: XAI for hybrid information):** SHAP is the most widely used FR technique in the reviewed FinXAI papers because it supports both local and global explanations (Fig. 9). Reviewed variants include **TreeSHAP** for efficient ensemble-tree explanations and default-risk clustering (Bussmann et al. 2021; Yasodhara et al. 2021), **RESHAPE** for unsupervised deep learning in accounting anomaly audits (Müller et al. 2022), **GIRP + SHAP** for rule-style global tree partitioning (Demajo et al. 2020), and integrations with ALE (Crosato et al. 2021), KNN prototypes (Davis et al. 2022), GA counterfactuals (Cho and Shin 2023), LIME (Ghosh and Sanyal 2021), and Truth Default Theory (Zhang et al. 2020).
- **Limitations & Risks (Section 3.5; Section 7; Section 8.1; Section 8.3):**
  - *Actionability limit* (**Section 3.5: Summary of numerical features**): When multiple features (e.g., prior default, debt-to-income, household capital) contribute equally to a loan rejection, FR attributions give the applicant no clear course of action.
  - *Over-reliance & bias masking* (**Section 8.1: Over-reliance**): Practitioners absorb visual SHAP plots at face value due to confirmation bias (Kaur et al. 2020; Hohman et al. 2019), and SHAP may fail to surface sensitive variables like gender even when the underlying model filters disproportionately on gender.
  - *Evaluation gap* (**Section 8.3: Explanation evaluation**): Surrogate fidelity metrics cannot be directly applied to feature-relevance methods such as SHAP (Amparore et al. 2021).
  - *Ethical scope* (**Section 7: FinXAI and ethical goals**, Table 4): SHAP studies mainly serve *accessibility* (for technical users) and *trustworthiness*, rather than fairness or causality.

> **Citable sentence (Section 3.3: Feature relevance; Section 8.1: Over-reliance):**
> Although SHAP is the dominant feature-relevance method in financial XAI due to its additive local-and-global guarantees (Section 3.3, *Feature relevance*), Yeo et al. (2025) caution that practitioners frequently over-trust its visual attributions through confirmation bias without verifying faithfulness or hidden demographic bias (Section 8.1, *Over-reliance*).

### 2.2 LIME
- **Classification & Mechanism (Section 3.2: Explanation by simplification):** LIME (Ribeiro et al. 2016) is a model-agnostic post-hoc *Explanation by Simplification* (`ES`) method that approximates a black-box model locally by sampling perturbed subsets around instance $x$ and fitting a transparent surrogate $g$ minimizing fidelity loss plus complexity, $L(f, g, \pi_x) + \Omega(g)$ (Eq. 1, Fig. 8).
- **Extensions & Financial Uses (Section 3.2; Section 5):** Notes **SP-LIME** (Submodular Pick LIME) for non-redundant global coverage and **LIMER** (Yan et al. 2019), which adapts LIME to incorporate RegTech regulatory factors. Reviewed studies apply LIME to loan default ensembles (Misheva et al. 2021; Serengil et al. 2022), hybrid text+price stock forecasting (Bandi et al. 2021; Gite et al. 2021), and market fear prediction alongside SHAP (Ghosh and Sanyal 2021).
- **Strengths & Limitations (Section 3.3; Section 3.5; Section 7):**
  - *Surrogate faithfulness burden* (**Section 3.5**): ES methods delegate interpretability to a simpler surrogate and incur the burden of guaranteeing surrogate faithfulness ("little use for interpreting a low-fidelity solution" in **Section 3.2**).
  - *Lower reliability vs. permutation importance* (**Section 3.3**): Carta et al. (2022) compared permutation importance configurations against LIME in stock forecasting and showed better reliability over LIME.
  - *Unique fairness & privacy roles* (**Section 7: FinXAI and ethical goals**, Table 4): In the survey's ethical mapping, LIME-based ES studies (Misheva et al. 2021; Serengil et al. 2022) were the *only* reviewed FinXAI works used to detect socially discriminative features and improve *fairness*; Section 7 also notes LIME's local synthetic sampling avoids exposing other real instances, aiding privacy.

> **Citable sentence (Section 3.2: Explanation by simplification; Section 7: FinXAI and ethical goals):**
> Yeo et al. (2025) categorize LIME as a local explanation-by-simplification surrogate whose usefulness depends on local fidelity (Section 3.2, *Explanation by simplification*), and observe that LIME-based bias inspection was the only reviewed technique explicitly targeting fairness in their ethical-goal mapping (Section 7, *FinXAI and ethical goals*).

### 2.3 Counterfactuals
- **Definition & Scarcity (Section 1.1: Contribution; Section 2.4: Approach of FinXAI):** Counterfactuals answer *"how to achieve Z by changing X"* (Miller 2019), finding minimal input perturbations that flip a prediction. The authors observed a general scarcity of counterfactual FinXAI studies and had to search for them explicitly (**Section 1.1**).
- **Reviewed Approaches Across Modalities:**
  - *Numerical*: VAE + probit latent manipulation evaluated with MMD for credit loans (Zhang et al. 2022a, 2022b, **Section 3.1**); SHAP + Genetic Algorithm minimizing altered feature count and maximizing feasibility for bankruptcy (Cho and Shin 2023, **Section 3.3**); *positive* counterfactuals showing safety margins before an approved loan flips to rejection (Grath et al. 2018, **Section 3.3**); DiCE for causal variable analysis in ATM fraud (Vivek et al. 2022, **Section 3.3**); counterfactual stress scenario generation in credit scoring (Bueff et al. 2022, **Section 3.3**); and KNN/Shapley prototype-based counterfactuals (Davis et al. 2022, **Section 3.4**).
  - *Textual*: Sampling and Contextual Decomposition (SCD) swapping salient words with antonyms in financial news transformers (Yang et al. 2020, **Section 4.1**), and GAN style transfer turning loan denial reasons into actionable advice (Srinivasan et al. 2019, **Section 4.1**).
- **Psychological Appeal vs. Privacy Risk (Section 7; Section 8.2):**
  - *Human preference & trust*: Counterfactuals align with human preference for selective, contrastive explanations (**Section 2.4**; **Section 8.2: Social aspects**), mitigate under-appreciation of explanations, and improve *trustworthiness* by providing actionable recourse (**Section 7**).
  - *Privacy leakage & model extraction* (**Section 7: FinXAI and ethical goals**): Citing Sokol and Flach (2019), counterfactuals can act as a "double-edged sword" by leaking sensitive features (e.g., location, income, marital status) or enabling competitors to reverse-engineer decision boundaries.

> **Citable sentence (Section 2.4: Approach of FinXAI; Section 7: FinXAI and ethical goals):**
> Yeo et al. (2025) highlight counterfactual explanations as preferred actionable, contrastive explanations that build user trust by revealing minimal feature changes to flip outcomes (Section 2.4, *Approach of FinXAI*; Section 8.2, *Social aspects*), while warning that overly expressive counterfactuals create a fidelity–privacy trade-off by risking sensitive data leakage and model reverse-engineering (Section 7, *FinXAI and ethical goals*).

### 2.4 Stability / Robustness
- **Confidence–Stability Link (Section 2.3: Reasons for FinXAI):** Stability is tied directly to the ethical goal of *Confidence*: "Stability in the prediction can be used to access a model's confidence while explanations provided by the model should only be trusted if it produces results that are consistent across different data inputs."
- **Findings in Reviewed Methods (Section 3.3; Section 7):**
  - Müller et al. (2022) evaluated RESHAPE against SHAP variants using quantitative metrics for *fidelity, stability, and robustness* (**Section 3.3**).
  - Rawal et al. (2023) used causal Average Treatment Effect (ATE) estimation to validate correlation-based FR rankings for *robust* explanations (**Section 3.3**).
  - Carta et al. (2022) showed permutation importance configurations achieved higher *reliability* than LIME in stock forecasting (**Section 3.3**).
  - However, *Confidence* (stability/consistency across inputs) has minimal coverage in **Table 4** (**Section 7**), limited to a handful of EE and TE works (Davis et al. 2022; Demajo et al. 2020; Yuan and Zhang 2020).
- **Methodological & Faithfulness Concerns (Section 8.3; Section 8.5):** Notes train–test distributional shift and retraining infeasibility when testing explanation reliability (Turbé et al. 2023, **Section 8.3**), doubts over whether attention or post-hoc tools faithfully reflect model reasoning (Serrano and Smith 2019; Jacovi and Goldberg 2020), and a call for "more sophisticated and robust transparent machine learning models" (**Section 8.5: Better transparent models**). Note: Yeo et al. do *not* synthesize dedicated perturbation/resampling/retraining stability experiments comparing SHAP and LIME.

> **Citable sentence (Section 2.3: Reasons for FinXAI; Section 7: FinXAI and ethical goals):**
> Yeo et al. (2025) state that explanations should only be trusted when they remain consistent across inputs as a basis for model confidence (Section 2.3, *Reasons for FinXAI*), yet report that confidence and robustness remain severely under-addressed across existing FinXAI studies (Section 7, *FinXAI and ethical goals*).

### 2.5 Fairness
- **Regulatory & Ethical Imperative (Section 2.2; Section 2.3):** Regulators prioritize detecting model biases and unfair treatment across end-users (**Section 2.2**). MAS FEAT principles explicitly mandate Fairness, and Rizinski et al. (2022) found *fairness* and integrity in financial ethics have the strongest correlation with AI ethics (**Section 2.3**). Fairness is defined as delivering AI solutions and explanations equally to all stakeholders while eliminating biases (**Section 2.3**).
- **Coverage in Reviewed FinXAI Literature (Section 3.2; Section 7, Table 4):** Only two reviewed works—Misheva et al. (2021) and Serengil et al. (2022)—used LIME (`ES`) to detect socially discriminative features and prevent social bias (**Section 3.2**). Consequently, **Section 7** concludes that ES is "the only approach that was used for improving fairness in finance" and classifies fairness as "very limited" in FinXAI research.
- **Blind Spots & Transparency Advocacy (Section 8.1; Section 8.5):** Post-hoc explanations can conceal unfairness—for example, a credit-scoring explanation may omit gender as an influential factor even when the model disproportionately filters applicants by gender (**Section 8.1**). Citing Lipton (2018), **Section 8.5** argues that inherently transparent models facilitate bias detection and fairness.

> **Citable sentence (Section 7: FinXAI and ethical goals; Section 8.1: Over-reliance):**
> Yeo et al. (2025) find that fairness remains severely under-explored in financial XAI—with LIME-based simplification representing the only reviewed method explicitly applied to bias detection (Section 7, *FinXAI and ethical goals*)—and warn that post-hoc explanations can mask discriminatory filtering such as gender bias in credit assessment (Section 8.1, *Over-reliance*).

### 2.6 Explanation Evaluation Metrics
- **Prevalent Proxy Fallacy (Section 2.4; Tables 1–3):** Across Tables 1–3, only a small minority of papers include any explanation evaluation (`Eval`; Table 3 reports *zero* evaluation metrics). A "vast majority of the reviewed papers focused only on evaluating the performance of the prediction model and consider it as a proxy for the quality of the explanation," which Yeo et al. explicitly reject as inadequate (**Section 2.4**; **Section 8.3**).
- **Existing Evaluation Approaches (Section 2.4; Sections 3–4; Section 8.3):**
  - *Three broad evaluation sources* (**Section 2.4**): human expert assessment (Yang et al. 2020), alignment with financial ethical goals (Adams and Hagras 2020), and statistical methods (Müller et al. 2022).
  - *Specific metrics cited*: **Maximum Mean Discrepancy (MMD)** for counterfactual flip rate and minimal change (Zhang et al. 2022a, 2022b, **Section 3.1**); **fidelity, stability, and robustness** for RESHAPE (Müller et al. 2022, **Section 3.3**); **precision and recall** against financial risk lexicons/expert lists (Lin et al. 2021, **Section 4.2**); **fluency and utility** for NLG text explanations (Yuan and Zhang 2020, **Section 4.1**); **surrogate fidelity** for ES (though inapplicable to SHAP, Amparore et al. 2021, **Section 8.3**); **goodness/satisfaction** feedback (Hoffman et al. 2018, **Section 8.3**); **trait-based LLM checks** (Jie et al. 2024, **Section 8.3**); and **synthetic time-series ranking/score metrics** avoiding train-test shift and retraining (Turbé et al. 2023, **Section 8.3**).
- **Plausibility vs. Faithfulness & Lack of Consensus (Section 8.3: Explanation evaluation):** Evaluation is split between statistical metrics (F1, accuracy, t-test) and human expert judgment (**plausibility**), which must be kept distinct from **faithfulness** (true reflection of model reasoning; Jacovi and Goldberg 2020; Agarwal et al. 2024). Cross-method comparison is rare due to incompatible explanation structures, and no consensus metric exists; evaluation criteria must be defined relative to specific objectives and target audiences (**Section 8.3**, Fig. 5).

> **Citable sentence (Section 2.4: Approach of FinXAI; Section 8.3: Explanation evaluation):**
> Yeo et al. (2025) observe that most financial XAI studies rely on predictive accuracy as an invalid proxy for explanation quality rather than conducting formal explanation evaluation (Section 2.4, *Approach of FinXAI*), and stress that future consensus metrics must separate human-judged plausibility from objective faithfulness while aligning evaluation criteria with the target audience and objective (Section 8.3, *Explanation evaluation*).

### 2.7 Open Challenges
Yeo et al. (2025) synthesize seven core challenges and future directions in **Section 8 (Challenges and future directions)**, complemented by ethical gaps in **Section 7** and LLM risks in **Section 1**:
1. **Over-reliance & confirmation bias (Section 8.1):** Practitioners over-trust popular tools like SHAP and mistake plausible plots for faithful reasoning.
2. **Social & cognitive mismatch (Section 8.2):** Selective human attention (Miller 2019), cognitive overload from large feature rankings, and user under-appreciation; calls for contrastive/counterfactual framing informed by psychology and social sciences.
3. **Lack of explanation evaluation & standardization (Section 8.3):** Scarcity of quantitative/comparative metrics, conflation of plausibility with faithfulness, distributional shift/retraining infeasibility, and bank–regulator sufficiency gaps (Kuiper et al. 2022).
4. **Performance–interpretability trade-off (Section 8.4):** Tension between simple transparent models in noisy financial data and complex black boxes requiring surrogate/post-hoc engineering; recommends transparent models first when performance suffices.
5. **Need for better transparent models (Section 8.5):** Doubt over post-hoc/attention faithfulness motivates developing stronger inherently interpretable architectures (Rudin 2019; Lipton 2018).
6. **Human-centric & interactive XAI (Section 8.6):** Explanations must become bidirectional and interactive using HCI principles (e.g., What-If Tool, Microsoft Responsible AI widgets).
7. **Multimodal & NLP-integrated XAI (Section 8.7):** Over-reliance on numerical features; underuse of abundant textual/multimodal data and natural-language explanations.
8. **Under-studied ethical goals & LLM hallucinations (Section 1; Section 7):** Severe research gaps in *privacy preservation* (counterfactual data leakage), *transferability* (catastrophic forgetting; potential of neurosymbolic AI), *fairness*, *confidence*, and *causality*, alongside hallucination/opacity risks in financial LLMs (e.g., BloombergGPT, FinGPT).

> **Citable sentence (Section 8: Challenges and future directions; Section 7: FinXAI and ethical goals):**
> Yeo et al. (2025) identify seven major open challenges in FinXAI—over-reliance and confirmation bias, social and cognitive mismatch, lack of faithfulness-oriented evaluation standards, the performance–interpretability trade-off, underdeveloped inherently transparent models, limited HCI-driven interactivity, and scarce multimodal integration (Section 8, *Challenges and future directions*)—alongside critical ethical research gaps in privacy preservation, transferability, fairness, confidence, and causality (Section 7, *FinXAI and ethical goals*).

---

## 3. Survey Points That `chapter2.txt` Misses

In [chapter2.txt](file:///D:/BABU/project/notes/chapter2.txt), Yeo et al. (2025) (`[1]`) is cited only three times—twice generically for the performance–interpretability trade-off and cross-study incomparability (Section I, p. 1; Section II.D, p. 6) and once as a single row in Table I (Row 20, p. 5: *"FinXAI taxonomy | Review only | Calls for evaluation standards"*). Consequently, `chapter2.txt` misses the following substantive points from the survey:

1. **Audience-Centric Hierarchy and Stakeholder Mismatch (Yeo et al. Sects. 2.2, 8.3; Figs. 2, 5):**
   - `chapter2.txt` mentions applicants, loan officers, and regulators in passing (Section I), but ignores Yeo et al.'s core structural claim that FinXAI must map *proximity* (local vs. global), *scrutiny level*, and *explanation format* to specific audiences (End-Users vs. Developers/Domain Experts vs. Regulators), and ignores the documented perception gap between banks and supervisory authorities over what counts as sufficient explanation (Kuiper et al. 2022).
2. **Full FinXAI Taxonomy Across Procedures, Injection Stages, and Data Modalities (Yeo et al. Sects. 2.4, 3–6, Tables 1–3):**
   - `chapter2.txt` reduces credit-risk XAI to tabular/numerical global feature importance, SHAP, LIME, and counterfactuals. It omits pre-modeling and in-modeling injection stages (Fig. 4), Visual Explanations (PDP, ALE, ICE, attention/Grad-CAM), Explanation by Example (ProtoDash, KNN prototypes), Text Explanations, and Hybrid/Multimodal FinXAI.
3. **Advances in Inherently Transparent / Glass-Box Models (Yeo et al. Sects. 2.1, 6, 8.4–8.5):**
   - `chapter2.txt` treats white-box models as simply underperforming and moves directly to post-hoc XAI on XGBoost. It misses Yeo et al.'s review of modern hybrid-transparent architectures (e.g., PLTR, GGNAMS, EBMs, interpretable ReLU networks, fuzzy-logic XAI) and Rudin's (2019) principle of prioritizing transparent models when performance is sufficient.
4. **Plausibility vs. Faithfulness, Confirmation Bias, and Over-Reliance (Yeo et al. Sects. 8.1, 8.3):**
   - While `chapter2.txt` cites Slack et al. (2020) on adversarial fooling, it misses Yeo et al.'s broader behavioral warning that practitioners over-trust SHAP visualizations due to confirmation bias (Kaur et al. 2020; Hohman et al. 2019) and confuse human *plausibility* with model *faithfulness* (Jacovi and Goldberg 2020; Agarwal et al. 2024)—as well as Amparore et al.'s (2021) point that surrogate fidelity metrics do not apply to SHAP.
5. **Counterfactual Privacy Leakage & Reverse-Engineering Risk (Yeo et al. Sect. 7):**
   - `chapter2.txt` frames counterfactuals solely as a positive recourse/stress-testing gap without noting Yeo et al.'s warning (via Sokol and Flach 2019) that counterfactuals can leak sensitive attributes and enable model reverse-engineering, creating a fidelity–privacy trade-off.
6. **Broader Ethical Goals: Causality, Confidence, Privacy, Transferability, and Regulatory Overlap (Yeo et al. Sects. 2.3, 7, Table 4):**
   - `chapter2.txt` focuses on GDPR "right to explanation," stability, and demographic fairness, omitting MAS FEAT principles, Rizinski et al.'s (2022) mapping between financial ethics and AI ethics, *causality vs. correlation* in feature relevance (Rawal et al. 2023; Vivek et al. 2022), *transferability* / neurosymbolic AI, and *privacy awareness*.
   - Furthermore, `chapter2.txt` claims links between fairness and explanations are *"limited to SHAP [13], [14]"* (Section II.C, p. 5), missing Yeo et al.'s finding (Section 7, Table 4) that LIME-based ES studies (Misheva et al. 2021; Serengil et al. 2022) were actually the primary FinXAI examples explicitly targeting bias/fairness in their survey.
7. **Cognitive Load, Selectivity, and Interactive / HCI-Driven XAI (Yeo et al. Sects. 8.2, 8.6):**
   - `chapter2.txt` does not address Miller's (2019) insights on selective explanations and cognitive overload from multi-feature rankings, nor Yeo et al.'s call for bidirectional, interactive XAI interfaces grounded in HCI (e.g., What-If Tool, Microsoft Responsible AI widgets).
8. **Misattribution of Stability/Fairness/Counterfactual Strand Separation to `[1]` and Evaluation Taxonomy (Yeo et al. Sects. 2.4, 8.3; `chapter2.txt` Sect. II.D):**
   - `chapter2.txt` cites `[1]` in Section II.D (p. 6) to support the claim that *"Stability, fairness and counterfactual actionability have each been studied, but separately and on different datasets, so results are hard to compare."* While Yeo et al. note scarce quantitative evaluation and cross-method comparisons (Section 8.3) and limited fairness/counterfactual coverage (Sections 1.1, 7), Yeo et al. do *not* actually review perturbation/resampling/retraining stability benchmarks of SHAP vs. LIME. Meanwhile, `chapter2.txt` omits Yeo et al.'s specific critique that most FinXAI papers misuse predictive metrics as a proxy for explanation quality (Section 2.4) and their three-category taxonomy of explanation evaluation (expert, ethical-goal, statistical).
9. **Financial LLMs and Multimodal / NLP Opportunities (Yeo et al. Sects. 1, 4, 5, 8.7):**
   - Outside credit-risk tabular models, `chapter2.txt` misses Yeo et al.'s coverage of textual/multimodal XAI and hallucination/transparency concerns in financial LLMs.
