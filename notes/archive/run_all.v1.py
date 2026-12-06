"""Fair and Explainable AI for Financial Risk Management: SHAP, LIME and Counterfactual Analysis.

Runs the full proposed framework (Flowchart 2) end to end:
  1. preprocessing  2. four models + evaluation  3. SHAP vs LIME comparison
  4. explanation stability  5. fairness & bias  6. counterfactual recommendations
All tables go to results/, all figures to figures/.
Usage:  .venv/Scripts/python run_all.py  [--fast]
"""
import sys, warnings, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate, false_positive_rate, \
    demographic_parity_difference, equalized_odds_difference, demographic_parity_ratio
import dice_ml

warnings.filterwarnings("ignore")
FAST = "--fast" in sys.argv
SEED = 42
N_EXPLAIN = 20 if FAST else 100      # instances for SHAP-vs-LIME and stability
N_PERTURB = 3 if FAST else 10        # noisy copies per instance
N_CF = 3 if FAST else 10             # rejected applicants for counterfactuals
ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- 1. data
df = pd.read_csv(ROOT / "data" / "credit_default.csv").drop(columns="ID")
df = df.rename(columns={"default payment next month": "DEFAULT", "PAY_0": "PAY_1"})
# undocumented codes folded into "other" (UCI documentation: EDUCATION 1-4, MARRIAGE 1-3)
df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].between(1, 4), 4)
df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].between(1, 3), 3)
assert df.isna().sum().sum() == 0
y = df.pop("DEFAULT")
X = df
FEATS = list(X.columns)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()   # class imbalance handling
pd.DataFrame({"rows": [len(df)], "features": [len(FEATS)], "default_rate": [y.mean()],
              "train": [len(X_tr)], "test": [len(X_te)]}).to_csv(RES / "01_dataset_summary.csv", index=False)

# ---------------------------------------------------------------- 2. models
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced",
                                            n_jobs=-1, random_state=SEED),
    "XGBoost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="auc",
                             random_state=SEED, n_jobs=-1),
}
rows = []
for name, m in models.items():
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]; yh = (p >= 0.5).astype(int)
    rows.append({"model": name, "accuracy": accuracy_score(y_te, yh), "precision": precision_score(y_te, yh),
                 "recall": recall_score(y_te, yh), "f1": f1_score(y_te, yh), "roc_auc": roc_auc_score(y_te, p)})
perf = pd.DataFrame(rows).round(4)
perf.to_csv(RES / "02_model_performance.csv", index=False)
print(perf.to_string(index=False))
xgb = models["XGBoost"]
predict_fn = xgb.predict_proba

# ---------------------------------------------------------------- 3. SHAP and LIME
tree_expl = shap.TreeExplainer(xgb)
sv_test = tree_expl(X_te.iloc[:2000])
plt.figure(); shap.plots.bar(sv_test, max_display=15, show=False); plt.tight_layout()
plt.savefig(FIG / "shap_global_bar.png", dpi=150); plt.close("all")
plt.figure(); shap.plots.beeswarm(sv_test, max_display=15, show=False); plt.tight_layout()
plt.savefig(FIG / "shap_beeswarm.png", dpi=150); plt.close("all")
plt.figure(); shap.plots.waterfall(sv_test[0], max_display=12, show=False); plt.tight_layout()
plt.savefig(FIG / "shap_local_waterfall.png", dpi=150); plt.close("all")

lime_expl = LimeTabularExplainer(X_tr.values, feature_names=FEATS, class_names=["no default", "default"],
                                 discretize_continuous=False, mode="classification", random_state=SEED)

def proba_np(a):
    return predict_fn(pd.DataFrame(a, columns=FEATS))

def shap_vec(x):
    return tree_expl(pd.DataFrame([x], columns=FEATS)).values[0]

def lime_vec(x, seed=SEED):
    lime_expl.random_state = np.random.RandomState(seed)
    e = lime_expl.explain_instance(np.asarray(x, dtype=float), proba_np, num_features=len(FEATS), num_samples=2000)
    v = np.zeros(len(FEATS))
    for i, w in e.as_map()[1]:
        v[i] = w
    return v

def topk(v, k=5):
    return set(np.argsort(-np.abs(v))[:k])

def rank_corr(a, b):
    return spearmanr(np.abs(a), np.abs(b)).correlation

idx = rng.choice(len(X_te), N_EXPLAIN, replace=False)
sample = X_te.iloc[idx].values
S = np.array([shap_vec(x) for x in sample])
L = np.array([lime_vec(x) for x in sample])
agree = pd.DataFrame({
    "spearman_rank_corr": [rank_corr(s, l) for s, l in zip(S, L)],
    "top5_jaccard": [len(topk(s) & topk(l)) / len(topk(s) | topk(l)) for s, l in zip(S, L)],
    "sign_agreement_top5": [np.mean(np.sign(s[list(topk(s))]) == np.sign(l[list(topk(s))])) for s, l in zip(S, L)],
})
agree.describe().round(4).to_csv(RES / "03_shap_vs_lime_agreement.csv")
glob = pd.DataFrame({"feature": FEATS, "mean_abs_shap": np.abs(S).mean(0), "mean_abs_lime": np.abs(L).mean(0)})
glob["shap_rank"] = glob.mean_abs_shap.rank(ascending=False).astype(int)
glob["lime_rank"] = glob.mean_abs_lime.rank(ascending=False).astype(int)
glob.sort_values("shap_rank").to_csv(RES / "03_global_importance_shap_vs_lime.csv", index=False)
g = glob.sort_values("shap_rank").head(12)
ax = g.set_index("feature")[["mean_abs_shap", "mean_abs_lime"]].apply(lambda c: c / c.max()).plot.barh(figsize=(7, 5))
ax.invert_yaxis(); ax.set_xlabel("normalised mean |attribution|"); ax.set_title("Global importance: SHAP vs LIME")
plt.tight_layout(); plt.savefig(FIG / "shap_vs_lime_global.png", dpi=150); plt.close("all")
lime_expl.random_state = np.random.RandomState(SEED)
lime_expl.explain_instance(X_te.values[0].astype(float), proba_np, num_features=10, num_samples=2000) \
    .as_pyplot_figure().savefig(FIG / "lime_local_example.png", dpi=150, bbox_inches="tight"); plt.close("all")

# ---------------------------------------------------------------- 4. stability
# (a) small input perturbation: Gaussian noise = 1% of feature std, categorical/status columns untouched
cont = [i for i, f in enumerate(FEATS) if f.startswith(("LIMIT", "BILL", "PAY_AMT")) or f == "AGE"]
sd = X_tr.values.std(0)
stab = {"SHAP": {"perturb": [], "top5": []}, "LIME": {"perturb": [], "top5": []}}
for x, s0, l0 in zip(sample, S, L):
    for _ in range(N_PERTURB):
        xp = x.astype(float).copy(); xp[cont] += rng.normal(0, 0.01 * sd[cont])
        s1, l1 = shap_vec(xp), lime_vec(xp, seed=int(rng.integers(1e6)))  # fresh seed: as LIME behaves in practice
        for k, a, b in (("SHAP", s0, s1), ("LIME", l0, l1)):
            stab[k]["perturb"].append(rank_corr(a, b))
            stab[k]["top5"].append(len(topk(a) & topk(b)) / 5)
# (b) LIME run-to-run randomness (same input, different seed); SHAP TreeExplainer is deterministic
lime_rerun = [rank_corr(lime_vec(x, seed=1), lime_vec(x, seed=2)) for x in sample[:min(30, N_EXPLAIN)]]
# (c) model retraining on bootstrap resample: does global ranking hold?
boot_corr = []
base_rank = np.abs(tree_expl(X_te.iloc[:1000]).values).mean(0)
for b in range(3 if FAST else 5):
    bi = rng.choice(len(X_tr), len(X_tr), replace=True)
    mb = XGBClassifier(**xgb.get_params()).set_params(random_state=b).fit(X_tr.iloc[bi], y_tr.iloc[bi])
    boot_corr.append(spearmanr(base_rank, np.abs(shap.TreeExplainer(mb)(X_te.iloc[:1000]).values).mean(0)).correlation)
stab_tab = pd.DataFrame([
    {"method": k, "perturbation_rank_corr_mean": np.mean(v["perturb"]), "perturbation_rank_corr_std": np.std(v["perturb"]),
     "top5_retained_mean": np.mean(v["top5"])} for k, v in stab.items()])
stab_tab["same_input_rerun_rank_corr"] = [1.0, np.mean(lime_rerun)]
stab_tab["retrain_bootstrap_global_rank_corr"] = [np.mean(boot_corr), np.nan]
stab_tab.round(4).to_csv(RES / "04_explanation_stability.csv", index=False)
plt.figure(figsize=(6, 4))
plt.boxplot([stab["SHAP"]["perturb"], stab["LIME"]["perturb"]], tick_labels=["SHAP", "LIME"])
plt.ylabel("Spearman rank corr. (original vs perturbed)"); plt.title("Explanation stability under 1% input noise")
plt.tight_layout(); plt.savefig(FIG / "stability_boxplot.png", dpi=150); plt.close("all")

# ---------------------------------------------------------------- 5. fairness & bias
groups = pd.DataFrame(index=X_te.index)
groups["gender"] = X_te.SEX.map({1: "male", 2: "female"})
groups["age_group"] = pd.cut(X_te.AGE, [0, 29, 45, 120], labels=["<30", "30-45", ">45"])
# LIMIT_BAL (granted credit) is the dataset's closest proxy for income/wealth
groups["credit_limit_group"] = pd.qcut(X_te.LIMIT_BAL, 3, labels=["low", "mid", "high"])
yh = xgb.predict(X_te)
metrics = {"accuracy": accuracy_score, "selection_rate(pred default)": selection_rate,
           "TPR": true_positive_rate, "FPR": false_positive_rate}
fair_rows, by_group = [], []
sv_all = tree_expl(X_te).values
for attr in groups:
    mf = MetricFrame(metrics=metrics, y_true=y_te, y_pred=yh, sensitive_features=groups[attr])
    t = mf.by_group.reset_index().rename(columns={attr: "group"}); t.insert(0, "attribute", attr)
    t["actual_default_rate"] = y_te.groupby(groups[attr], observed=True).mean().values
    t["mean_abs_shap_SEX"] = pd.Series(np.abs(sv_all[:, FEATS.index("SEX")])).groupby(groups[attr].values, observed=True).mean().values
    t["mean_abs_shap_AGE"] = pd.Series(np.abs(sv_all[:, FEATS.index("AGE")])).groupby(groups[attr].values, observed=True).mean().values
    by_group.append(t)
    fair_rows.append({"attribute": attr,
                      "demographic_parity_diff": demographic_parity_difference(y_te, yh, sensitive_features=groups[attr]),
                      "demographic_parity_ratio": demographic_parity_ratio(y_te, yh, sensitive_features=groups[attr]),
                      "equalized_odds_diff": equalized_odds_difference(y_te, yh, sensitive_features=groups[attr])})
by_group = pd.concat(by_group).round(4); by_group.to_csv(RES / "05_fairness_by_group.csv", index=False)
fair = pd.DataFrame(fair_rows).round(4)

# fairness-through-unawareness comparison: retrain XGBoost without SEX and AGE
blind = [f for f in FEATS if f not in ("SEX", "AGE")]
xgb_b = XGBClassifier(**xgb.get_params()).fit(X_tr[blind], y_tr)
yh_b = xgb_b.predict(X_te[blind])
fair["dp_diff_without_SEX_AGE"] = [demographic_parity_difference(y_te, yh_b, sensitive_features=groups[a]) for a in groups]
fair["eo_diff_without_SEX_AGE"] = [equalized_odds_difference(y_te, yh_b, sensitive_features=groups[a]) for a in groups]
fair["auc_full"] = roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1])
fair["auc_without_SEX_AGE"] = roc_auc_score(y_te, xgb_b.predict_proba(X_te[blind])[:, 1])
fair.round(4).to_csv(RES / "05_fairness_metrics.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (attr, t) in zip(axes, by_group.groupby("attribute", sort=False)):
    t.set_index("group")[["selection_rate(pred default)", "TPR", "FPR"]].plot.bar(ax=ax, rot=0, legend=ax is axes[0])
    ax.set_title(attr); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(FIG / "fairness_by_group.png", dpi=150); plt.close("all")

# ---------------------------------------------------------------- 6. counterfactuals
# Immutable: SEX, EDUCATION, MARRIAGE, AGE, past repayment status PAY_2..PAY_6, past bills BILL_AMT2..6.
ACTIONABLE = ["LIMIT_BAL", "PAY_1", "BILL_AMT1", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]
train_df = X_tr.assign(DEFAULT=y_tr.values)
d = dice_ml.Data(dataframe=train_df, continuous_features=FEATS, outcome_name="DEFAULT")
dm = dice_ml.Model(model=xgb, backend="sklearn")
dice = dice_ml.Dice(d, dm, method="random")
def ranges_for(r):
    """Feasible, applicant-specific bounds: limit at most doubled, bill only reduced, repayments within 99th pct."""
    pa = {f: [float(r[f]), float(max(r[f], X_tr[f].quantile(0.99)))] for f in ("PAY_AMT1", "PAY_AMT2", "PAY_AMT3")}
    return {"PAY_1": [-2, float(min(r.PAY_1, 0)) if r.PAY_1 > 0 else float(r.PAY_1)],
            "LIMIT_BAL": [float(r.LIMIT_BAL), float(2 * r.LIMIT_BAL)],
            "BILL_AMT1": [float(min(0, r.BILL_AMT1)), float(max(0, r.BILL_AMT1))], **pa}
rejected = X_te[xgb.predict(X_te) == 1].sample(N_CF, random_state=SEED)
cf_rows, recs = [], []
for rid, (ix, row) in enumerate(rejected.iterrows()):
    q = row.to_frame().T.astype(X_tr.dtypes.to_dict())
    try:
        res = dice.generate_counterfactuals(q, total_CFs=3, desired_class=0, features_to_vary=ACTIONABLE,
                                            permitted_range=ranges_for(row), random_seed=SEED)
        cfs = res.cf_examples_list[0].final_cfs_df
    except Exception as e:      # DiCE raises when no valid CF is found inside the permitted ranges
        recs.append(f"Applicant {rid}: no feasible counterfactual found ({type(e).__name__})"); continue
    if cfs is None or cfs.empty:
        recs.append(f"Applicant {rid}: no feasible counterfactual found"); continue
    p0 = predict_fn(q)[0, 1]
    for j, (_, cf) in enumerate(cfs.iterrows()):
        cf_x = cf[FEATS].to_frame().T.astype(X_tr.dtypes.to_dict())
        changed = {f: (row[f], cf[f]) for f in ACTIONABLE if not np.isclose(row[f], cf[f])}
        p1 = predict_fn(cf_x)[0, 1]
        cf_rows.append({"applicant": rid, "cf": j, "p_default_before": round(p0, 3), "p_default_after": round(p1, 3),
                        "valid": int(p1 < 0.5), "n_features_changed": len(changed),
                        "L1_dist_scaled": round(sum(abs(b - a) / sd[FEATS.index(f)] for f, (a, b) in changed.items()), 3),
                        "changes": "; ".join(f"{f}: {a:,.0f} -> {b:,.0f}" for f, (a, b) in changed.items())})
        if j == 0:
            recs.append(f"Applicant {rid} (P(default)={p0:.2f} -> {p1:.2f}): " +
                        "; ".join(f"change {f} from {a:,.0f} to {b:,.0f}" for f, (a, b) in changed.items()))
cf_tab = pd.DataFrame(cf_rows); cf_tab.to_csv(RES / "06_counterfactuals.csv", index=False)
(RES / "06_recommendations.txt").write_text("\n".join(recs), encoding="utf8")
cf_summary = {"applicants": N_CF, "with_valid_cf": int(cf_tab.groupby("applicant").valid.max().sum()) if len(cf_tab) else 0,
              "validity": float(cf_tab.valid.mean()) if len(cf_tab) else 0,
              "mean_sparsity(features changed)": float(cf_tab.n_features_changed.mean()) if len(cf_tab) else 0,
              "mean_scaled_L1_proximity": float(cf_tab.L1_dist_scaled.mean()) if len(cf_tab) else 0}

# ---------------------------------------------------------------- summary
summary = {"performance": perf.to_dict("records"), "shap_vs_lime": agree.mean().round(4).to_dict(),
           "stability": stab_tab.round(4).to_dict("records"), "fairness": fair.round(4).to_dict("records"),
           "counterfactuals": cf_summary}
(RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
