"""Credit-default evaluation and hypothetical profile edits. Run: run_all.py [--fast]."""
import json
import sys
from pathlib import Path
from time import perf_counter
import dice_ml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
    demographic_parity_ratio, equalized_odds_difference, false_positive_rate,
    selection_rate, true_positive_rate)
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

FAST = '--fast' in sys.argv
SEED, SEEDS = 42, [42, 43, 44, 45, 46]
N_EXPLAIN, N_PERTURB, N_CF = (20, 3, 3) if FAST else (100, 10, 10)
N_BOOT, LIME_SAMPLES = (3, 600) if FAST else (5, 2000)
ROOT = Path(__file__).parent
# fast smoke runs go to separate folders so they never overwrite the full-run results used in the report
RES, FIG = (ROOT / 'results_fast', ROOT / 'figures_fast') if FAST else (ROOT / 'results', ROOT / 'figures')
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
runtimes, quality = [], []


def save(frame, filename):
    frame.to_csv(RES / filename, index=False)


def timed(method, experiment, applicant, start, **extra):
    runtimes.append(dict(method=method, experiment=experiment, applicant=applicant,
                         seconds=perf_counter()-start, **extra))


# Negative bills are observed credits. Payments/limits/age are non-negative;
# repayment status codes -2/-1 are categories, not negative monetary amounts.
df = pd.read_csv(ROOT / 'data' / 'credit_default.csv').drop(columns='ID')
df = df.rename(columns={'default payment next month': 'DEFAULT', 'PAY_0': 'PAY_1'})
df['EDUCATION'] = df.EDUCATION.where(df.EDUCATION.between(1, 4), 4)
df['MARRIAGE'] = df.MARRIAGE.where(df.MARRIAGE.between(1, 3), 3)
assert not df.isna().any().any()
y, X = df.DEFAULT, df.drop(columns='DEFAULT')
FEATS = list(X.columns)
CATS = ['SEX', 'EDUCATION', 'MARRIAGE'] + [f'PAY_{i}' for i in range(1, 7)]
CAT_IDX = [FEATS.index(f) for f in CATS]
CONT = [f for f in FEATS if f not in CATS]
CONT_IDX = [FEATS.index(f) for f in CONT]
NONNEG = ['LIMIT_BAL', 'AGE'] + [f'PAY_AMT{i}' for i in range(1, 7)]


def split(seed):
    train, test = train_test_split(X.index, test_size=.25, stratify=y, random_state=seed)
    train, val = train_test_split(train, test_size=.2, stratify=y.loc[train], random_state=seed)
    return X.loc[train], X.loc[val], X.loc[test], y.loc[train], y.loc[val], y.loc[test]


def make_models(seed, target):
    weight = (target == 0).sum() / (target == 1).sum()
    return {
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight='balanced', random_state=seed)),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=seed),
        'Random Forest': RandomForestClassifier(n_estimators=80 if FAST else 300, max_depth=10,
            class_weight='balanced', n_jobs=-1, random_state=seed),
        'XGBoost': XGBClassifier(n_estimators=100 if FAST else 400, max_depth=4,
            learning_rate=.05, subsample=.8, colsample_bytree=.8, scale_pos_weight=weight,
            eval_metric='logloss', n_jobs=4, random_state=seed)}


def tune_threshold(model, val, target):
    """Validation default F1; ties favour higher thresholds. Test untouched."""
    p = model.predict_proba(val)[:, 1]
    grid = np.linspace(.05, .95, 181)
    scores = np.array([f1_score(target, p >= t, zero_division=0) for t in grid])
    return float(grid[np.flatnonzero(scores == scores.max())[-1]])


def evaluate(target, p, threshold):
    pred = p >= threshold
    out = dict(accuracy=accuracy_score(target, pred), roc_auc=roc_auc_score(target, p),
        average_precision=average_precision_score(target, p), brier_score=brier_score_loss(target, p))
    for average in ('binary', 'macro', 'weighted'):
        for name, fn in (('precision', precision_score), ('recall', recall_score), ('f1', f1_score)):
            out[f'{name}_{average}'] = fn(target, pred, average=average, zero_division=0)
    out.update({name: out[f'{name}_binary'] for name in ('precision', 'recall', 'f1')})
    return out


print('Training four models on five train/validation/test splits...', flush=True)
rows, calibration = [], []
for seed in SEEDS:
    xt, xv, xe, yt, yv, ye = split(seed)
    fitted, thresholds = make_models(seed, yt), {}
    for name, model in fitted.items():
        model.fit(xt, yt)
        threshold = tune_threshold(model, xv, yv)
        thresholds[name] = threshold
        rows.append(dict(model=name, seed=seed, threshold=threshold,
            validation_brier=brier_score_loss(yv, model.predict_proba(xv)[:, 1]),
            **evaluate(ye, model.predict_proba(xe)[:, 1], threshold)))
        # Calibration evidence without claiming weighted scores are risk estimates.
        for part, xx, yy in (('validation', xv, yv), ('test', xe, ye)):
            score = model.predict_proba(xx)[:, 1]
            frame = pd.DataFrame({'bin': pd.cut(score, np.linspace(0, 1, 11), include_lowest=True),
                                  'score': score, 'default': np.asarray(yy)})
            for label, g in frame.groupby('bin', observed=True):
                calibration.append(dict(model=name, seed=seed, partition=part, bin=str(label),
                    n=len(g), mean_score=g.score.mean(), observed_default_rate=g.default.mean()))
    if seed == SEED:
        X_tr, X_val, X_te, y_tr, y_val, y_te = xt, xv, xe, yt, yv, ye
        models, main_thresholds = fitted, thresholds
    print(f'  split {seed} complete', flush=True)
repeated = pd.DataFrame(rows)
save(repeated, '02_repeated_split_metrics.csv')
perf = repeated[repeated.seed == SEED].copy()
save(perf, '02_model_performance.csv')
metric_cols = [c for c in repeated.select_dtypes('number') if c != 'seed']
perf_uncertainty = repeated.groupby('model')[metric_cols].agg(['mean', 'std'])
perf_uncertainty.columns = [f'{metric}_{stat}' for metric, stat in perf_uncertainty.columns]
save(perf_uncertainty.reset_index(), '02_model_performance_mean_std.csv')
save(pd.DataFrame(calibration), '02_calibration_diagnostics.csv')
save(pd.DataFrame([dict(rows=len(X), features=len(FEATS), default_rate=y.mean(),
    train=len(X_tr), validation=len(X_val), test=len(X_te))]), '01_dataset_summary.csv')
print(perf[['model', 'threshold', 'roc_auc', 'average_precision', 'f1']].to_string(index=False), flush=True)
xgb = models['XGBoost']
THRESHOLD = main_thresholds['XGBoost']
sd = X_tr.std(ddof=0).replace(0, 1).to_numpy()
background = X_tr.sample(32 if FAST else 64, random_state=SEED)


def make_tree(model):
    return shap.TreeExplainer(model, data=background, model_output='probability',
                              feature_perturbation='interventional')


class ObservedNeighbourLime(LimeTabularExplainer):
    """LIME kernel/ridge/R2 on whole nearby observed profiles, preserving joint histories.

    Only the sampling hook is overridden. Observed domains are valid, but these
    neighbourhoods do not establish temporal/causal feasibility.
    """
    def __init__(self, training):
        self.observed = training.to_numpy(dtype=float)
        self.joint_scale = training.std(ddof=0).replace(0, 1).to_numpy()
        super().__init__(self.observed, feature_names=FEATS, categorical_features=CAT_IDX,
            class_names=['non-default', 'default'], discretize_continuous=False,
            feature_selection='none', mode='classification', random_state=SEED)

    def _LimeTabularExplainer__data_inverse(self, data_row, num_samples):
        distance = ((self.observed - data_row) / self.joint_scale)**2
        distance[:, CAT_IDX] = (self.observed[:, CAT_IDX] != data_row[CAT_IDX]).astype(float)
        distance = distance.sum(axis=1)
        count = min(1500, len(distance))
        nearest = np.argpartition(distance, count-1)[:count]
        donor = self.random_state.choice(nearest, num_samples, replace=True)
        inverse = self.observed[donor].copy()
        inverse[0] = data_row
        for f in NONNEG:
            assert (inverse[:, FEATS.index(f)] >= 0).all()
        for j in CAT_IDX:
            assert np.isin(inverse[:, j], self.observed[:, j]).all()
        data = inverse.copy()
        data[:, CAT_IDX] = (inverse[:, CAT_IDX] == data_row[CAT_IDX]).astype(float)
        self.last_scaled = (data-self.scaler.mean_) / self.scaler.scale_
        self.last_distances = np.linalg.norm(self.last_scaled-self.last_scaled[0], axis=1)
        self.last_inverse = inverse
        return data, inverse


tree_expl = make_tree(xgb)
lime_expl = ObservedNeighbourLime(X_tr)


def shap_vec(x, model=xgb, tree=None, experiment='comparison', applicant=-1):
    start = perf_counter()
    expl = (tree if tree is not None else tree_expl)(pd.DataFrame([x], columns=FEATS))
    p = float(model.predict_proba(pd.DataFrame([x], columns=FEATS))[0, 1])
    error = abs(float(np.asarray(expl.base_values).ravel()[0]+expl.values[0].sum())-p)
    timed('SHAP', experiment, applicant, start)
    assert error < 1e-5, f'SHAP probability reconstruction failed: {error}'
    quality.append(dict(method='SHAP', experiment=experiment, applicant=applicant,
        reconstruction_error=error, model_default_score=p, local_r2=np.nan))
    return expl.values[0]


def lime_vec(x, seed=SEED, model=xgb, experiment='comparison', applicant=-1):
    start = perf_counter()
    lime_expl.random_state = np.random.RandomState(seed)
    e = lime_expl.explain_instance(np.asarray(x, dtype=float),
        lambda a: model.predict_proba(pd.DataFrame(a, columns=FEATS)), labels=(1,),
        num_features=len(FEATS), num_samples=LIME_SAMPLES)
    slopes = np.zeros(len(FEATS))
    for i, w in e.as_map()[1]:
        slopes[i] = w
    z = lime_expl.last_scaled
    weights = lime_expl.base.kernel_fn(lime_expl.last_distances)
    reference = np.average(z, axis=0, weights=weights)
    # Contributions relative to weighted local mean, not coefficient slopes.
    contributions = slopes*(z[0]-reference)
    baseline = float(e.intercept[1]+slopes @ reference)
    local_prediction = float(np.asarray(e.local_pred).ravel()[0])
    assert np.isclose(baseline+contributions.sum(), local_prediction)
    timed('LIME', experiment, applicant, start, seed=seed)
    surrogate = e.intercept[1]+z @ slopes
    target = model.predict_proba(pd.DataFrame(lime_expl.last_inverse, columns=FEATS))[:, 1]
    corr = np.nan_to_num(np.corrcoef(lime_expl.last_inverse[:, CONT_IDX], rowvar=False))
    train_corr = np.nan_to_num(np.corrcoef(lime_expl.observed[:, CONT_IDX], rowvar=False))
    quality.append(dict(method='LIME', experiment=experiment, applicant=applicant, seed=seed,
        reconstruction_error=abs(local_prediction-float(e.predict_proba[1])),
        model_default_score=float(e.predict_proba[1]), local_r2=float(e.score),
        surrogate_prediction=local_prediction, baseline=baseline,
        weighted_rmse=np.sqrt(np.average((target-surrogate)**2, weights=weights)),
        mean_scaled_distance=np.average(lime_expl.last_distances, weights=weights),
        effective_neighbours=weights.sum()**2/(weights @ weights),
        continuous_correlation_mae=np.abs(corr-train_corr).mean()))
    return contributions


def topk(v, k=5):
    return set(np.argsort(-np.abs(v))[:k])


def rank_corr(a, b):
    if np.ptp(np.abs(a)) == 0 or np.ptp(np.abs(b)) == 0:
        return float(np.array_equal(a, b))
    return float(spearmanr(np.abs(a), np.abs(b)).statistic)


# 3. Descriptive agreement: same probability output, explicitly different references.
idx = rng.choice(len(X_te), N_EXPLAIN, replace=False)
sample = X_te.iloc[idx]
print('Computing probability-space explanations...', flush=True)
S = np.array([shap_vec(x, applicant=i) for i, x in zip(sample.index, sample.to_numpy())])
L = np.array([lime_vec(x, applicant=i) for i, x in zip(sample.index, sample.to_numpy())])
agree = pd.DataFrame({'applicant': sample.index,
    'spearman_rank_corr': [rank_corr(s, l) for s, l in zip(S, L)],
    'top5_jaccard': [len(topk(s) & topk(l))/len(topk(s) | topk(l)) for s, l in zip(S, L)],
    'sign_agreement_top5': [np.mean(np.sign(s[list(topk(s))]) == np.sign(l[list(topk(s))])) for s, l in zip(S, L)]})
save(agree, '03_agreement_by_applicant.csv')
agree.drop(columns='applicant').describe().to_csv(RES / '03_shap_vs_lime_agreement.csv')
glob = pd.DataFrame({'feature': FEATS, 'mean_abs_shap': np.abs(S).mean(0), 'mean_abs_lime': np.abs(L).mean(0)})
for method in ('shap', 'lime'):
    glob[f'{method}_rank'] = glob[f'mean_abs_{method}'].rank(ascending=False, method='min').astype(int)
save(glob.sort_values('shap_rank'), '03_global_importance_shap_vs_lime.csv')
ax = glob.sort_values('shap_rank').head(12).set_index('feature')[['mean_abs_shap', 'mean_abs_lime']].plot.barh(figsize=(7, 5))
ax.invert_yaxis()
ax.set_xlabel('Mean absolute contribution to model default score')
plt.tight_layout()
plt.savefig(FIG / 'shap_vs_lime_global.png', dpi=150)
plt.close('all')
ax = pd.Series(L[0], index=FEATS).sort_values(key=abs).tail(12).plot.barh(figsize=(7, 5))
ax.set_xlabel('LIME probability contribution relative to local mean')
plt.tight_layout()
plt.savefig(FIG / 'lime_local_example.png', dpi=150)
plt.close('all')

# Faithfulness diagnostic: top5 versus random5 replacement with background values.
# Hybrids can be off-distribution; this is sensitivity evidence, not causal proof.
faithfulness = []
for method, vectors in (('SHAP', S), ('LIME', L)):
    for (ix, x), v in zip(sample.iterrows(), vectors):
        local_rng = np.random.default_rng(SEED+int(ix))
        for which, selected in (('top5', sorted(topk(v))),
                                 ('random5', local_rng.choice(len(FEATS), 5, replace=False))):
            hybrid = np.tile(x.to_numpy(dtype=float), (len(background), 1))
            hybrid[:, selected] = background.to_numpy()[:, selected]
            before = float(xgb.predict_proba(x.to_frame().T)[0, 1])
            change = before-xgb.predict_proba(pd.DataFrame(hybrid, columns=FEATS))[:, 1]
            faithfulness.append(dict(method=method, applicant=ix, replacement=which,
                mean_score_change=change.mean(), mean_abs_score_change=np.abs(change).mean()))
save(pd.DataFrame(faithfulness), '03_background_replacement_faithfulness.csv')

# 4. Fixed background, LIME reference data and applicants across all experiments.
# Retraining thresholds stay fixed to isolate model effects.
print('Running separated stability experiments...', flush=True)
stability = []
base_p = xgb.predict_proba(sample)[:, 1]


def record_stability(experiment, replicate, current, p):
    for method, base, vectors in (('SHAP', S, current[0]), ('LIME', L, current[1])):
        for j, (a, b) in enumerate(zip(base, vectors)):
            stability.append(dict(experiment=experiment, replicate=replicate, method=method,
                applicant=int(sample.index[j]), rank_corr=rank_corr(a, b),
                top5_retained=len(topk(a) & topk(b))/5, attribution_L1=float(np.abs(a-b).sum()),
                prediction_change=float(p[j]-base_p[j]), abs_prediction_change=float(abs(p[j]-base_p[j])),
                decision_changed=int((p[j] >= THRESHOLD) != (base_p[j] >= THRESHOLD))))


noise_rng = np.random.default_rng(SEED+1000)
for rep in range(N_PERTURB):
    noisy = sample.astype(float).copy()
    noisy.iloc[:, CONT_IDX] += noise_rng.normal(0, .01*sd[CONT_IDX], (len(sample), len(CONT_IDX)))
    for f in CONT:
        noisy[f] = noisy[f].clip(X_tr[f].min(), X_tr[f].max())
    for f in NONNEG:
        noisy[f] = noisy[f].clip(lower=0)
    noisy.AGE = noisy.AGE.round()
    assert np.array_equal(noisy[CATS], sample[CATS])
    ss = [shap_vec(x, experiment='input_noise', applicant=i) for i, x in zip(sample.index, noisy.to_numpy())]
    ll = [lime_vec(x, seed=SEED, experiment='input_noise', applicant=i) for i, x in zip(sample.index, noisy.to_numpy())]
    record_stability('input_noise', rep, (ss, ll), xgb.predict_proba(noisy)[:, 1])
for seed in SEEDS:
    # Reevaluate deterministic SHAP on identical clients; do not assume the result.
    ss = [shap_vec(x, experiment='explainer_seed', applicant=i) for i, x in zip(sample.index, sample.to_numpy())]
    ll = [lime_vec(x, seed=seed, experiment='explainer_seed', applicant=i) for i, x in zip(sample.index, sample.to_numpy())]
    record_stability('explainer_seed', seed, (ss, ll), base_p)
retraining_weights = []
for experiment, repetitions in (('bootstrap_retrain', range(N_BOOT)), ('model_seed', SEEDS)):
    for rep in repetitions:
        if experiment == 'bootstrap_retrain':
            bi = np.random.default_rng(SEED+rep).choice(len(X_tr), len(X_tr), replace=True)
            train, target, model_seed = X_tr.iloc[bi], y_tr.iloc[bi], SEED
        else:
            train, target, model_seed = X_tr, y_tr, rep
        negative_count, positive_count = int((target == 0).sum()), int((target == 1).sum())
        assert positive_count > 0
        resample_weight = negative_count/positive_count
        model = XGBClassifier(**xgb.get_params()).set_params(
            random_state=model_seed, scale_pos_weight=resample_weight)
        assert model.get_params()['scale_pos_weight'] == resample_weight
        retraining_weights.append(dict(experiment=experiment, replicate=rep,
            negative_count=negative_count, positive_count=positive_count,
            scale_pos_weight=resample_weight))
        model.fit(train, target)
        tree = make_tree(model)
        ss = [shap_vec(x, model=model, tree=tree, experiment=experiment, applicant=i)
              for i, x in zip(sample.index, sample.to_numpy())]
        ll = [lime_vec(x, seed=SEED, model=model, experiment=experiment, applicant=i)
              for i, x in zip(sample.index, sample.to_numpy())]
        record_stability(experiment, rep, (ss, ll), model.predict_proba(sample)[:, 1])
        print(f'  {experiment} {rep} complete', flush=True)
save(pd.DataFrame(retraining_weights), '04_retraining_class_weights.csv')
stability = pd.DataFrame(stability)
save(stability, '04_stability_replicates.csv')
stat_cols = ['rank_corr', 'top5_retained', 'attribution_L1', 'prediction_change', 'abs_prediction_change', 'decision_changed']
per_applicant = stability.groupby(['experiment', 'method', 'applicant'])[stat_cols].mean().reset_index()
save(per_applicant, '04_stability_by_applicant.csv')
# Applicant is the uncertainty unit; within-applicant repetitions are dependent.
stab_rows = []
for (experiment, method), g in per_applicant.groupby(['experiment', 'method']):
    row = dict(experiment=experiment, method=method, applicants=len(g))
    boot = np.random.default_rng(SEED).integers(0, len(g), (1000, len(g)))
    for metric in stat_cols:
        a = g[metric].to_numpy()
        lo, hi = np.quantile(a[boot].mean(axis=1), [.025, .975])
        row.update({f'{metric}_mean': a.mean(), f'{metric}_std': a.std(ddof=1),
                    f'{metric}_ci_low': lo, f'{metric}_ci_high': hi})
    stab_rows.append(row)
stab_tab = pd.DataFrame(stab_rows)
save(stab_tab, '04_explanation_stability.csv')
plot_data = per_applicant[per_applicant.experiment == 'input_noise']
plt.figure(figsize=(6, 4))
plt.boxplot([plot_data.loc[plot_data.method == m, 'rank_corr'] for m in ('SHAP', 'LIME')], tick_labels=['SHAP', 'LIME'])
plt.ylabel('Per-applicant mean rank correlation')
plt.title('Fixed-seed explanations under valid 1% input noise')
plt.tight_layout()
plt.savefig(FIG / 'stability_boxplot.png', dpi=150)
plt.close('all')

# 5. Explicit favourable/adverse outcomes, label joins, supports and uncertainty.
print('Computing fairness and group attribution distributions...', flush=True)
groups = pd.DataFrame(index=X_te.index)
groups['gender'] = X_te.SEX.map({1: 'male', 2: 'female'})
groups['age_group'] = pd.cut(X_te.AGE, [0, 29, 45, 120], labels=['<30', '30-45', '>45'])
# Train-derived granted-credit strata: access/lender policy, no measured income.
cut = np.unique(X_tr.LIMIT_BAL.quantile([1/3, 2/3]).to_numpy())
groups['credit_limit_group'] = pd.cut(X_te.LIMIT_BAL, [-np.inf, *cut, np.inf], labels=['low', 'mid', 'high'])
p_test = xgb.predict_proba(X_te)[:, 1]
yh = (p_test >= THRESHOLD).astype(int)
all_explanations = []
for ix, row in X_te.iterrows():
    start = perf_counter()
    all_explanations.append(tree_expl(row.to_frame().T))
    timed('SHAP', 'fairness', int(ix), start)
sv_all = np.vstack([e.values for e in all_explanations])
base_all = np.array([np.asarray(e.base_values).ravel()[0] for e in all_explanations])
assert np.max(np.abs(base_all+sv_all.sum(axis=1)-p_test)) < 1e-5
sv_plot = shap.Explanation(values=sv_all[:2000], base_values=base_all[:2000],
    data=X_te.iloc[:2000].to_numpy(), feature_names=FEATS)
for name, fn in (('shap_global_bar.png', shap.plots.bar), ('shap_beeswarm.png', shap.plots.beeswarm)):
    fn(sv_plot, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close('all')
shap.plots.waterfall(sv_plot[0], max_display=12, show=False)
plt.tight_layout()
plt.savefig(FIG / 'shap_local_waterfall.png', dpi=150)
plt.close('all')


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z, p = 1.96, k/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return mid-half, mid+half


fair_rows, by_group, attribution_groups, conditional = [], [], [], []
for attr in groups:
    label = groups[attr]
    metrics = {'accuracy': accuracy_score, 'adverse_selection_rate': selection_rate,
               'TPR_default': true_positive_rate, 'FPR_default': false_positive_rate}
    mf = MetricFrame(metrics=metrics, y_true=y_te, y_pred=yh, sensitive_features=label)
    aligned = pd.DataFrame({'group': label, 'actual': y_te, 'adverse': yh, 'score': p_test})
    stats = aligned.groupby('group', observed=True).agg(n=('actual', 'size'),
        actual_defaults=('actual', 'sum'), actual_default_rate=('actual', 'mean'), adverse_count=('adverse', 'sum'))
    t = mf.by_group.rename_axis('group').join(stats, how='left', validate='one_to_one')
    t['favourable_selection_rate'] = 1-t.adverse_selection_rate
    t['favourable_count'] = t.n-t.adverse_count
    t['actual_nondefaults'] = t.n-t.actual_defaults
    for outcome, col in (('adverse', 'adverse_count'), ('favourable', 'favourable_count'), ('actual_default', 'actual_defaults')):
        ci = [wilson(k, n) for k, n in zip(t[col], t.n)]
        t[f'{outcome}_ci_low'], t[f'{outcome}_ci_high'] = np.asarray(ci).T
    for feature in ('SEX', 'AGE'):
        series = pd.Series(np.abs(sv_all[:, FEATS.index(feature)]), index=X_te.index)
        means = series.groupby(label, observed=True).mean().rename(f'mean_abs_shap_{feature}')
        t = t.join(means, validate='one_to_one')
    assert t.n.sum() == len(X_te)
    for group, g in aligned.groupby('group', observed=True):
        assert np.isclose(t.loc[group, 'actual_default_rate'], g.actual.mean())
    t = t.reset_index()
    t.insert(0, 'attribute', attr)
    by_group.append(t)
    for outcome, yy, pred in (('adverse_default', y_te, yh), ('favourable_nondefault', 1-y_te, 1-yh)):
        fair_rows.append(dict(attribute=attr, outcome=outcome,
            demographic_parity_diff=demographic_parity_difference(yy, pred, sensitive_features=label),
            demographic_parity_ratio=demographic_parity_ratio(yy, pred, sensitive_features=label),
            equalized_odds_diff=equalized_odds_difference(yy, pred, sensitive_features=label)))
    # Descriptive conditioning does not identify causal fairness.
    for condition, values in (('actual_outcome', y_te),
        ('model_score_quintile', pd.qcut(pd.Series(p_test, index=X_te.index), 5, duplicates='drop'))):
        a = aligned.assign(condition=values)
        for (group, value), g in a.groupby(['group', 'condition'], observed=True):
            conditional.append(dict(attribute=attr, group=group, condition=condition, stratum=str(value),
                n=len(g), actual_default_rate=g.actual.mean(), adverse_selection_rate=g.adverse.mean(),
                favourable_selection_rate=1-g.adverse.mean()))
    # Compare attribution distributions on the identical explanation cohort.
    # Full-test SHAP means for SEX/AGE remain in the outcome fairness table.
    for method, values, index in (('SHAP', S, sample.index), ('LIME', L, sample.index)):
        for feature, v in zip(FEATS, values.T):
            a = pd.DataFrame({'group': label.loc[index], 'value': v})
            for group, g in a.groupby('group', observed=True):
                v = g.value.to_numpy()
                boot = np.random.default_rng(SEED).integers(0, len(v), (500, len(v)))
                lo, hi = np.quantile(v[boot].mean(axis=1), [.025, .975])
                abs_lo, abs_hi = np.quantile(np.abs(v[boot]).mean(axis=1), [.025, .975])
                attribution_groups.append(dict(attribute=attr, group=group, method=method, feature=feature,
                    n=len(v), mean_signed=v.mean(), mean_abs=np.abs(v).mean(),
                    signed_q025=np.quantile(v, .025), signed_median=np.median(v), signed_q975=np.quantile(v, .975),
                    mean_signed_ci_low=lo, mean_signed_ci_high=hi,
                    mean_abs_ci_low=abs_lo, mean_abs_ci_high=abs_hi))
by_group = pd.concat(by_group, ignore_index=True)
save(by_group, '05_fairness_by_group.csv')
save(pd.DataFrame(attribution_groups), '05_group_attribution_distributions.csv')
save(pd.DataFrame(conditional), '05_risk_conditional_groups.csv')
blind = [f for f in FEATS if f not in ('SEX', 'AGE')]
xgb_b = XGBClassifier(**xgb.get_params()).fit(X_tr[blind], y_tr)
threshold_b = tune_threshold(xgb_b, X_val[blind], y_val)
yh_b = (xgb_b.predict_proba(X_te[blind])[:, 1] >= threshold_b).astype(int)
fair = pd.DataFrame(fair_rows)
for i, row in fair.iterrows():
    a = groups[row.attribute]
    yy, pred = (1-y_te, 1-yh_b) if row.outcome == 'favourable_nondefault' else (y_te, yh_b)
    fair.loc[i, 'dp_diff_without_SEX_AGE'] = demographic_parity_difference(yy, pred, sensitive_features=a)
    fair.loc[i, 'eo_diff_without_SEX_AGE'] = equalized_odds_difference(yy, pred, sensitive_features=a)
fair['threshold_full'] = THRESHOLD
fair['threshold_without_SEX_AGE'] = threshold_b
fair['auc_full'] = roc_auc_score(y_te, p_test)
fair['auc_without_SEX_AGE'] = roc_auc_score(y_te, xgb_b.predict_proba(X_te[blind])[:, 1])
save(fair, '05_fairness_metrics.csv')
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (attr, t) in zip(axes, by_group.groupby('attribute', sort=False)):
    t.set_index('group')[['favourable_selection_rate', 'adverse_selection_rate']].plot.bar(ax=ax, rot=0, legend=ax is axes[0])
    ax.set_title(attr)
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(FIG / 'fairness_by_group.png', dpi=150)
plt.close('all')

# 6. Source variables are historical: these are hypothetical prospective profile
# edits, not established future recourse. Older history, demographics and lender
# credit limit are immutable. The bill-based cap is assumed, not measured income.
ACTIONABLE = ['BILL_AMT1', 'PAY_AMT1', 'PAY_1']
IMMUTABLE = [f for f in FEATS if f not in ACTIONABLE]
AFFORDABILITY_MARGIN, REQUESTED_CFS = 1000, 3


class DiceScoreModel:
    """Convert categorical strings and map the tuned class boundary to DiCE's .5.

    Monotonic piecewise rescaling preserves classes at the validated threshold.
    Report original model scores, never transformed scores, in output tables.
    """
    def predict_proba(self, data):
        data = pd.DataFrame(data, columns=FEATS).astype(float)
        p = xgb.predict_proba(data)[:, 1]
        mapped = np.where(p < THRESHOLD, .5*p/THRESHOLD,
                          .5+.5*(p-THRESHOLD)/(1-THRESHOLD))
        return np.column_stack([1-mapped, mapped])

    def predict(self, data):
        return (self.predict_proba(data)[:, 1] >= .5).astype(int)


def payment_cap(row):
    """Preserve an observed payment already above the assumed bill-based cap."""
    return max(float(row.PAY_AMT1), max(0., float(row.BILL_AMT1))+AFFORDABILITY_MARGIN)


def permitted_pay_statuses(row):
    """Keep current status or move to -1/0 without worsening status.

    No-consumption (-2) is kept unchanged, not treated as a payment target.
    Paid-in-full (-1) cannot become revolving credit (0).
    """
    current = int(row.PAY_1)
    return sorted({current} | {status for status in (-1, 0) if status <= current})


def ranges_for(row):
    cap = payment_cap(row)
    return {'BILL_AMT1': [float(min(row.BILL_AMT1, 0)), float(row.BILL_AMT1)],
            'PAY_AMT1': [float(row.PAY_AMT1), cap],
            'PAY_1': [str(status) for status in permitted_pay_statuses(row)]}


def validate_cf(row, candidate):
    reasons = []
    if not np.isfinite(candidate.to_numpy(dtype=float)).all():
        return ['nonfinite']
    if not np.allclose(candidate[IMMUTABLE].to_numpy(dtype=float), row[IMMUTABLE].to_numpy(dtype=float)):
        reasons.append('immutable_history_or_demographics')
    for f in CATS:
        if candidate[f] not in set(X_tr[f]):
            reasons.append(f'category_{f}')
    if candidate.PAY_1 not in permitted_pay_statuses(row):
        reasons.append('status_must_improve_or_stay')
    if not min(row.BILL_AMT1, 0) <= candidate.BILL_AMT1 <= row.BILL_AMT1:
        reasons.append('bill_reduction_only')
    if not row.PAY_AMT1 <= candidate.PAY_AMT1 <= payment_cap(row):
        reasons.append('payment_scenario_cap')
    if (candidate[NONNEG] < 0).any():
        reasons.append('negative_nonnegative_feature')
    # Linked transition proxy: incremental next payment covers bill reduction.
    if row.BILL_AMT1-candidate.BILL_AMT1 > candidate.PAY_AMT1-row.PAY_AMT1+1e-6:
        reasons.append('balance_reduction_not_covered_by_incremental_payment')
    return reasons


def self_check_counterfactual_constraints():
    row = X_tr.iloc[0].astype(float).copy()
    row.BILL_AMT1, row.PAY_AMT1 = 100., 5000.
    assert row.PAY_AMT1 > row.BILL_AMT1+AFFORDABILITY_MARGIN
    assert ranges_for(row)['PAY_AMT1'] == [5000., 5000.]
    assert payment_cap(row) == 5000.
    assert validate_cf(row, row.copy()) == []
    above_cap = row.copy()
    above_cap.PAY_AMT1 += 1
    assert 'payment_scenario_cap' in validate_cf(row, above_cap)
    for current, expected in ((-2, {-2}), (-1, {-1}), (0, {-1, 0}), (2, {-1, 0, 2})):
        row.PAY_1 = current
        assert set(permitted_pay_statuses(row)) == expected
        assert str(current) in ranges_for(row)['PAY_1']
        assert validate_cf(row, row.copy()) == []
    row.PAY_1 = -1
    worse = row.copy()
    worse.PAY_1 = 0
    assert 'status_must_improve_or_stay' in validate_cf(row, worse)


self_check_counterfactual_constraints()
print('Counterfactual constraint self-checks passed.', flush=True)
print('Generating and validating hypothetical profile edits...', flush=True)
d = dice_ml.Data(dataframe=X_tr.assign(DEFAULT=y_tr), continuous_features=CONT, outcome_name='DEFAULT')
dm = dice_ml.Model(model=DiceScoreModel(), backend='sklearn')
dice = dice_ml.Dice(d, dm, method='random')
rejected = X_te.loc[yh == 1].sample(n=min(N_CF, int(yh.sum())), random_state=SEED)
cf_rows, audits, searches = [], [], []
recs = ['Hypothetical profile edits; not loan approvals or verified future recourse.',
    'History and granted credit limit are immutable. PAY_1=-1 means paid in full; 0 means revolving credit.',
    'Scenario: bill reduction covered by incremental next payment; payment cap = max(observed payment, max(current bill,0) + 1,000 NT$).',
    'Current repayment status may stay unchanged or improve to -1/0; paid-in-full cannot become revolving credit; no-consumption stays unchanged.',
    'Affordability is an assumed cap; income, expenses and temporal transition data are unavailable.',
    'Cost = continuous change / training SD plus one per categorical change. No minimality guarantee.']
for ix, row in rejected.iterrows():
    q = row.to_frame().T.copy()
    for f in CATS:
        q[f] = str(int(row[f]))
    start = perf_counter()
    search = dict(applicant=int(ix), requested=REQUESTED_CFS, returned_dense=0, returned_sparse=0,
                  unique_dense=0, unique_sparse=0, unique_candidates=0, valid_candidates=0,
                  status='no_cf_found', error='')
    accepted = []
    try:
        result = dice.generate_counterfactuals(q, total_CFs=REQUESTED_CFS, desired_class=0,
            features_to_vary=ACTIONABLE, permitted_range=ranges_for(row), random_seed=SEED,
            sample_size=2000 if FAST else 10000, posthoc_sparsity_param=.1, limit_steps_ls=100)
        example = result.cf_examples_list[0]
        seen = set()
        for source, cfs in (('dense', example.final_cfs_df), ('sparse', example.final_cfs_df_sparse)):
            search[f'returned_{source}'] = 0 if cfs is None else len(cfs)
            if cfs is None:
                continue
            for _, cf in cfs.iterrows():
                candidate = pd.to_numeric(cf[FEATS]).astype(float)
                key = tuple(candidate)
                if key in seen:
                    continue
                seen.add(key)
                search[f'unique_{source}'] += 1
                reasons = validate_cf(row, candidate)
                p1 = float(xgb.predict_proba(candidate.to_frame().T)[0, 1])
                if p1 >= THRESHOLD:
                    reasons.append('prediction_not_flipped')
                audits.append(dict(applicant=int(ix), source=source, valid=int(not reasons),
                    reasons=';'.join(reasons), model_default_score=p1, profile_json=json.dumps(candidate.to_dict())))
                if reasons:
                    continue
                changes = {f: (float(row[f]), float(candidate[f])) for f in ACTIONABLE if not np.isclose(row[f], candidate[f])}
                cost = sum(1. if f in CATS else abs(b-a)/sd[FEATS.index(f)] for f, (a, b) in changes.items())
                accepted.append(dict(applicant=int(ix), source=source, valid=1,
                    p_default_before=float(xgb.predict_proba(row.to_frame().T)[0, 1]), p_default_after=p1,
                    n_features_changed=len(changes), L1_dist_scaled=cost,
                    affordability_cap=payment_cap(row),
                    profile_json=json.dumps(candidate.to_dict()),
                    changes='; '.join(f'{f}: {a:,.0f} -> {b:,.0f}' for f, (a, b) in changes.items())))
        search['unique_candidates'] = len(seen)
        search['valid_candidates'] = len(accepted)
        if accepted:
            search['status'] = 'success'
    except Exception as error:
        # Only DiCE's explicit finite-search exhaustion is a no-result status.
        # Preserve other configuration/runtime exceptions as errors; fail at end.
        if 'No counterfactuals found for any of the query points' in str(error):
            search['status'] = 'no_cf_found'
        else:
            search['status'] = 'error'
        search['error'] = f'{type(error).__name__}: {error}'
    finally:
        search['unique_candidates'] = search['unique_dense']+search['unique_sparse']
        search['valid_candidates'] = len(accepted)
        search['returned_total'] = search['returned_dense']+search['returned_sparse']
        search['duplicate_candidates'] = search['returned_total']-search['unique_candidates']
        search['candidate_validity_numerator'] = search['valid_candidates']
        search['candidate_validity_denominator'] = search['unique_candidates']
        search['candidate_validity'] = (search['valid_candidates']/search['unique_candidates']
                                        if search['unique_candidates'] else None)
        assert search['duplicate_candidates'] >= 0
        search['runtime_seconds'] = perf_counter()-start
        timed('DiCE', 'hypothetical_profile_edits', int(ix), start)
    accepted.sort(key=lambda a: (a['L1_dist_scaled'], a['n_features_changed'], a['p_default_after']))
    for rank, candidate in enumerate(accepted, 1):
        candidate['rank'], candidate['cf'] = rank, rank-1
        cf_rows.append(candidate)
    if accepted:
        best = accepted[0]
        recs.append(f"Applicant {ix}: hypothetical profile edits (rank 1, scaled cost={best['L1_dist_scaled']:.3f}, "
                    f"model default score {best['p_default_before']:.3f} -> {best['p_default_after']:.3f}): {best['changes']}")
    else:
        recs.append(f"Applicant {ix}: {search['status']} in finite search; this does not establish infeasibility. {search['error']}")
    searches.append(search)
cf_columns = ['applicant', 'cf', 'rank', 'source', 'valid', 'p_default_before', 'p_default_after',
              'n_features_changed', 'L1_dist_scaled', 'affordability_cap', 'profile_json', 'changes']
cf_tab = pd.DataFrame(cf_rows, columns=cf_columns)
save(cf_tab, '06_counterfactuals.csv')
save(pd.DataFrame(audits, columns=['applicant', 'source', 'valid', 'reasons', 'model_default_score', 'profile_json']), '06_candidate_audit.csv')
save(pd.DataFrame(searches), '06_search_status.csv')
(RES / '06_recommendations.txt').write_text('\n'.join(recs), encoding='utf8')
unique_candidates = sum(s['unique_candidates'] for s in searches)
if not any(s['status'] == 'error' for s in searches):
    assert unique_candidates == len(audits)
    assert len(cf_tab) == sum(a['valid'] for a in audits)
cf_summary = dict(applicants=len(rejected), requested=len(rejected)*REQUESTED_CFS,
    with_valid_cf=sum(s['status'] == 'success' for s in searches),
    no_cf_found=sum(s['status'] == 'no_cf_found' for s in searches),
    errors=sum(s['status'] == 'error' for s in searches), returned_valid=len(cf_tab),
    returned_dense=sum(s['returned_dense'] for s in searches), returned_sparse=sum(s['returned_sparse'] for s in searches),
    returned_total=sum(s['returned_total'] for s in searches),
    unique_dense=sum(s['unique_dense'] for s in searches), unique_sparse=sum(s['unique_sparse'] for s in searches),
    unique_candidates=unique_candidates, duplicate_candidates=sum(s['duplicate_candidates'] for s in searches),
    candidate_validity_numerator=len(cf_tab), candidate_validity_denominator=unique_candidates,
    candidate_validity_definition='Valid deduplicated unique candidates / all deduplicated unique candidates; union of dense and sparse profiles, deduplicated within each applicant. Unique source is first occurrence (dense before sparse).',
    applicant_success_rate=sum(s['status'] == 'success' for s in searches)/max(1, len(rejected)),
    candidate_validity=len(cf_tab)/unique_candidates if unique_candidates else None,
    mean_sparsity=float(cf_tab.n_features_changed.mean()) if len(cf_tab) else None,
    mean_scaled_L1_proximity=float(cf_tab.L1_dist_scaled.mean()) if len(cf_tab) else None)

save(pd.DataFrame(quality), '03_explanation_quality.csv')
save(pd.DataFrame(runtimes), '07_explanation_runtimes.csv')
time_summary = pd.DataFrame(runtimes).groupby(['method', 'experiment']).seconds.agg(['count', 'mean', 'std', 'median', 'min', 'max']).reset_index()
save(time_summary, '07_runtime_summary.csv')
protocol = dict(fast=FAST, seeds=SEEDS, split='60% train / 15% validation / 25% test, stratified',
    threshold='Validation binary-default F1 maximisation over 0.05..0.95, step 0.005; test untouched',
    xgboost_threshold=THRESHOLD,
    average_precision='sklearn average_precision_score; non-interpolated step-weighted PR area, positive class default',
    uncertainty='Repeated split mean +/- sample SD is descriptive; splits overlap. Stability CIs resample applicants after averaging repetitions.',
    probability='Explained quantity: weighted-model predict_proba[:,1], a model default score; no calibrated-risk claim. Validation/test Brier and reliability bins supplied.',
    shap='Interventional TreeSHAP model_output=probability; fixed training background shared by retrainings',
    shap_background_indices=[int(i) for i in background.index],
    lime='Weighted ridge probability surrogate on nearest 1500 observed training profiles sampled jointly; categorical equality encoding; contribution = slope*(observed_scaled_value-weighted_local_mean)',
    references='SHAP uses global training background; LIME uses weighted local mean. Same output space, different references: agreement is descriptive, not equivalence or quality.',
    neighbourhood='Observed joint profiles preserve histories/domains. Locality, effective neighbours and continuous correlation drift reported; sparse neighbourhoods can yield poor surrogate fits.',
    faithfulness='Top5 vs random5 background replacement sensitivity, not causal validation; hybrid profiles can be off-distribution.',
    stability='Fixed-seed input noise; five fixed-input explainer seeds; bootstrap training with fixed model seed and class weight recomputed per resample; five model seeds on fixed training data. Both methods use identical applicants and fixed reference data.',
    fairness='Predicted non-default is favourable, default adverse; neither is observed approval. Credit-limit strata reflect granted credit access/policy, not measured income.',
    ablation='Removing SEX/AGE is descriptive; each model has a validation-tuned threshold and proxy bias can remain.',
    counterfactual='Hypothetical profile edits with immutable older histories and credit limit. Current bill, next-payment and current-status proxies only; no causal recourse or minimality guarantee.',
    affordability=f'Assumed cap max(observed PAY_AMT1, max(BILL_AMT1,0)+{AFFORDABILITY_MARGIN}) NT$, not measured personal affordability; bill reduction <= incremental payment.',
    status_domain='Keep current PAY_1 or improve to -1/0; never -1 to 0. No-consumption -2 stays unchanged.',
    candidate_accounting='returned_dense and returned_sparse count raw rows; returned_total is their sum. unique_dense/unique_sparse attribute each unique profile to its first source (dense first); unique_candidates is their sum and the validity denominator. duplicate_candidates = returned_total - unique_candidates.',
    comparison='Protocol differs from base paper; no predictive improvement claim without aligned experiments.',
    runtime='Per explanation wall time excludes explainer/model construction; DiCE per-applicant search includes candidate validation.')
(RES / '00_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
summary = dict(performance=perf.to_dict('records'), repeated_performance=perf_uncertainty.reset_index().to_dict('records'),
    shap_vs_lime=agree.drop(columns='applicant').mean().to_dict(), stability=stab_tab.to_dict('records'),
    fairness=fair.to_dict('records'), counterfactuals=cf_summary, protocol=protocol)
(RES / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf8')
print('Completed. Counterfactual search summary:', json.dumps(cf_summary), flush=True)
(RES / 'run_log.txt').write_text('Completed run; see 00_protocol.json for definitions.\n'
    + json.dumps(cf_summary, indent=2), encoding='utf8')
if cf_summary['errors']:
    raise RuntimeError('DiCE search errors occurred; inspect results/06_search_status.csv')
