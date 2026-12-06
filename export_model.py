"""Export only the full-run seed-42 XGBoost model and its training references.

Run with .venv/Scripts/python export_model.py. No report/results files are changed.
The preprocessing, split, model parameters and threshold rule copy run_all.py.
"""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
CATEGORICAL = ['SEX', 'EDUCATION', 'MARRIAGE'] + [f'PAY_{i}' for i in range(1, 7)]


def prepare_data():
    df = pd.read_csv(ROOT / 'data' / 'credit_default.csv').drop(columns='ID')
    df = df.rename(columns={'default payment next month': 'DEFAULT', 'PAY_0': 'PAY_1'})
    df['EDUCATION'] = df.EDUCATION.where(df.EDUCATION.between(1, 4), 4)
    df['MARRIAGE'] = df.MARRIAGE.where(df.MARRIAGE.between(1, 3), 3)
    assert not df.isna().any().any()
    return df.drop(columns='DEFAULT'), df.DEFAULT


def split_data(X, y):
    train, test = train_test_split(X.index, test_size=.25, stratify=y, random_state=SEED)
    train, val = train_test_split(train, test_size=.2, stratify=y.loc[train], random_state=SEED)
    return X.loc[train], X.loc[val], X.loc[test], y.loc[train], y.loc[val], y.loc[test]


def tune_threshold(model, val, target):
    p = model.predict_proba(val)[:, 1]
    grid = np.linspace(.05, .95, 181)
    scores = np.array([f1_score(target, p >= t, zero_division=0) for t in grid])
    return float(grid[np.flatnonzero(scores == scores.max())[-1]])


def export():
    X, y = prepare_data()
    xt, xv, xe, yt, _, ye = split_data(X, y)
    # Exactly the full-run XGBoost configuration; no other model is trained.
    params = dict(n_estimators=400, max_depth=4, learning_rate=.05,
        subsample=.8, colsample_bytree=.8, scale_pos_weight=float((yt == 0).sum()/(yt == 1).sum()),
        eval_metric='logloss', n_jobs=4, random_state=SEED)
    model = XGBClassifier(**params).fit(xt, yt)
    threshold = tune_threshold(model, xv, y.loc[xv.index])
    expected = json.loads((ROOT / 'results' / '00_protocol.json').read_text())['xgboost_threshold']
    assert np.isclose(threshold, .655, rtol=0, atol=1e-12), threshold
    assert threshold == expected, (threshold, expected)
    background = xt.sample(64, random_state=SEED)
    ranges = {f: [float(xt[f].min()), float(xt[f].max())] for f in X}
    domains = {f: [float(X[f].min()), float(X[f].max())] for f in X}
    # Include next-payment edits permitted by the same bill-plus-margin scenario.
    domains['PAY_AMT1'][1] = max(domains['PAY_AMT1'][1], max(0., domains['BILL_AMT1'][1])+1000)
    defaults = {f: int(xt[f].mode().iloc[0]) if f in CATEGORICAL else float(xt[f].median()) for f in X}
    defaults['AGE'] = int(defaults['AGE'])
    meta = dict(schema_version=1, seed=SEED, threshold=threshold,
        features=list(X), feature_dtypes={f: str(X[f].dtype) for f in X},
        categorical_features=CATEGORICAL,
        categorical_values={f: [int(v) for v in sorted(xt[f].unique())] for f in CATEGORICAL},
        training_ranges=ranges,
        training_quantiles={f: {str(q): float(xt[f].quantile(q)) for q in (.01, .25, .5, .75, .99)} for f in X},
        training_std={f: float(v) for f, v in xt.std(ddof=0).replace(0, 1).items()},
        input_ranges=domains, default_applicant=defaults, model_params=params,
        background_indices=[int(i) for i in background.index],
        train_indices=[int(i) for i in xt.index], validation_indices=[int(i) for i in xv.index],
        test_indices=[int(i) for i in xe.index], train_sample_is_complete_training=True,
        train_rows=len(xt), validation_rows=len(xv), test_rows=len(xe),
        packages={p: version(p) for p in ('xgboost', 'scikit-learn', 'shap', 'lime', 'dice-ml')},
        source_sha256=hashlib.sha256((ROOT/'data/credit_default.csv').read_bytes()).hexdigest(),
        score_note='Uncalibrated weighted-model score; research prototype, not a lending decision.',
        input_range_note='Observed dataset envelope; PAY_AMT1 upper bound also covers the current-bill-plus-1000 scenario.')
    output = ROOT / 'models'
    output.mkdir(exist_ok=True)
    joblib.dump(model, output / 'xgb.joblib')
    background.to_csv(output / 'background.csv', index=False)
    # All training rows are retained so nearest-neighbour LIME matches run_all.py.
    xt.assign(DEFAULT=yt).to_csv(output / 'train_sample.csv', index=False)
    # Keep original applicant indices and a complete test cohort for presets/tests.
    xe.assign(DEFAULT=ye).to_csv(output / 'test_sample.csv', index_label='applicant_id')
    (output / 'meta.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')
    loaded = joblib.load(output / 'xgb.joblib')
    assert np.array_equal(model.predict_proba(xe), loaded.predict_proba(xe))
    print(f'Exported seed {SEED}, threshold {threshold!r}, {len(xt)} training rows and {len(background)} background rows.', flush=True)
    return meta


if __name__ == '__main__':
    export()
