"""Shared Streamlit-independent API implementing app/SPEC.md.

Logic is copied from run_all.py; importing this module never fits a model or
imports the analysis script. Run export_model.py to build the local artifacts.
"""
from collections.abc import Mapping
from functools import lru_cache
import json
from numbers import Integral
from pathlib import Path
import random
import threading
from time import perf_counter

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'models'
FEATURES: list[str] = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE'] + [
    f'PAY_{i}' for i in range(1, 7)] + [f'BILL_AMT{i}' for i in range(1, 7)] + [
    f'PAY_AMT{i}' for i in range(1, 7)]
CATEGORICAL = ['SEX', 'EDUCATION', 'MARRIAGE'] + [f'PAY_{i}' for i in range(1, 7)]
CAT_IDX = [FEATURES.index(f) for f in CATEGORICAL]
CONTINUOUS = [f for f in FEATURES if f not in CATEGORICAL]
IMMUTABLE = [f for f in FEATURES if f not in ('BILL_AMT1', 'PAY_AMT1', 'PAY_1')]
MUTABLE = ['BILL_AMT1', 'PAY_AMT1', 'PAY_1']
NONNEG = ['LIMIT_BAL', 'AGE'] + [f'PAY_AMT{i}' for i in range(1, 7)]
SEED, AFFORDABILITY_MARGIN = 42, 1000
_DICE_LOCK = threading.RLock()
_SHAP_LOCK = threading.RLock()


def _feature_info():
    path = MODEL_DIR / 'meta.json'
    if path.exists():
        meta = json.loads(path.read_text(encoding='utf-8'))
        ranges, categories = meta['input_ranges'], meta['categorical_values']
    else:
        # Permit page imports while export_model.py is still fitting the model.
        frame = pd.read_csv(ROOT/'data/credit_default.csv').rename(columns={'PAY_0': 'PAY_1'})
        frame['EDUCATION'] = frame.EDUCATION.where(frame.EDUCATION.between(1, 4), 4)
        frame['MARRIAGE'] = frame.MARRIAGE.where(frame.MARRIAGE.between(1, 3), 3)
        ranges = {f: [float(frame[f].min()), float(frame[f].max())] for f in FEATURES}
        ranges['PAY_AMT1'][1] = max(ranges['PAY_AMT1'][1], max(0., ranges['BILL_AMT1'][1])+1000)
        categories = {f: sorted(int(v) for v in frame[f].unique()) for f in CATEGORICAL}
    labels = {'LIMIT_BAL': 'Granted credit limit (NT$)', 'SEX': 'Recorded sex',
              'EDUCATION': 'Education', 'MARRIAGE': 'Marital status', 'AGE': 'Age (years)'}
    descriptions = {
        'LIMIT_BAL': 'Lender-granted credit access; not observed income. Immutable in hypothetical edits.',
        'SEX': 'Recorded dataset category; not a permissible profile edit.',
        'EDUCATION': 'Cleaned education category; undocumented codes folded into other.',
        'MARRIAGE': 'Cleaned marital-status category; undocumented codes folded into other.',
        'AGE': 'Recorded age in whole years; immutable in hypothetical edits.'}
    status_labels = {-2: 'No consumption', -1: 'Paid in full', 0: 'Revolving credit'}
    info = {}
    for f in FEATURES:
        if f in CATEGORICAL and f.startswith('PAY_'):
            labels[f] = f'Repayment status {f.split("_")[-1]}'
            descriptions[f] = ('Current recorded status, used as a hypothetical future-status proxy.' if f == 'PAY_1'
                               else 'Older recorded repayment status; immutable history.')
        elif f.startswith('BILL_AMT'):
            labels[f] = f'Bill statement {f.removeprefix("BILL_AMT")} (NT$)'
            descriptions[f] = ('Current recorded bill; hypothetical reductions only.' if f == 'BILL_AMT1'
                               else 'Older recorded bill; immutable history. Negative credit balances are valid.')
        elif f.startswith('PAY_AMT'):
            labels[f] = f'Recorded payment {f.removeprefix("PAY_AMT")} (NT$)'
            descriptions[f] = ('Recent recorded payment, used as a hypothetical next-payment proxy.' if f == 'PAY_AMT1'
                               else 'Older recorded payment; immutable history.')
        entry = dict(label=labels[f], description=descriptions[f],
            kind='categorical' if f in CATEGORICAL else 'continuous', mutable=f in MUTABLE)
        if f in CATEGORICAL:
            entry['values'] = [int(v) for v in categories[f]]
            entry['allowed_values'] = entry['values'].copy()
            entry['value_labels'] = ({1: 'Male', 2: 'Female'} if f == 'SEX' else
                {1: 'Graduate school', 2: 'University', 3: 'High school', 4: 'Other'} if f == 'EDUCATION' else
                {1: 'Married', 2: 'Single', 3: 'Other'} if f == 'MARRIAGE' else
                {v: status_labels.get(v, f'{v}-month payment delay') for v in entry['values']})
        else:
            entry.update(min=float(ranges[f][0]), max=float(ranges[f][1]))
        info[f] = entry
    return info


FEATURE_INFO: dict[str, dict] = _feature_info()


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    """Cache trusted local artifacts. Never train or import Streamlit here."""
    import joblib
    paths = ['xgb.joblib', 'meta.json', 'background.csv', 'train_sample.csv', 'test_sample.csv']
    missing = [f for f in paths if not (MODEL_DIR/f).is_file()]
    if missing:
        raise FileNotFoundError('Missing model artifacts: '+', '.join(missing)+
                               '. Run .venv/Scripts/python export_model.py first.')
    meta = json.loads((MODEL_DIR/'meta.json').read_text(encoding='utf-8'))
    if meta['features'] != FEATURES:
        raise ValueError('Artifact feature order does not match the core API; re-export the model.')
    background = pd.read_csv(MODEL_DIR/'background.csv')[FEATURES]
    train_sample = pd.read_csv(MODEL_DIR/'train_sample.csv')
    test_sample = pd.read_csv(MODEL_DIR/'test_sample.csv', index_col='applicant_id')
    if len(background) != 64 or len(train_sample) != meta['train_rows']:
        raise ValueError('Incomplete background/training artifacts; re-export the model.')
    return dict(model=joblib.load(MODEL_DIR/'xgb.joblib'), meta=meta,
        threshold=float(meta['threshold']), background=background,
        train_sample=train_sample, train=train_sample[FEATURES], train_target=train_sample.DEFAULT,
        test=test_sample[FEATURES], test_target=test_sample.DEFAULT)


def _applicant_frame(applicant):
    if not isinstance(applicant, Mapping):
        raise ValueError('Applicant must be a mapping containing all model features.')
    unknown = [str(f) for f in applicant if f not in FEATURES]
    if unknown:
        raise ValueError('Unknown feature(s): '+', '.join(unknown))
    missing = [f for f in FEATURES if f not in applicant]
    if missing:
        raise ValueError('Missing feature(s): '+', '.join(missing))
    values = {}
    for f in FEATURES:
        if isinstance(applicant[f], (bool, np.bool_)):
            raise ValueError(f'{f} must be a numeric value, not a boolean.')
        try:
            value = float(applicant[f])
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f'{f} must be numeric.') from exc
        if not np.isfinite(value):
            raise ValueError(f'{f} must be finite.')
        info = FEATURE_INFO[f]
        if info['kind'] == 'categorical':
            if value not in info['values']:
                raise ValueError(f'{f} must be one of {info["values"]}; received {value}.')
            values[f] = int(value)
        else:
            if not info['min'] <= value <= info['max']:
                raise ValueError(f'{f} must be within [{info["min"]}, {info["max"]}]; received {value}.')
            if f == 'AGE' and value != int(value):
                raise ValueError('AGE must be a whole number of years.')
            values[f] = value
    # Float model inputs preserve manual monetary decimals; never silently truncate.
    return pd.DataFrame([values], columns=FEATURES).astype(float)


def _positive_int(value, name, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < (0 if allow_zero else 1):
        raise ValueError(f'{name} must be a {"non-negative" if allow_zero else "positive"} integer.')
    return int(value)


def default_applicant() -> dict:
    """Training medians for continuous features, modes for categories."""
    return dict(load_artifacts()['meta']['default_applicant'])


def sample_applicants(n=10, flagged_only=False, seed=42) -> pd.DataFrame:
    """Sample test profiles without labels; preserve their original row indices.

    If fewer than n profiles are available, return every available profile once.
    """
    n = _positive_int(n, 'n', allow_zero=True)
    if not isinstance(flagged_only, (bool, np.bool_)):
        raise ValueError('flagged_only must be a boolean.')
    seed = _positive_int(seed, 'seed', allow_zero=True)
    artifacts = load_artifacts()
    test = artifacts['test']
    if flagged_only:
        score = artifacts['model'].predict_proba(test)[:, 1]
        test = test.loc[score >= artifacts['threshold']]
    return test.sample(n=min(n, len(test)), random_state=seed).copy()


def predict(applicant: dict) -> dict:
    frame = _applicant_frame(applicant)
    artifacts = load_artifacts()
    score = float(artifacts['model'].predict_proba(frame)[0, 1])
    threshold = artifacts['threshold']
    return dict(score=score, threshold=threshold, margin=score-threshold,
                decision='predicted default' if score >= threshold else 'predicted non-default')


@lru_cache(maxsize=1)
def _tree_explainer():
    import shap
    a = load_artifacts()
    return shap.TreeExplainer(a['model'], data=a['background'], model_output='probability',
                              feature_perturbation='interventional')


def _explanation_frame(row, contributions):
    frame = pd.DataFrame(dict(feature=FEATURES, value=row.to_numpy(dtype=float), contribution=contributions))
    return frame.sort_values('contribution', key=abs, ascending=False, kind='stable').reset_index(drop=True)


def explain_shap(applicant) -> pd.DataFrame:
    row = _applicant_frame(applicant)
    start = perf_counter()
    with _SHAP_LOCK:
        e = _tree_explainer()(row)
    frame = _explanation_frame(row.iloc[0], e.values[0])
    base = float(np.asarray(e.base_values).ravel()[0])
    score = float(load_artifacts()['model'].predict_proba(row)[0, 1])
    error = abs(base+frame.contribution.sum()-score)
    assert error < 1e-5, f'SHAP probability-output reconstruction failed: {error}'
    frame.attrs.update(base_value=base, model_score=score, reconstruction_error=error,
                       reference='Fixed training background', runtime_seconds=perf_counter()-start)
    return frame


class ObservedNeighbourLime(LimeTabularExplainer):
    """Copied joint empirical neighbourhood from run_all.py (full training set)."""
    def __init__(self, training):
        self.observed = training.to_numpy(dtype=float)
        self.joint_scale = training.std(ddof=0).replace(0, 1).to_numpy()
        super().__init__(self.observed, feature_names=FEATURES, categorical_features=CAT_IDX,
            class_names=['non-default', 'default'], discretize_continuous=False,
            feature_selection='none', mode='classification', random_state=SEED)

    def _LimeTabularExplainer__data_inverse(self, data_row, num_samples):
        distance = ((self.observed-data_row)/self.joint_scale)**2
        distance[:, CAT_IDX] = (self.observed[:, CAT_IDX] != data_row[CAT_IDX]).astype(float)
        distance = distance.sum(axis=1)
        count = min(1500, len(distance))
        nearest = np.argpartition(distance, count-1)[:count]
        donor = self.random_state.choice(nearest, num_samples, replace=True)
        inverse = self.observed[donor].copy()
        inverse[0] = data_row
        for f in NONNEG:
            assert (inverse[:, FEATURES.index(f)] >= 0).all()
        for j in CAT_IDX:
            assert np.isin(inverse[:, j], self.observed[:, j]).all()
        data = inverse.copy()
        data[:, CAT_IDX] = (inverse[:, CAT_IDX] == data_row[CAT_IDX]).astype(float)
        self.last_scaled = (data-self.scaler.mean_)/self.scaler.scale_
        self.last_distances = np.linalg.norm(self.last_scaled-self.last_scaled[0], axis=1)
        self.last_inverse = inverse
        return data, inverse


def _lime_reliability(donor_weights, donor_target, reconstruction_error):
    """Diagnose donor support without allowing the query's unit weight to count.

    Scale by the largest positive donor weight before computing Kish n_eff;
    this preserves relative weights while avoiding squared-weight underflow.
    An all-zero donor kernel has zero support and a zero-variance sentinel,
    explicitly described in the note. No surrogate values are changed.
    """
    donor_weights = np.asarray(donor_weights, dtype=float)
    donor_target = np.asarray(donor_target, dtype=float)
    positive = np.isfinite(donor_weights) & (donor_weights > 0)
    notes = []
    if positive.any():
        scaled = donor_weights[positive]/donor_weights[positive].max()
        normalised = scaled/scaled.sum()
        effective_neighbours = float(1./(normalised @ normalised))
        target = donor_target[positive]
        target_mean = float(normalised @ target)
        weighted_target_var = float(normalised @ ((target-target_mean)**2))
    else:
        effective_neighbours, weighted_target_var = 0., 0.
        notes.append('No training donors have non-zero kernel weight: the neighbourhood has collapsed, '
                     'possibly through kernel underflow. Target variance is recorded as zero because donor support is absent.')
    if effective_neighbours < 30:
        notes.append(f'Donor-only effective neighbours ({effective_neighbours:.6g}) are below 30.')
    if weighted_target_var < 1e-8:
        notes.append(f'Weighted donor target variance ({weighted_target_var:.6g}) is below 1e-8.')
    if reconstruction_error > .1:
        notes.append(f'Applicant reconstruction error ({reconstruction_error:.6g}) exceeds 0.1.')
    if not np.isfinite([effective_neighbours, weighted_target_var, reconstruction_error]).all():
        notes.append('A reliability diagnostic is non-finite.')
    reliable = not notes
    return dict(effective_neighbours=effective_neighbours, weighted_target_var=weighted_target_var,
        reliable=bool(reliable), reliability_note=' '.join(notes) if notes else
        'The donor-support, target-variance and reconstruction checks passed. Fidelity remains local and descriptive.')


def explain_lime(applicant, seed=42) -> pd.DataFrame:
    row = _applicant_frame(applicant)
    seed = _positive_int(seed, 'seed', allow_zero=True)
    start = perf_counter()
    a = load_artifacts()
    # A separate explainer per request prevents shared RandomState races.
    explainer = ObservedNeighbourLime(a['train'])
    explainer.random_state = np.random.RandomState(seed)
    e = explainer.explain_instance(row.iloc[0].to_numpy(dtype=float),
        lambda data: a['model'].predict_proba(pd.DataFrame(data, columns=FEATURES)),
        labels=(1,), num_features=len(FEATURES), num_samples=2000)
    slopes = np.zeros(len(FEATURES))
    for i, weight in e.as_map()[1]:
        slopes[i] = weight
    z = explainer.last_scaled
    weights = explainer.base.kernel_fn(explainer.last_distances)
    reference = np.average(z, axis=0, weights=weights)
    contributions = slopes*(z[0]-reference)
    baseline = float(e.intercept[1]+slopes @ reference)
    local_prediction = float(np.asarray(e.local_pred).ravel()[0])
    assert np.isclose(baseline+contributions.sum(), local_prediction)
    target = a['model'].predict_proba(pd.DataFrame(explainer.last_inverse, columns=FEATURES))[:, 1]
    surrogate = e.intercept[1]+z @ slopes
    frame = _explanation_frame(row.iloc[0], contributions)
    frame.attrs.update(r2=float(e.score),
        rmse=float(np.sqrt(np.average((target-surrogate)**2, weights=weights))),
        base_value=baseline, local_prediction=local_prediction, model_score=float(e.predict_proba[1]),
        reconstruction_error=abs(local_prediction-float(e.predict_proba[1])), seed=seed,
        reference='Weighted local mean; differs from the SHAP background', runtime_seconds=perf_counter()-start)
    # The query is neighbourhood row zero. It must not supply its own evidence
    # of local support or target variation when every donor weight underflows.
    frame.attrs.update(_lime_reliability(weights[1:], target[1:], frame.attrs['reconstruction_error']))
    return frame


def _contribution_vector(frame):
    if not isinstance(frame, pd.DataFrame) or not {'feature', 'contribution'}.issubset(frame):
        raise ValueError('Explanation must be a DataFrame with feature and contribution columns.')
    if len(frame) != len(FEATURES) or set(frame.feature) != set(FEATURES) or frame.feature.duplicated().any():
        raise ValueError('Explanation must contain each model feature exactly once.')
    try:
        values = frame.set_index('feature').loc[FEATURES, 'contribution'].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('Explanation contributions must be numeric.') from exc
    if not np.isfinite(values).all():
        raise ValueError('Explanation contributions must be finite.')
    return values


def compare_explanations(shap_df, lime_df) -> dict:
    s, l = _contribution_vector(shap_df), _contribution_vector(lime_df)
    rank = (float(np.array_equal(s, l)) if np.ptp(np.abs(s)) == 0 or np.ptp(np.abs(l)) == 0
            else float(spearmanr(np.abs(s), np.abs(l)).statistic))
    ts, tl = set(np.argsort(-np.abs(s))[:5]), set(np.argsort(-np.abs(l))[:5])
    return dict(spearman=rank, top5_jaccard=len(ts & tl)/len(ts | tl),
        sign_agreement_top5=float(np.mean(np.sign(s[list(ts)]) == np.sign(l[list(ts)]))))


def _payment_cap(row):
    return max(float(row.PAY_AMT1), max(0., float(row.BILL_AMT1))+AFFORDABILITY_MARGIN)


def _permitted_pay_statuses(row):
    current = int(row.PAY_1)
    return sorted({current} | {status for status in (-1, 0) if status <= current})


def _ranges_for(row):
    return {'BILL_AMT1': [float(min(row.BILL_AMT1, 0)), float(row.BILL_AMT1)],
            'PAY_AMT1': [float(row.PAY_AMT1), _payment_cap(row)],
            'PAY_1': [str(status) for status in _permitted_pay_statuses(row)]}


def _candidate_reasons(row, candidate):
    """Same scenario constraints as validate_cf in run_all.py."""
    reasons = []
    if not np.isfinite(candidate.to_numpy(dtype=float)).all():
        return ['nonfinite']
    if not np.array_equal(candidate[IMMUTABLE].to_numpy(dtype=float), row[IMMUTABLE].to_numpy(dtype=float)):
        reasons.append('immutable_history_or_demographics')
    categories = load_artifacts()['meta']['categorical_values']
    for f in CATEGORICAL:
        if candidate[f] not in categories[f]:
            reasons.append(f'category_{f}')
    if candidate.PAY_1 not in _permitted_pay_statuses(row):
        reasons.append('status_must_improve_or_stay')
    if not min(row.BILL_AMT1, 0) <= candidate.BILL_AMT1 <= row.BILL_AMT1:
        reasons.append('bill_reduction_only')
    if not row.PAY_AMT1 <= candidate.PAY_AMT1 <= _payment_cap(row):
        reasons.append('payment_scenario_cap')
    if (candidate[NONNEG] < 0).any():
        reasons.append('negative_nonnegative_feature')
    if row.BILL_AMT1-candidate.BILL_AMT1 > candidate.PAY_AMT1-row.PAY_AMT1+1e-6:
        reasons.append('balance_reduction_not_covered_by_incremental_payment')
    return reasons


class _DiceScoreModel:
    """Match DiCE's internal .5 boundary to the validation-tuned threshold."""
    def predict_proba(self, data):
        a = load_artifacts()
        frame = pd.DataFrame(data, columns=FEATURES).astype(float)
        p = a['model'].predict_proba(frame)[:, 1]
        threshold = a['threshold']
        mapped = np.where(p < threshold, .5*p/threshold,
                          .5+.5*(p-threshold)/(1-threshold))
        return np.column_stack([1-mapped, mapped])

    def predict(self, data):
        return (self.predict_proba(data)[:, 1] >= .5).astype(int)


def _generate_candidates(query, n, ranges):
    import dice_ml
    a = load_artifacts()
    data = dice_ml.Data(dataframe=a['train_sample'].copy(),
                        continuous_features=CONTINUOUS, outcome_name='DEFAULT')
    model = dice_ml.Model(model=_DiceScoreModel(), backend='sklearn')
    generator = dice_ml.Dice(data, model, method='random')
    # DiCE uses global numpy/Python RNGs; isolate requests and restore their state.
    with _DICE_LOCK:
        np_state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(SEED)
            random.seed(SEED)
            return generator.generate_counterfactuals(query, total_CFs=n, desired_class=0,
                features_to_vary=MUTABLE, permitted_range=ranges, random_seed=SEED,
                sample_size=10000, posthoc_sparsity_param=.1, limit_steps_ls=100)
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)


_CF_COLUMNS = ['changes', 'new_score', 'cost', 'valid', 'rank', 'n_features_changed',
               'source', 'profile', 'change_details']+FEATURES
_CF_NOTES = [
    'Hypothetical profile edits; not observed approvals or verified future recourse.',
    'Older histories, demographics and lender-granted credit limit are immutable.',
    'Payment cap = max(observed payment, max(current bill, 0) + 1000 NT$); the cap is assumed, not measured affordability.',
    'Bill reductions must be covered by incremental payment; status may only improve or stay. Paid-in-full cannot become revolving credit.',
    'Cost is continuous change / training SD plus one per categorical change. Finite-search failure does not prove infeasibility; returned profile edits do not establish real-world affordability, causal recourse, or global minimum cost.',
    'Candidate validity uses deduplicated unique profiles from the dense/sparse union as its denominator.'
]


def counterfactuals(applicant, n=3) -> dict:
    """Generate and audit hypothetical profile edits under the analysis constraints.

    n is the raw DiCE request; the deduplicated dense/sparse union may contain
    more than n profiles. Candidates include feature columns and a profile dict
    for before/after views. Invalid candidates are retained only in audit.
    """
    query = _applicant_frame(applicant)
    n = _positive_int(n, 'n')
    a = load_artifacts()
    row = query.iloc[0]
    before = float(a['model'].predict_proba(query)[0, 1])
    output = dict(status='not_needed', candidates=pd.DataFrame(columns=_CF_COLUMNS),
                  notes=list(_CF_NOTES), audit=pd.DataFrame(), counts={})
    if before < a['threshold']:
        output['notes'].append('This applicant is already predicted non-default at the validated threshold.')
        return output
    q = query.copy()
    for f in CATEGORICAL:
        q[f] = str(int(row[f]))
    counts = dict(requested=n, returned_dense=0, returned_sparse=0,
                  unique_dense=0, unique_sparse=0, unique_candidates=0, valid_candidates=0)
    accepted, audit = [], []
    seen = set()
    start = perf_counter()
    try:
        result = _generate_candidates(q, n, _ranges_for(row))
        example = result.cf_examples_list[0]
        for source, candidates in (('dense', example.final_cfs_df), ('sparse', example.final_cfs_df_sparse)):
            counts[f'returned_{source}'] = 0 if candidates is None else len(candidates)
            if candidates is None:
                continue
            for _, cf in candidates.iterrows():
                candidate = pd.to_numeric(cf[FEATURES]).astype(float)
                key = tuple(candidate)
                if key in seen:
                    continue
                seen.add(key)
                counts[f'unique_{source}'] += 1
                reasons = _candidate_reasons(row, candidate)
                score = float(a['model'].predict_proba(candidate.to_frame().T)[0, 1])
                if score >= a['threshold']:
                    reasons.append('prediction_not_flipped')
                profile = candidate.to_dict()
                audit.append(dict(source=source, valid=not reasons, reasons=';'.join(reasons),
                                  new_score=score, profile=profile))
                if reasons:
                    continue
                changes = {f: dict(before=float(row[f]), after=float(candidate[f]))
                           for f in MUTABLE if not np.isclose(row[f], candidate[f])}
                cost = sum(1. if f in CATEGORICAL else abs(v['after']-v['before'])/a['meta']['training_std'][f]
                           for f, v in changes.items())
                accepted.append(dict(changes='; '.join(f"{f}: {v['before']:g} -> {v['after']:g}" for f, v in changes.items()),
                    new_score=score, cost=float(cost), valid=True, n_features_changed=len(changes),
                    source=source, profile=profile, change_details=changes, **profile))
        output['status'] = 'success' if accepted else 'no_cf_found'
    except Exception as error:
        if 'No counterfactuals found for any of the query points' in str(error):
            output['status'] = 'no_cf_found'
            output['notes'].append('DiCE returned no candidates in this finite search.')
        else:
            output['status'] = 'error'
            output['notes'].append(f'{type(error).__name__}: {error}')
        # A failed request is never presented as a completed successful search.
        accepted = []
    finally:
        counts['returned_total'] = counts['returned_dense']+counts['returned_sparse']
        counts['unique_candidates'] = counts['unique_dense']+counts['unique_sparse']
        counts['valid_candidates'] = len(accepted)
        counts['duplicate_candidates'] = counts['returned_total']-counts['unique_candidates']
        counts['candidate_validity_numerator'] = len(accepted)
        counts['candidate_validity_denominator'] = counts['unique_candidates']
        counts['candidate_validity'] = len(accepted)/counts['unique_candidates'] if counts['unique_candidates'] else None
        output['counts'] = counts
        output['runtime_seconds'] = perf_counter()-start
    accepted.sort(key=lambda v: (v['cost'], v['n_features_changed'], v['new_score']))
    for rank, candidate in enumerate(accepted, 1):
        candidate['rank'] = rank
    output['candidates'] = pd.DataFrame(accepted, columns=_CF_COLUMNS)
    output['audit'] = pd.DataFrame(audit, columns=['source', 'valid', 'reasons', 'new_score', 'profile'])
    if output['status'] == 'no_cf_found':
        output['notes'].append('No candidate passed all constraints and the tuned prediction threshold; this does not prove infeasibility.')
    return output
