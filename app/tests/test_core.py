"""Run: .venv/Scripts/python app/tests/test_core.py (no pytest dependency).

Tests the public API against the completed analysis artifacts, not a second
training/explanation pipeline. Does not modify results, figures or run_all.py.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'app'))
import core


def raises_value_error(fn, text=None):
    try:
        fn()
    except ValueError as exc:
        assert str(exc)
        if text:
            assert text in str(exc), str(exc)
    else:
        raise AssertionError('Expected ValueError')


def test_artifacts_and_export_parity():
    a = core.load_artifacts()
    assert a is core.load_artifacts(), 'Artifacts must be cached.'
    assert len(core.FEATURES) == 23 and set(core.FEATURE_INFO) == set(core.FEATURES)
    assert a['meta']['features'] == core.FEATURES
    for month in range(1, 7):
        assert core.FEATURE_INFO[f'PAY_AMT{month}']['label'].startswith('Recorded payment')
        assert core.FEATURE_INFO[f'PAY_{month}']['label'].startswith('Repayment status')
    assert a['meta']['seed'] == 42
    assert np.isclose(a['threshold'], .655, rtol=0, atol=1e-12)
    protocol = json.loads((ROOT/'results/00_protocol.json').read_text())
    assert protocol['fast'] is False
    assert a['threshold'] == protocol['xgboost_threshold']
    assert a['meta']['train_sample_is_complete_training']
    assert len(a['train']) == 18000 and len(a['test']) == 7500 and len(a['background']) == 64
    pd.testing.assert_frame_equal(a['train'].sample(64, random_state=42).reset_index(drop=True), a['background'])
    assert a['meta']['source_sha256'] == hashlib.sha256((ROOT/'data/credit_default.csv').read_bytes()).hexdigest()
    params = a['model'].get_params()
    for key, value in a['meta']['model_params'].items():
        assert params[key] == value, key
    y = a['test_target']
    p = a['model'].predict_proba(a['test'])[:, 1]
    pred = p >= a['threshold']
    reference = pd.read_csv(ROOT/'results/02_model_performance.csv').set_index('model').loc['XGBoost']
    for name, actual in dict(accuracy=accuracy_score(y, pred), roc_auc=roc_auc_score(y, p),
        average_precision=average_precision_score(y, p), f1=f1_score(y, pred)).items():
        assert np.isclose(actual, reference[name], rtol=0, atol=1e-12), (name, actual, reference[name])
    raw = pd.read_csv(ROOT/'data/credit_default.csv')
    train, test = train_test_split(raw.index, test_size=.25,
        stratify=raw['default payment next month'], random_state=42)
    train, val = train_test_split(train, test_size=.2,
        stratify=raw.loc[train, 'default payment next month'], random_state=42)
    assert a['meta']['train_indices'] == train.tolist()
    assert a['meta']['validation_indices'] == val.tolist()
    assert a['meta']['test_indices'] == test.tolist()
    assert np.isclose(params['scale_pos_weight'], (a['train_target'] == 0).sum()/(a['train_target'] == 1).sum())
    assert 'run_all' not in sys.modules and 'streamlit' not in sys.modules


def test_validation_and_prediction():
    default = core.default_applicant()
    assert set(default) == set(core.FEATURES)
    altered = core.default_applicant()
    altered['AGE'] = core.FEATURE_INFO['AGE']['min']
    assert core.default_applicant() == default, 'Defaults must be returned as a copy.'
    result = core.predict(default)
    assert set(result) == {'score', 'threshold', 'decision', 'margin'}
    assert 0 <= result['score'] <= 1
    assert result['margin'] == result['score']-result['threshold']
    assert result['decision'] in ('predicted default', 'predicted non-default')
    reverse = dict(reversed(list(default.items())))
    assert core.predict(reverse) == result, 'Input dictionary order must not affect feature order.'
    assert core.sample_applicants(5).equals(core.sample_applicants(5))
    flagged = core.sample_applicants(5, flagged_only=True)
    assert list(flagged) == core.FEATURES and len(flagged) == 5
    for record in flagged.to_dict('records'):
        assert core.predict(record)['decision'] == 'predicted default'
    assert core.sample_applicants(0).empty
    for field, bad in [('AGE', np.nan), ('AGE', np.inf), ('AGE', 25.5), ('SEX', 1.5),
                       ('SEX', 99), ('PAY_AMT2', -1), ('LIMIT_BAL', 'unknown'), ('SEX', True)]:
        applicant = dict(default, **{field: bad})
        for fn in (core.predict, core.explain_shap, core.explain_lime, core.counterfactuals):
            raises_value_error(lambda fn=fn: fn(applicant), field)
    for fn in (core.predict, core.explain_shap, core.explain_lime, core.counterfactuals):
        raises_value_error(lambda fn=fn: fn(dict(default, UNKNOWN=0)), 'Unknown feature')
        raises_value_error(lambda fn=fn: fn({f: v for f, v in default.items() if f != 'AGE'}), 'Missing feature')
    for f, info in core.FEATURE_INFO.items():
        assert {'label', 'description', 'kind', 'mutable'}.issubset(info)
        assert info['mutable'] == (f in core.MUTABLE)
        if info['kind'] == 'continuous':
            raises_value_error(lambda: core.predict(dict(default, **{f: info['max']+1})), f)
        else:
            assert default[f] in info['values']
    raises_value_error(lambda: core.sample_applicants(-1))
    raises_value_error(lambda: core.sample_applicants(True))
    raises_value_error(lambda: core.explain_lime(default, seed=-1))
    raises_value_error(lambda: core.counterfactuals(default, n=0))


def test_explanations_against_analysis():
    a = core.load_artifacts()
    agreement = pd.read_csv(ROOT/'results/03_agreement_by_applicant.csv').set_index('applicant')
    quality = pd.read_csv(ROOT/'results/03_explanation_quality.csv')
    quality = quality[(quality.method == 'LIME') & (quality.experiment == 'comparison')].set_index('applicant')
    assert len(agreement) == 100
    for ix in agreement.index[:3]:
        applicant = a['test'].loc[ix].to_dict()
        shap = core.explain_shap(applicant)
        lime = core.explain_lime(applicant)
        for explanation in (shap, lime):
            assert list(explanation) == ['feature', 'value', 'contribution']
            assert set(explanation.feature) == set(core.FEATURES)
            assert explanation.contribution.abs().is_monotonic_decreasing
            assert np.isfinite(explanation.contribution).all()
        assert np.isclose(shap.attrs['base_value']+shap.contribution.sum(), core.predict(applicant)['score'], atol=1e-5)
        assert np.isclose(lime.attrs['base_value']+lime.contribution.sum(), lime.attrs['local_prediction'])
        assert np.isclose(lime.attrs['r2'], quality.loc[ix, 'local_r2'], rtol=0, atol=1e-9)
        assert np.isclose(lime.attrs['rmse'], quality.loc[ix, 'weighted_rmse'], rtol=0, atol=1e-9)
        assert np.isclose(lime.attrs['reconstruction_error'], quality.loc[ix, 'reconstruction_error'], rtol=0, atol=1e-9)
        actual = core.compare_explanations(shap, lime)
        for key, field in [('spearman', 'spearman_rank_corr'), ('top5_jaccard', 'top5_jaccard'),
                           ('sign_agreement_top5', 'sign_agreement_top5')]:
            assert np.isclose(actual[key], agreement.loc[ix, field], rtol=0, atol=1e-12), (ix, key, actual)
        assert actual == core.compare_explanations(shap.sample(frac=1, random_state=4), lime.sample(frac=1, random_state=5))
    repeat = core.explain_lime(applicant)
    pd.testing.assert_frame_equal(repeat, lime)
    varied = core.explain_lime(applicant, seed=43)
    assert not np.allclose(varied.set_index('feature').loc[core.FEATURES, 'contribution'],
                           lime.set_index('feature').loc[core.FEATURES, 'contribution'])
    raises_value_error(lambda: core.compare_explanations(shap.iloc[:3], lime))
    zero = shap.copy()
    zero['contribution'] = 0.
    assert core.compare_explanations(zero, zero) == dict(spearman=1., top5_jaccard=1., sign_agreement_top5=1.)


def test_counterfactual_constraints_and_statuses():
    a = core.load_artifacts()
    row = pd.Series(core.default_applicant(), dtype=float)
    row.BILL_AMT1, row.PAY_AMT1 = 100., 5000.
    assert core._ranges_for(row)['PAY_AMT1'] == [5000., 5000.]
    assert core._candidate_reasons(row, row.copy()) == []
    bad = row.copy()
    bad.PAY_AMT1 = 5001
    assert 'payment_scenario_cap' in core._candidate_reasons(row, bad)
    for current, expected in ((-2, {-2}), (-1, {-1}), (0, {-1, 0}), (2, {-1, 0, 2})):
        row.PAY_1 = current
        assert set(core._permitted_pay_statuses(row)) == expected
        assert str(current) in core._ranges_for(row)['PAY_1']
    row.PAY_1 = -1
    bad = row.copy()
    bad.PAY_1 = 0
    assert 'status_must_improve_or_stay' in core._candidate_reasons(row, bad)
    for f in core.IMMUTABLE:
        bad = row.copy()
        bad[f] += 1
        assert 'immutable_history_or_demographics' in core._candidate_reasons(row, bad), f
    # Real DiCE request: no valid CF is a permitted finite-search result, not an error.
    applicant = core.sample_applicants(1, flagged_only=True).iloc[0].to_dict()
    result = core.counterfactuals(applicant)
    assert result['status'] in ('success', 'no_cf_found'), result['notes']
    counts, candidates, audit = result['counts'], result['candidates'], result['audit']
    assert {'changes', 'new_score', 'cost', 'valid'}.issubset(candidates)
    assert counts['returned_total'] == counts['returned_dense']+counts['returned_sparse']
    assert counts['unique_candidates'] == len(audit) == counts['candidate_validity_denominator']
    assert counts['valid_candidates'] == len(candidates) == counts['candidate_validity_numerator']
    assert counts['duplicate_candidates'] == counts['returned_total']-len(audit)
    assert candidates.cost.is_monotonic_increasing
    original = pd.Series(applicant)
    for candidate in candidates.itertuples():
        new = pd.Series(candidate.profile)
        assert core._candidate_reasons(original, new) == []
        assert np.array_equal(new[core.IMMUTABLE], original[core.IMMUTABLE])
        assert core.predict(candidate.profile)['score'] == candidate.new_score < a['threshold']
        cost = sum(1. if f in core.CATEGORICAL else abs(v['after']-v['before'])/a['meta']['training_std'][f]
                   for f, v in candidate.change_details.items())
        assert np.isclose(candidate.cost, cost)
    unflagged = a['test'].loc[a['model'].predict_proba(a['test'])[:, 1] < a['threshold']].iloc[0].to_dict()
    assert core.counterfactuals(unflagged)['status'] == 'not_needed'
    original_generator = core._generate_candidates
    try:
        def raise_error(*args):
            raise RuntimeError('injected configuration failure')
        core._generate_candidates = raise_error
        result = core.counterfactuals(applicant)
        assert result['status'] == 'error' and result['candidates'].empty
        assert any('injected configuration failure' in n for n in result['notes'])
        def raise_exhaustion(*args):
            raise ValueError('No counterfactuals found for any of the query points! Kindly check your configuration.')
        core._generate_candidates = raise_exhaustion
        result = core.counterfactuals(applicant)
        assert result['status'] == 'no_cf_found' and result['candidates'].empty
    finally:
        core._generate_candidates = original_generator


def test_lime_reliability_on_extreme_valid_applicant():
    applicant = {f: max(info['values']) if info['kind'] == 'categorical' else info['max']
                 for f, info in core.FEATURE_INFO.items()}
    explanation = core.explain_lime(applicant)
    attrs = explanation.attrs
    assert attrs['reliable'] is False, attrs
    assert isinstance(attrs['reliability_note'], str) and attrs['reliability_note']
    assert attrs['effective_neighbours'] < 30 or attrs['weighted_target_var'] < 1e-8 or attrs['reconstruction_error'] > .1
    assert np.isfinite(explanation.contribution).all()
    assert np.isclose(attrs['base_value']+explanation.contribution.sum(), attrs['local_prediction'])
    # A perfect reported surrogate fit must not override missing donor support.
    if attrs['r2'] == 1. and explanation.contribution.eq(0).all():
        assert attrs['reliable'] is False


def test_lime_reliability_diagnostics():
    varied_target = np.tile([0., 1.], 20)
    supported = core._lime_reliability(np.ones(40), varied_target, .02)
    assert np.isclose(supported['effective_neighbours'], 40)
    assert np.isclose(supported['weighted_target_var'], .25)
    assert supported['reliable'] is True
    tiny_weights = core._lime_reliability(np.full(40, 1e-250), varied_target, .02)
    assert np.isclose(tiny_weights['effective_neighbours'], 40)
    assert np.isclose(tiny_weights['weighted_target_var'], .25)
    assert tiny_weights['reliable'] is True
    assert core._lime_reliability(np.ones(29), varied_target[:29], .02)['reliable'] is False
    assert core._lime_reliability(np.ones(40), np.ones(40), .02)['reliable'] is False
    assert core._lime_reliability(np.ones(40), varied_target, .100001)['reliable'] is False
    collapsed = core._lime_reliability(np.zeros(40), varied_target, 0.)
    assert collapsed['effective_neighbours'] == 0.
    assert collapsed['weighted_target_var'] == 0.
    assert collapsed['reliable'] is False
    assert 'collapsed' in collapsed['reliability_note']
    note = ' '.join(core._CF_NOTES)
    assert 'Finite-search failure does not prove infeasibility' in note
    assert 'returned profile edits do not establish real-world affordability, causal recourse, or global minimum cost' in note


if __name__ == '__main__':
    protected = [ROOT/'run_all.py']+list((ROOT/'results').glob('*'))
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected if p.is_file()}
    tests = [test_artifacts_and_export_parity, test_validation_and_prediction,
             test_explanations_against_analysis, test_counterfactual_constraints_and_statuses,
             test_lime_reliability_on_extreme_valid_applicant, test_lime_reliability_diagnostics]
    for test in tests:
        test()
        print('PASS', test.__name__, flush=True)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())
    print('All core tests passed; run_all.py and results were unchanged.', flush=True)
