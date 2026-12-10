"""Tests of 4_model_selection (labels, split, windows) on small hand-made inputs; no gitignored data needed."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / '4_model_selection'))
import build_labels  # noqa: E402
import make_windows  # noqa: E402

DETS = ['a', 'b', 'c']


def _metrics(rows):
    """rows: (series, set, algorithm, value) -> long table with the same value for every label metric."""
    df = pd.DataFrame(rows, columns=['series', 'set', 'algorithm', 'v'])
    for m in build_labels.LABEL_METRICS:
        df[m] = df['v']
    return df.drop(columns='v')


def test_label_is_argmax_and_ties_go_to_first_detector():
    m = _metrics([('s1', 'paper', 'a', .2), ('s1', 'paper', 'b', .9), ('s1', 'paper', 'c', .5),
                  ('s2', 'paper', 'a', .7), ('s2', 'paper', 'b', .3), ('s2', 'paper', 'c', .7)])
    labels = build_labels.make_labels(m, DETS).set_index('series')
    assert labels.loc['s1', 'label_AVUSI-k5-w10-M50-L64'] == 'b' and labels.loc['s1', 'label_AVUSI-k5-w10-M50-L64_id'] == 1
    assert labels.loc['s2', 'label_AVUSI-k5-w10-M50-L64'] == 'a' and labels.loc['s2', 'n_tied_AVUSI-k5-w10-M50-L64'] == 2


def test_label_ignores_nan_and_non_detector_algorithms():
    m = _metrics([('s1', 'paper', 'a', np.nan), ('s1', 'paper', 'b', .4), ('s1', 'paper', 'c', .1),
                  ('s1', 'paper', 'avg_ens', .99)])
    labels = build_labels.make_labels(m, DETS).iloc[0]
    assert labels['label_VUS_PR-L64'] == 'b' and labels['n_missing_VUS_PR-L64'] == 1


def test_all_nan_series_gets_no_label():
    m = _metrics([('s1', 'paper', d, np.nan) for d in DETS])
    assert build_labels.make_labels(m, DETS).iloc[0]['label_NDCG-k5-w10_id'] == -1


def test_split_is_reproducible_disjoint_and_keeps_test():
    rng = np.random.default_rng(0)
    rows = [(f's{i}', 'paper' if i < 100 else 'test', d, rng.uniform()) for i in range(130) for d in DETS]
    labels = build_labels.make_labels(_metrics(rows), DETS)
    a = build_labels.split_paper_series(labels, 0.2, seed=1).set_index('series')['set']
    b = build_labels.split_paper_series(labels, 0.2, seed=1).set_index('series')['set']
    assert a.equals(b)
    assert (a[[f's{i}' for i in range(100, 130)]] == 'test').all()
    assert a.value_counts().to_dict() == {'train': 80, 'test': 30, 'val': 20}


def test_split_handles_a_class_with_one_series():
    rows = [(f's{i}', 'paper', d, (1.0 if d == 'a' else 0.0)) for i in range(20) for d in DETS]
    rows += [('s99', 'paper', 'a', 0.0), ('s99', 'paper', 'b', 0.0), ('s99', 'paper', 'c', 1.0)]
    labels = build_labels.make_labels(_metrics(rows), DETS)
    assert set(build_labels.split_paper_series(labels, 0.2, seed=0)['set']) == {'train', 'val'}


@pytest.mark.parametrize('T, w, expected', [(96, 32, [0, 32, 64]), (100, 32, [0, 4, 36, 68]), (31, 32, [])])
def test_window_starts_cover_the_series(T, w, expected):
    starts = make_windows.window_starts(T, w)
    assert starts.tolist() == expected
    if len(starts):
        assert starts[-1] + w == T


def test_series_windows_are_z_normalised_channels_first():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, size=(100, 4))
    X[:, 2] = 7.0  # constant dimension
    windows, starts = make_windows.series_windows(X, 32)
    assert windows.shape == (4, 4, 32) and windows.dtype == np.float32
    Z = make_windows.z_normalise(X)
    np.testing.assert_allclose(Z[:, [0, 1, 3]].mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(Z[:, [0, 1, 3]].std(0), 1, atol=1e-12)
    assert (Z[:, 2] == 0).all()
    np.testing.assert_allclose(windows[1], Z[starts[1]:starts[1] + 32].T, rtol=1e-6)


def test_baselines_oracle_bounds_every_detector_and_random_is_the_mean():
    import evaluate_baselines
    rng = np.random.default_rng(0)
    dets = evaluate_baselines.DETECTORS
    sets = ['train'] * 6 + ['val'] * 2 + ['test'] * 3
    rows = [(f's{i}', s, d, *rng.uniform(size=3)) for i, s in enumerate(sets) for d in dets + ['avg_ens']]
    metrics = pd.DataFrame(rows, columns=['series', 'set', 'algorithm', 'VUS_PR-L64', 'NDCG-k5-w10', 'AVUSI-k5-w10-M50-L64'])
    labels = build_labels.make_labels(metrics.assign(set='paper'), dets)
    split = labels.assign(set=labels.series.map(dict(zip(metrics.series, metrics.set))))
    out = evaluate_baselines.baseline_choices(metrics, split)
    assert set(out.set) == {'val', 'test'} and out.groupby('baseline').size().eq(5).all()
    for m in ['VUS_PR-L64', 'NDCG-k5-w10', 'AVUSI-k5-w10-M50-L64']:
        best = out[out.baseline.str.startswith('single:')].groupby('series')[m].max()
        oracle = out[out.baseline == f'oracle:{m}'].set_index('series')[m]
        pd.testing.assert_series_equal(oracle.sort_index(), best.sort_index(), check_names=False)
        rand = out[out.baseline == 'random'].set_index('series')[m]
        mean = out[out.baseline.str.startswith('single:')].groupby('series')[m].mean()
        np.testing.assert_allclose(rand.sort_index(), mean.sort_index())


def test_topk_weights_keep_k_largest_and_renormalise():
    import evaluate_combination as ec
    w = ec.topk_weights([0.1, 0.5, 0.0, 0.3, 0.1], 2)
    np.testing.assert_allclose(w, [0, 0.625, 0, 0.375, 0])
    np.testing.assert_allclose(ec.topk_weights([0.2, 0.2, 0.2], 1), [1, 0, 0])  # tie -> lower index
    np.testing.assert_allclose(ec.topk_weights([0, 0, 0], 2), [1, 0, 0])        # all zero -> top entry


def test_combine_k1_is_the_detector_and_uniform_matches_avg_ens_formula():
    import evaluate_combination as ec
    rng = np.random.default_rng(0)
    T, n, d = 50, 4, 3
    S = rng.uniform(size=(T, n))
    DCM = rng.dirichlet(np.ones(d), size=(T, n))
    s1, dcm1 = ec.combine(S, DCM, np.eye(n)[2])
    np.testing.assert_allclose(s1, S[:, 2], rtol=1e-6)
    np.testing.assert_allclose(dcm1, DCM[:, 2], atol=1e-12)
    su, dcmu = ec.combine(S, DCM, np.ones(n) / n)
    np.testing.assert_allclose(su, S.mean(1), rtol=1e-6)
    c = S / n + 1e-5
    np.testing.assert_allclose(dcmu, (DCM * (c / c.sum(1, keepdims=True))[:, :, None]).sum(1), atol=1e-12)
    np.testing.assert_allclose(dcmu.sum(1), 1, atol=1e-9)  # rows stay normalised
