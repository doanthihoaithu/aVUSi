"""Tests for VUS-PR (FFVUS), IndependentNDCG and AVUSI.

Property tests follow the theoretical properties stated in the paper (boundedness,
consistency, monotonicity). The regression test pins the current numbers of the
README demo so that unintended numeric changes are caught.
"""
import numpy as np
import pytest

from conftest import make_series, perfect_dcm, worst_dcm
from metrics.ffvus.ffvus_metrics import FFVUS
from metrics.interpretability_metrics import AVUSI, IndependentNDCG
from utils import estimate_dimension_contribution_by_anomaly_score_with_a_buffer as smooth_dcm

SLOPE = 5


def indep_ndcg(S, DL, DCM, k, w):
    metric = IndependentNDCG(
        max_k=k, max_smoothing_window=w, k_slide=1, smoothing_window_slide=1,
        fix_k=True, fix_smoothing_window=True,
        default_selected_k=k, default_selected_smoothing_window=w,
    )
    return metric.score_for_different_k(y_score=S, y_true_multivariate=DL, dimension_contribution=DCM)


def avusi(L, S, DL, DCM, k, w, M, slope=SLOPE):
    metric = AVUSI(
        max_k=k, max_smoothing_window=w, max_n_interpretability_sensitivity_levels=M,
        k_slide=1, smoothing_window_slide=1, n_interpretability_sensitivity_levels_slide=1,
        fix_k=True, fix_smoothing_window=True, fix_n_interpretability_sensitivity_levels=True,
        default_selected_k=k, default_selected_smoothing_window=w,
        default_selected_n_interpretability_sensitivity_levels=M,
        vus_slope=slope, vus_n_thresholds=M,
    )
    return metric.score_for_different_k(
        y_true_univariate=L, y_score_univariate=S,
        y_true_multivariate=DL, dimension_contribution_multivariate=DCM,
    )


# ── DCM smoothing (Step 1) ──────────────────────────────────────────────────────

class TestSmoothing:
    def test_w0_is_identity(self, series):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        out = smooth_dcm(series["S"], DCM, smoothing_window=0)
        np.testing.assert_array_equal(out, DCM)

    @pytest.mark.parametrize("w", [1, 3, 10])
    def test_shape_preserved_and_finite(self, series, w):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        out = smooth_dcm(series["S"], DCM, smoothing_window=w)
        assert out.shape == DCM.shape
        assert np.isfinite(out).all()
        assert (out >= 0).all()

    def test_constant_dcm_keeps_ranking(self, series):
        # If every row of DCM is the same distribution, smoothing must not change the per-row ranking.
        T, d = series["DL"].shape
        row = np.linspace(1.0, 2.0, d)
        DCM = np.tile(row / row.sum(), (T, 1))
        out = smooth_dcm(series["S"], DCM, smoothing_window=5)
        expected_rank = np.argsort(row)
        for t in range(T):
            np.testing.assert_array_equal(np.argsort(out[t]), expected_rank)


# ── VUS-PR (FFVUS) ──────────────────────────────────────────────────────────────

class TestFFVUS:
    def test_result_shape(self, series):
        res = FFVUS(slope=SLOPE).score(series["L"], series["S"])
        assert set(res) >= {"value", "computation_time"}

    @pytest.mark.parametrize("seed", range(5))
    def test_bounded(self, seed):
        s = make_series(seed=seed)
        S = np.random.default_rng(seed).uniform(size=s["T"])
        v = FFVUS(slope=SLOPE).score(s["L"], S)["value"]
        assert 0.0 <= v <= 1.0

    def test_perfect_scores_beat_random(self, series):
        perfect = FFVUS(slope=SLOPE).score(series["L"], series["L"].copy())["value"]
        rand = FFVUS(slope=SLOPE).score(series["L"], np.random.default_rng(0).uniform(size=series["T"]))["value"]
        assert perfect > rand
        assert perfect == pytest.approx(1.0, abs=1e-6)


# ── IndependentNDCG ─────────────────────────────────────────────────────────────

class TestIndependentNDCG:
    def test_result_keys(self, series):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        res = indep_ndcg(series["S"], series["DL"], DCM, k=3, w=2)
        assert list(res) == [(3, 2)]
        assert set(res[(3, 2)]) == {"value", "computation_time"}

    def test_grid_sweep_keys(self, series):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        metric = IndependentNDCG(
            max_k=4, max_smoothing_window=2, k_slide=1, smoothing_window_slide=1,
            fix_k=False, fix_smoothing_window=False,
            default_selected_k=3, default_selected_smoothing_window=2,
        )
        res = metric.score_for_different_k(series["S"], series["DL"], DCM)
        assert set(res) == {(k, w) for k in range(1, 5) for w in range(0, 3)}

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("w", [0, 3])
    def test_bounded(self, seed, w):
        s = make_series(seed=seed)
        rng = np.random.default_rng(seed)
        DCM = rng.dirichlet(np.ones(s["d"]), size=s["T"])
        v = indep_ndcg(s["S"], s["DL"], DCM, k=3, w=w)[(3, w)]["value"]
        assert 0.0 <= v <= 1.0

    @pytest.mark.parametrize("w", [0, 3])
    def test_fully_interpretable_is_one(self, series, w):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        v = indep_ndcg(series["S"], series["DL"], DCM, k=3, w=w)[(3, w)]["value"]
        assert v == pytest.approx(1.0)

    def test_totally_missed_is_zero(self, series):
        # Anomalous dims ranked last and k smaller than #normal dims -> no anomalous dim in top-k.
        DCM = worst_dcm(series["DL"], np.random.default_rng(1))
        v = indep_ndcg(series["S"], series["DL"], DCM, k=2, w=0)[(2, 0)]["value"]
        assert v == pytest.approx(0.0)

    def test_better_ranking_scores_higher(self, series):
        rng = np.random.default_rng(1)
        good = indep_ndcg(series["S"], series["DL"], perfect_dcm(series["DL"], rng), k=3, w=0)[(3, 0)]["value"]
        bad = indep_ndcg(series["S"], series["DL"], worst_dcm(series["DL"], rng), k=3, w=0)[(3, 0)]["value"]
        assert good > bad


# ── aVUSi ───────────────────────────────────────────────────────────────────────

class TestAVUSI:
    M = 11

    def test_result_structure(self, series):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        res = avusi(series["L"], series["S"], series["DL"], DCM, k=3, w=2, M=self.M)
        key = (3, 2, self.M)
        assert set(res[key]) == {"value", "vus_pr_list", "computation_time"}
        m_list = res[f"n_interpretability_sensitivity_levels_{self.M}_M_list"]
        assert len(m_list) == len(res[key]["vus_pr_list"]) == self.M
        assert m_list[0] == 0.0 and m_list[-1] == 1.0
        # aVUSi is the mean of VUSi(m) over the sensitivity levels.
        assert res[key]["value"] == pytest.approx(np.mean(res[key]["vus_pr_list"]))

    def test_rejects_inconsistent_labels(self, series):
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        L_bad = series["L"].copy()
        L_bad[0] = 1.0 - L_bad[0]
        with pytest.raises(AssertionError):
            avusi(L_bad, series["S"], series["DL"], DCM, k=3, w=0, M=self.M)

    @pytest.mark.parametrize("seed", range(4))
    def test_bounded(self, seed):
        s = make_series(seed=seed)
        DCM = np.random.default_rng(seed).dirichlet(np.ones(s["d"]), size=s["T"])
        res = avusi(s["L"], s["S"], s["DL"], DCM, k=3, w=2, M=self.M)[(3, 2, self.M)]
        assert 0.0 <= res["value"] <= 1.0
        assert all(0.0 <= v <= 1.0 for v in res["vus_pr_list"])

    def test_fully_interpretable_m1_equals_vus_pr(self, series):
        # With I(t)=1 on all anomalies and m=1, the penalized scores equal S, so VUSi(1) == VUS-PR(S).
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        res = avusi(series["L"], series["S"], series["DL"], DCM, k=3, w=0, M=self.M)[(3, 0, self.M)]
        vus_pr = FFVUS(slope=SLOPE).score(series["L"], series["S"])["value"]
        assert res["vus_pr_list"][-1] == pytest.approx(vus_pr, abs=1e-6)

    def test_consistency_fully_interpretable_ge_vus_pr(self, series):
        # Paper property: fully interpretable anomalies -> aVUSi >= VUS-PR(S).
        DCM = perfect_dcm(series["DL"], np.random.default_rng(1))
        res = avusi(series["L"], series["S"], series["DL"], DCM, k=3, w=0, M=self.M)[(3, 0, self.M)]
        vus_pr = FFVUS(slope=SLOPE).score(series["L"], series["S"])["value"]
        assert res["value"] >= vus_pr - 1e-6

    def test_monotonic_in_interpretability(self, series):
        # Paper property: better pointwise interpretability must not decrease aVUSi.
        rng = np.random.default_rng(1)
        args = (series["L"], series["S"], series["DL"])
        good = avusi(*args, perfect_dcm(series["DL"], rng), k=3, w=0, M=self.M)[(3, 0, self.M)]["value"]
        bad = avusi(*args, worst_dcm(series["DL"], rng), k=3, w=0, M=self.M)[(3, 0, self.M)]["value"]
        assert good >= bad


# ── Regression: README / main.py demo ───────────────────────────────────────────

@pytest.mark.slow
def test_readme_demo_values_unchanged():
    """Pins the numbers produced by the README usage example (seed 42, k=d//2, w=5, M=50).
    If this fails after an intentional change to the metrics, update the expected values
    and the README figure together."""
    from main import generate_demo_data

    demo = generate_demo_data(seed=42)
    S, L = demo["S"].astype(np.float64), demo["L"].astype(np.float64)
    DL, DCM = demo["DL"].astype(np.float64), demo["DCM"].astype(np.float64)
    k, w, M = demo["X"].shape[1] // 2, 5, 50

    vus_pr = FFVUS(slope=10).score(L, S)["value"]
    ndcg = indep_ndcg(S, DL, DCM, k=k, w=w)[(k, w)]["value"]
    av = avusi(L, S, DL, DCM, k=k, w=w, M=M)[(k, w, M)]["value"]

    assert vus_pr == pytest.approx(EXPECTED_DEMO["vus_pr"], abs=1e-4)
    assert ndcg == pytest.approx(EXPECTED_DEMO["indep_ndcg"], abs=1e-4)
    assert av == pytest.approx(EXPECTED_DEMO["avusi"], abs=1e-4)


# Matches figures/usage_in_readme/vusi_curve.png.
EXPECTED_DEMO = {"vus_pr": 0.6933, "indep_ndcg": 0.8181, "avusi": 0.8859}
