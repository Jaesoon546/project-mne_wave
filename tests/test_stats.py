"""통계: 손계산 값, 우연 수준, 경계 조건."""

import numpy as np
import pytest

from eeganalysis import stats


def test_holm_matches_hand_calculation():
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert stats.holm([0.9, 0.8]).max() <= 1


def test_sign_flip_is_uniform_without_effect_and_small_with_effect(rng):
    p = [stats.sign_flip_p(np.random.default_rng(k).normal(size=12), repeats=500, seed=k) for k in range(300)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.09
    assert stats.sign_flip_p(np.ones(12) + 0.1 * rng.normal(size=12)) < 0.01


def test_sign_flip_minimum_and_all_zero():
    assert stats.sign_flip_p(np.ones(30), repeats=1000) == pytest.approx(1 / 1001)
    assert stats.sign_flip_p(np.zeros(5), repeats=100) == 1


def test_bootstrap_ci_covers_mean():
    hits = 0
    for k in range(200):
        low, high = stats.bootstrap_ci(np.random.default_rng(k).normal(1, 1, 40), repeats=400, seed=k)
        hits += low <= 1 <= high
    assert 0.88 < hits / 200 <= 1
    with pytest.raises(ValueError):
        stats.bootstrap_ci([1.0])


def test_paired_summary_rejects_missing():
    with pytest.raises(ValueError):
        stats.paired_summary([1.0, np.nan, 2.0])


def test_shift_null_matches_direct_roll(rng):
    x, y = rng.normal(size=(3, 200)), rng.normal(size=200)
    null = stats.shift_null(x, y, repeats=1, minimum=7, seed=1)
    shift = np.random.default_rng(1).integers(7, 193, 1)[0]
    np.testing.assert_allclose(null[:, 0], [abs(np.corrcoef(row, np.roll(y, shift))[0, 1]) for row in x], atol=1e-10)


def test_robust_z_ignores_outlier_and_rejects_constant():
    z = stats.robust_z([1, 2, 3, 4, 1000])
    assert z[2] == 0 and z[4] > 100 and abs(z[0]) < 2
    with pytest.raises(ValueError):
        stats.robust_z([1, 1, 1, 5])
    with pytest.raises(ValueError):
        stats.robust_z([1, 2, np.nan])


def test_evoked_power_p_finds_only_the_responding_channel():
    e = np.random.default_rng(2).normal(size=(60, 8, 50))
    e[:, 3] += 1.0
    p = stats.evoked_power_p(e, slice(None), repeats=500)
    assert p[3] == pytest.approx(1 / 501) and np.delete(p, 3).min() > 0.05


def test_block_draws_keep_neighbours_together():
    for d in stats.block_draws(57, 20, block=10):
        assert len(d) == 57 and d.min() >= 0 and d.max() < 57
        assert (np.diff(d[:10]) == 1).all()
    with pytest.raises(ValueError):
        next(stats.block_draws(5, 1, block=10))


def test_block_ci_contains_the_estimate():
    truth = np.arange(200) % 4 == 0
    low, high = stats.block_ci(lambda t: t.mean(), truth, repeats=300)
    assert low <= 0.25 <= high
