"""이상 구간: 심어 둔 이상을 찾는지, 고장 난 입력을 거르는지 확인합니다."""

import numpy as np
import pytest
from conftest import FS

from eeganalysis import anomaly, signals


def test_forest_finds_planted_outliers(make_windows):
    w = make_windows()
    w[:8] *= 4
    table = anomaly.features(w, FS)
    score = anomaly.forest_score(anomaly.forest(table), table)
    assert set(np.argsort(-score)[:8]) == set(range(8)) and (score > 0).all() and (score < 1).all()


def test_channel_baseline_sees_dropout_that_average_misses(make_windows):
    w = make_windows()
    baseline = anomaly.ChannelBaseline(w, FS)
    broken = w[:5].copy()
    broken[:, 0] = 0
    z = baseline.features(broken)
    assert (z["폭 z 최소"] < -10).all() and (z["튄 채널 수"] >= 1).all()
    assert (baseline.features(w)["폭 z 최소"] > -10).all()


def test_features_reject_fully_flat_window(make_windows):
    w = make_windows(5)
    w[2] = 0
    with pytest.raises(ValueError):
        anomaly.features(w, FS)
    with pytest.raises(ValueError):
        anomaly.to_windows(np.zeros((2, 100)), FS, 1.0)


def test_simulated_noise_properties():
    burst = anomaly.muscle((3, 4, 600), 600.0, np.random.default_rng(0))
    np.testing.assert_allclose(burst.std(axis=-1), 1)
    f, p = signals.psd(burst, 600.0, 1.0)
    assert (signals.band_power(f, p, (18, 82)) / signals.band_power(f, p, (0, 300)) > 0.95).all()
    assert np.abs(anomaly.electrode_pop(600, 600.0, np.random.default_rng(0))).max() == 1


def test_features_reject_missing_values(make_windows):
    w = make_windows(5)
    w[1, 0, 0] = np.inf
    with pytest.raises(ValueError, match="결측"):
        anomaly.features(w, FS)


def test_windows_with_events_edges():
    label = anomaly.windows_with_events([0, 99, 250, 399, -1, 420], 420, 100.0, 1.0)
    assert label.tolist() == [True, False, True, True]  # 끝 조각(400~419)과 기록 밖은 세지 않음


def test_all_methods_rank_a_planted_outlier_high(make_windows):
    w = make_windows()
    w[0] *= 5
    table = anomaly.features(w, FS)
    for name, score in anomaly.compare_scores(table, table).items():
        assert score.argmax() == 0, name
