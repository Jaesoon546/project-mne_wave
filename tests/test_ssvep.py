"""SSVEP: 정답을 아는 주파수, 정답이 새지 않는지, 경계 조건."""

import numpy as np
import pandas as pd
import pytest
from conftest import FS

from eeganalysis import config, dataio, ssvep


def test_frequency_snr_detects_off_grid_frequency(rng):
    t = np.arange(1000) / FS
    x = np.sin(2 * np.pi * 9.59 * t) + rng.normal(size=(1, 1000))
    assert ssvep.frequency_snr(x, 9.59, FS)[0] > 50
    noise = np.random.default_rng(3).normal(size=(4000, 1000))
    log_ratio = np.log2(ssvep.frequency_snr(noise, 9.59, FS))
    assert abs(np.median(noise.mean(axis=1))) < 0.1 and -1.2 < log_ratio.mean() < -0.3  # 잡음만 있으면 로그 평균이 0보다 작습니다.


def test_frequency_snr_rejects_short_window():
    with pytest.raises(ValueError):
        ssvep.frequency_snr(np.zeros((1, 100)), 6.0 / 4, FS)
    assert np.isnan(ssvep.frequency_snr(np.zeros((1, 1000)), 10, FS)[0])


@pytest.mark.parametrize("target", range(5))
def test_cca_and_filter_bank_pick_the_target(rng, target):
    t = np.arange(1500) / FS
    f = config.NOMINAL[target]
    x = np.array([np.sin(2 * np.pi * f * t + p) + 0.5 * np.sin(4 * np.pi * f * t + p) for p in (0, 1, 2)]) + rng.normal(0, 1.5, (3, 1500))
    refs = [ssvep.reference(v, 1000, FS, 2) for v in config.NOMINAL]
    assert ssvep.cca(x[:, 250:1250], refs).argmax() == target
    bank = ssvep.filter_bank(x, FS)
    score = sum(w * ssvep.cca(b[:, 250:1250], refs) ** 2 for w, b in zip(ssvep.bank_weights(), bank))
    assert score.argmax() == target


def test_information_rate_known_values():
    assert ssvep.information_rate(1, 4, 60) == pytest.approx(2)
    assert ssvep.information_rate(0.2, 5, 1) == 0
    assert ssvep.information_rate(0.1, 5, 1) == 0


def test_ssvep_data_and_no_label_leak():
    sessions, channels, sfreq = dataio.load_ssvep()
    assert len(sessions) == 48 and len({s.person for s in sessions}) == 11 and sfreq == 250
    for s in sessions:
        main = np.flatnonzero(s.is_main)
        assert len(main) == 15 and set(np.bincount(s.labels[main])) == {3}
        rest = s.windows[main, 0] + config.REST_SECONDS[0] * sfreq
        assert (rest >= s.windows[main - 1, 1]).all()  # 휴식이 앞 자극과 겹치지 않음
        assert ssvep.segment(0, config.STIM_SECONDS, sfreq).stop <= (s.windows[main, 1] - s.windows[main, 0]).min()
    s = sessions[0]
    before = ssvep.candidate_frequencies(s)
    changed = s.windows.copy()
    changed[s.is_main, 2] = 1.0  # 본 실험의 정답을 망가뜨려도
    np.testing.assert_array_equal(before, ssvep.candidate_frequencies(dataio.Session(s.name, s.person, s.eeg, changed, s.is_main)))


def test_person_means_weigh_sessions_equally():
    trials = pd.DataFrame({"사람": ["a"] * 4, "기록": ["a1", "a1", "a1", "a2"], "휴식": 1.0, "점멸": [2, 2, 2, 8]})
    assert ssvep.person_means(trials).loc["a", "점멸"] == 2  # log2 값 1과 3의 평균


def test_flicker_gain_is_positive_only_with_response(rng):
    onset = np.arange(3) * 3000 + 1500
    windows = np.array([[0, 1, 10.0], *[(a, a + 1250, 10.0) for a in onset]])
    x = rng.normal(size=(1, 10500))
    quiet = dataio.Session("a1", "a", x.copy(), windows, np.arange(4) > 0)
    for a in onset:
        x[:, a : a + 1250] += np.sin(2 * np.pi * 10 * np.arange(1250) / FS)
    loud = dataio.Session("b1", "b", x, windows, np.arange(4) > 0)
    gain = ssvep.flicker_gain([loud, quiet], ["Oz"], FS, names=("Oz",))
    assert gain[1] > 4 and abs(gain[0]) < 4  # 결과는 사람 이름순
    with pytest.raises(ValueError, match="O9"):
        ssvep.flicker_gain([loud], ["Oz"], FS, names=("O9",))


def test_half_rise():
    moments = np.arange(-2, 5, 0.5)
    step = np.where(moments >= 1, 1.0, 0.0)[None]
    assert ssvep.half_rise(step, moments) == 1
    assert np.isnan(ssvep.half_rise(-step, moments))
