"""스펙트럼·유발 반응·시간 변화: 정답을 아는 신호로 확인합니다."""

import numpy as np
import pytest
from conftest import FS

from eeganalysis import config, signals


def test_psd_area_of_sine():
    t = np.arange(int(20 * FS)) / FS
    f, p = signals.psd(10 * np.sin(2 * np.pi * 10 * t), FS)
    assert signals.band_power(f, p, (8, 12)) == pytest.approx(50, rel=1e-3)
    assert f[p.argmax()] == 10


def test_band_edges_do_not_overlap():
    f, p = np.arange(0, 50, 0.25), np.ones(200)
    total = sum(signals.band_power(f, p, b) for b in config.BANDS.values())
    assert total == pytest.approx(signals.band_power(f, p, (1, 45)))


def test_psd_and_band_errors():
    with pytest.raises(ValueError):
        signals.psd(np.zeros(10), FS)
    with pytest.raises(ValueError):
        signals.band_power(np.arange(5.0), np.ones(5), (2.1, 2.2))


@pytest.mark.parametrize("exponent", [0.8, 1.5, 2.2])
def test_aperiodic_fit_recovers_exponent_despite_peak(exponent):
    f = np.arange(0.25, 45, 0.25)
    p = 100 * f**-exponent * 10 ** (1.0 * np.exp(-((f - 10) ** 2) / 2))
    offset, found, r2 = signals.aperiodic_fit(f, p)
    assert found == pytest.approx(exponent, abs=0.1) and r2 > 0.98
    hz, height = signals.alpha_peak(f, p)
    assert hz == 10 and height == pytest.approx(10, abs=1.0)


def test_two_peaks_are_both_found_and_flat_background_has_none():
    f = np.arange(0.25, 45, 0.25)
    bump = lambda c: 0.8 * np.exp(-((f - c) ** 2) / 0.5)
    found = signals.spectral_peaks(f, f**-1.0 * 10 ** (bump(8) + bump(11.5)))
    assert sorted(hz for hz, _ in found) == [8, 11.5]
    assert signals.spectral_peaks(f, f**-1.0) == []


def test_evoked_snr_follows_theory():
    t = np.arange(100)
    shape = np.sin(2 * np.pi * t / 50)
    values = []
    for k in range(300):
        e = shape + np.random.default_rng(k).normal(0, 2, (40, 100))
        values.append([signals.evoked_snr(e, slice(None)), signals.evoked_snr(e, slice(None), noise="variance")])
    expected = 1 + 40 * 0.5 / 4
    np.testing.assert_allclose(np.median(values, axis=0), expected, rtol=0.1)


def test_evoked_snr_is_one_without_response():
    values = [signals.evoked_snr(np.random.default_rng(k).normal(size=(40, 200)), slice(None), noise="variance") for k in range(200)]
    assert np.mean(values) == pytest.approx(1, abs=0.05)
    with pytest.raises(ValueError):
        signals.evoked_snr(np.ones((1, 5)), slice(None))


def test_cut_epochs_indexing_and_bounds():
    x = np.zeros((1, 1000))
    x[0, 500] = 1
    e, times = signals.cut_epochs(x, [500], 100.0, (-0.2, 0.5))
    assert e.shape == (1, 1, 71) and times[e[0, 0].argmax()] == 0
    with pytest.raises(ValueError):
        signals.cut_epochs(x, [5], 100.0, (-0.2, 0.5))


def test_abs_corr_ignores_sign_and_scale(rng):
    x = rng.normal(size=(2, 300))
    np.testing.assert_allclose(np.diag(signals.abs_corr(x, -3 * x + 5)), 1)


def test_psd_rejects_missing_values():
    x = np.zeros(2000)
    x[5] = np.nan
    with pytest.raises(ValueError, match="결측"):
        signals.psd(x, FS)


def test_sliding_power_follows_amplitude():
    t = np.arange(int(20 * FS)) / FS
    x = np.where(t < 10, 1, 10) * np.sin(2 * np.pi * 10 * t)
    moment, power = signals.sliding_log_power(x[None], FS, (8, 13))
    assert moment[0] == 1 and power[-1] - power[0] == pytest.approx(2, abs=1e-6)
    with pytest.raises(ValueError):
        signals.sliding_log_power(x[None, :100], FS, (8, 13))


def test_phase_surrogate_keeps_spectrum_and_channel_relation(rng):
    x = rng.normal(size=(2, 1000))
    y = signals.phase_surrogate(x, rng)
    np.testing.assert_allclose(np.abs(np.fft.rfft(y))[:, 1:-1], np.abs(np.fft.rfft(x))[:, 1:-1])
    assert np.corrcoef(y)[0, 1] == pytest.approx(np.corrcoef(x)[0, 1], abs=0.01)
    assert abs(np.corrcoef(x[0], y[0])[0, 1]) < 0.2


def test_blink_mask_stays_inside_record():
    mask = signals.blink_mask(100, [2, 98], 10.0, half=0.5)
    assert mask[:8].all() and mask[93:].all() and not mask[8:93].any()
