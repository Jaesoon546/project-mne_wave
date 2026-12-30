"""깜빡임 제거 방법의 비교: 한쪽 기록에서 배우고 다른 쪽에서 평가합니다."""

from __future__ import annotations

import mne
import numpy as np

from . import config, signals


def eye_components(filtered_raw, limit: float = config.EOG_LIMIT, **options):
    """(ICA, EOG와의 |상관|이 limit 이상인 성분 번호, 성분마다의 |상관|). options는 signals.fit_ica로 넘깁니다."""
    model = signals.fit_ica(filtered_raw, **options)
    match = signals.abs_corr(model.get_sources(filtered_raw).get_data(), filtered_raw.get_data("eog"))[:, 0]
    return model, [int(i) for i in np.flatnonzero(match >= limit)], match


def by_ica(train, test, **options):
    """train에서 배운 눈 성분을 test에서 뺀 사본."""
    model, remove, _ = eye_components(train, **options)
    return model.apply(test.copy(), exclude=remove, verbose=False)


def by_regression(train, test):
    """train에서 배운 EOG 배율로 test의 EOG 성분을 뺀 사본."""
    model = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog").fit(train)
    return model.apply(test.copy())


def scores(before, after, blinks, front, back) -> dict:
    """제거 효과(깜빡임 폭)와 부작용(깜빡임 없는 구간의 변화, 뒤통수 알파 변화)."""
    sfreq = before.info["sfreq"]
    old, new = (np.ptp(signals.blink_average(r, blinks, front), axis=1).mean() for r in (before, after))
    quiet = ~signals.blink_mask(before.n_times, blinks, sfreq)
    x, y = (r.get_data("eeg")[:, quiet] for r in (before, after))
    alpha = []
    for r in (before, after):
        freqs, power = signals.psd(r.get_data(back) * 1e6, sfreq)
        alpha.append(signals.band_power(freqs, power, config.BANDS["알파"]).mean())
    return {
        "깜빡임 폭(μV)": new,
        "깜빡임 폭 감소(%)": 100 * (1 - new / old),
        "깜빡임 없는 구간의 변화(%)": 100 * ((x - y) ** 2).sum() / (x**2).sum(),
        "뒤통수 알파 변화(%)": 100 * (alpha[1] / alpha[0] - 1),
    }
