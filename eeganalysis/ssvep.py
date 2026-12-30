"""SSVEP: 정한 주파수의 SNR, 시간 경과, CCA와 필터뱅크 CCA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .config import NOMINAL, REST_SECONDS, SNR_NEIGHBORS, SSVEP_BACK, STIM_SECONDS
from .dataio import channel_index


def segment(onset: float, seconds, sfreq: float) -> slice:
    first = int(onset) + int(round(seconds[0] * sfreq))
    return slice(first, first + int(round((seconds[1] - seconds[0]) * sfreq)))


def fourier_power(x: np.ndarray, freqs, sfreq: float) -> np.ndarray:
    """|Σ (x[n]-평균)·exp(-j2πfn/fs)|². 자극 주파수가 FFT 칸에 맞지 않아도 정확히 그 주파수를 봅니다."""
    x = np.atleast_2d(np.asarray(x, float))
    x = x - x.mean(axis=-1, keepdims=True)
    waves = np.exp(-2j * np.pi * np.outer(np.arange(x.shape[-1]), np.atleast_1d(freqs)) / sfreq)
    return np.abs(x @ waves) ** 2


def frequency_snr(x: np.ndarray, freq: float, sfreq: float, neighbors=SNR_NEIGHBORS) -> np.ndarray:
    """P(f) ÷ 이웃 f ± {2,3,4}/T의 평균 파워. 반응이 없으면 1 근처입니다."""
    step = sfreq / np.shape(x)[-1]
    targets = np.concatenate([[freq], [freq + s * k * step for k in neighbors for s in (-1, 1)]])
    if targets.min() <= 0 or targets.max() >= sfreq / 2:
        raise ValueError(f"{freq:.2f} Hz의 이웃 주파수가 0~{sfreq / 2:.0f} Hz를 벗어납니다. 구간이 너무 짧습니다.")
    power = fourier_power(x, targets, sfreq)
    noise = power[..., 1:].mean(axis=-1)
    return np.divide(power[..., 0], noise, out=np.full(noise.shape, np.nan), where=noise > 0)


def trial_table(sessions, channels, sfreq: float, groups: dict, harmonics=(1, 2, 3)):
    """본 실험 시행마다 영역·고조파별 휴식/점멸 SNR을 한 줄씩 정리합니다.

    휴식 구간도 다음에 나올 자극과 같은 주파수로 재서, 주파수마다 다른 원래 파워의 영향을 지웁니다.
    """
    rows = []
    for s in sessions:
        for i in np.flatnonzero(s.is_main):
            onset, _, freq = s.windows[i]
            for region, names in groups.items():
                pick = channel_index(channels, names)
                rest = s.eeg[pick][:, segment(onset, REST_SECONDS, sfreq)]
                stim = s.eeg[pick][:, segment(onset, STIM_SECONDS, sfreq)]
                for h in harmonics:
                    rows.append(
                        {
                            "사람": s.person,
                            "기록": s.name,
                            "주파수 번호": int(s.labels[i]),
                            "실측 주파수": freq,
                            "영역": region,
                            "고조파": h,
                            "휴식": float(np.nanmean(frequency_snr(rest, h * freq, sfreq))),
                            "점멸": float(np.nanmean(frequency_snr(stim, h * freq, sfreq))),
                        }
                    )
    return rows


def person_means(trials: pd.DataFrame) -> pd.DataFrame:
    """시행 → 기록 → 사람 순서로 log2 SNR(휴식, 점멸)을 평균합니다. 기록 수가 다른 사람도 같은 무게가 됩니다."""
    logs = np.log2(trials.set_index(["사람", "기록"])[["휴식", "점멸"]])
    return logs.groupby(level=[0, 1]).mean().groupby(level=0).mean()


def flicker_gain(sessions, channels, sfreq: float, neighbors=SNR_NEIGHBORS, rest=REST_SECONDS, stim=STIM_SECONDS, names=SSVEP_BACK) -> np.ndarray:
    """사람마다 log2(점멸 SNR ÷ 휴식 SNR). 설정을 바꿔 결과가 유지되는지 볼 때 씁니다."""
    pick = channel_index(channels, names)

    def level(session, i, seconds):
        onset, _, freq = session.windows[i]
        return np.log2(np.nanmean(frequency_snr(session.eeg[pick][:, segment(onset, seconds, sfreq)], freq, sfreq, neighbors)))

    values = {}
    for s in sessions:
        values.setdefault(s.person, []).append(np.mean([level(s, i, stim) - level(s, i, rest) for i in np.flatnonzero(s.is_main)]))
    return np.array([np.mean(values[p]) for p in sorted(values)])


def half_rise(curves: np.ndarray, moments: np.ndarray, plateau=(1.0, 4.5)) -> float:
    """평균 곡선이 plateau 구간 평균 높이의 절반을 처음 넘는 시각. 커지지 않았으면 NaN입니다."""
    mean = curves.mean(axis=0)
    level = mean[(moments >= plateau[0]) & (moments <= plateau[1])].mean() / 2
    after = np.flatnonzero((moments >= -0.5) & (mean >= level))
    return float(moments[after[0]]) if len(after) and level > 0 else np.nan


def candidate_frequencies(session) -> np.ndarray:
    """적응 자극에서 잰 주파수로 다섯 후보를 보정합니다. 본 실험의 정답은 쓰지 않습니다.

    적응에 나오지 않은 주파수는 나온 주파수들의 (실측 ÷ 설명서) 비율 중앙값을 곱합니다.
    """
    nominal = np.array(NOMINAL)
    measured, label = session.windows[~session.is_main, 2], session.labels[~session.is_main]
    ratio = np.median(measured / nominal[label])
    return np.array([measured[label == k].mean() if (label == k).any() else ratio * nominal[k] for k in range(len(nominal))])


def reference(freq: float, n: int, sfreq: float, harmonics: int) -> np.ndarray:
    t = np.arange(n) / sfreq
    return np.array([fn(2 * np.pi * h * freq * t) for h in range(1, harmonics + 1) for fn in (np.sin, np.cos)])


def cca(x: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
    """채널 묶음 x와 기준 신호마다의 가장 큰 정준상관."""
    basis = lambda a: np.linalg.qr((a - a.mean(axis=1, keepdims=True)).T)[0]
    q = basis(x)
    return np.array([np.linalg.svd(q.T @ basis(r), compute_uv=False)[0] for r in references])


def filter_bank(x: np.ndarray, sfreq: float, bands: int = 5, first: float = 6.0, high: float = 50.0) -> np.ndarray:
    """m번째 띠는 m×6 Hz~50 Hz. 띠마다 고조파를 함께 담는 M3 설계 [13]이며 6 Hz는 가장 낮은 자극에 맞췄습니다."""
    return np.stack([sosfiltfilt(butter(4, (m * first, high), "bandpass", fs=sfreq, output="sos"), x, axis=-1) for m in range(1, bands + 1)])


def bank_weights(bands: int = 5, a: float = 1.25, b: float = 0.25) -> np.ndarray:
    """w(n) = n^-a + b. a, b는 FBCCA 논문 [13]의 값이며 이 자료로 고르지 않았습니다."""
    return np.arange(1, bands + 1) ** -a + b


def information_rate(accuracy: float, choices: int, seconds: float) -> float:
    """정보 전달률(비트/분). accuracy는 0~1, seconds는 한 번 고르는 데 걸린 시간입니다."""
    p = min(max(accuracy, 0.0), 1.0)
    if p <= 1 / choices:
        return 0.0
    bits = np.log2(choices) + p * np.log2(p)
    if p < 1:
        bits += (1 - p) * np.log2((1 - p) / (choices - 1))
    return float(bits * 60 / seconds)
