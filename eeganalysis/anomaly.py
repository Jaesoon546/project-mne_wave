"""이상 구간 탐지: 구간 특징, 비교 모델, 모의 잡음."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from .config import N_TREES, SEED, SUBSAMPLE
from .signals import band_power, psd

FEATURES = ["폭 평균", "폭 최대", "표준편차", "첨도", "느린 파워", "빠른 파워"]


def to_windows(x: np.ndarray, sfreq: float, seconds: float) -> np.ndarray:
    """(채널, 시간)을 겹치지 않는 (구간, 채널, 표본)으로 자릅니다. 끝에 남는 조각은 버립니다."""
    size = int(round(seconds * sfreq))
    count = x.shape[1] // size
    if count < 2:
        raise ValueError("구간이 두 개 이상 나오도록 길이를 정해 주세요.")
    return x[:, : count * size].reshape(len(x), count, size).transpose(1, 0, 2)


def windows_with_events(samples, n_samples: int, sfreq: float, seconds: float) -> np.ndarray:
    """to_windows와 같은 구간마다, samples(표본 번호) 가운데 하나라도 들어 있으면 True."""
    size = int(round(seconds * sfreq))
    label = np.zeros(n_samples // size, bool)
    index = np.asarray(samples, int) // size
    label[index[(index >= 0) & (index < len(label))]] = True
    return label


def features(windows: np.ndarray, sfreq: float) -> pd.DataFrame:
    """구간마다 특징 여섯 개(채널 평균, '폭 최대'만 채널 최댓값). 입력 단위는 μV입니다."""
    if not np.isfinite(windows).all():
        raise ValueError("결측이나 무한대가 든 구간이 있습니다. 특징을 계산하기 전에 빼 주세요.")
    seconds = windows.shape[-1] / sfreq
    width = np.ptp(windows, axis=-1)
    flat = windows.std(axis=-1) < 1e-6
    if flat.all(axis=1).any():
        raise ValueError("모든 채널이 평탄한 구간이 있습니다. 특징을 계산하기 전에 따로 표시해 주세요.")
    freqs, power = psd(windows, sfreq, seconds)

    def mean(values):
        return np.nanmean(np.where(flat, np.nan, values), axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame(
            {
                "폭 평균": width.mean(axis=1),
                "폭 최대": width.max(axis=1),
                "표준편차": windows.std(axis=-1).mean(axis=1),
                "첨도": mean(kurtosis(np.where(flat[..., None], np.nan, windows), axis=-1)),
                "느린 파워": mean(np.log10(band_power(freqs, power, (1, 4)))),
                "빠른 파워": mean(np.log10(band_power(freqs, power, (30, 58)))),
            },
            index=pd.Index(np.arange(len(windows)) * seconds, name="시작(초)"),
        )


class ChannelBaseline:
    """채널마다 자기 평소(중앙값·MAD)와 비교한 특징. 한두 채널만의 고장을 평균에 묻히지 않게 합니다."""

    def __init__(self, windows: np.ndarray, sfreq: float):
        self.sfreq = sfreq
        logs = self._logs(windows)
        self.middle = np.median(logs, axis=0)
        self.spread = 1.4826 * np.median(np.abs(logs - self.middle), axis=0)

    def _logs(self, windows):
        """(구간, 채널, 2) = log 전압 폭, log 빠른 파워. 평탄한 채널도 셀 수 있게 아주 작은 값을 더합니다."""
        freqs, power = psd(windows, self.sfreq, windows.shape[-1] / self.sfreq)
        return np.stack([np.log(np.ptp(windows, axis=-1) + 1e-3), np.log(band_power(freqs, power, (30, 58)) + 1e-6)], axis=-1)

    def features(self, windows: np.ndarray) -> pd.DataFrame:
        z = (self._logs(windows) - self.middle) / self.spread
        return pd.DataFrame(
            {
                "폭 z 최대": z[..., 0].max(axis=1),
                "폭 z 최소": z[..., 0].min(axis=1),
                "빠른 파워 z 최대": z[..., 1].max(axis=1),
                "튄 채널 수": (np.abs(z[..., 0]) > 4).sum(axis=1),
            }
        )


def forest(train, seed: int = SEED, trees: int = N_TREES) -> IsolationForest:
    return IsolationForest(n_estimators=trees, max_samples=min(SUBSAMPLE, len(train)), random_state=seed).fit(np.asarray(train))


def forest_score(model: IsolationForest, x) -> np.ndarray:
    """논문 [10]의 점수 s. 1에 가까울수록 평소와 다릅니다."""
    return -model.score_samples(np.asarray(x))


def robust_scale(train, x) -> np.ndarray:
    train, x = np.asarray(train, float), np.asarray(x, float)
    middle = np.median(train, axis=0)
    return (x - middle) / (1.4826 * np.median(np.abs(train - middle), axis=0))


def compare_scores(train: pd.DataFrame, x: pd.DataFrame, seed: int = SEED) -> dict[str, np.ndarray]:
    """같은 특징으로 구한 여러 방법의 이상 점수(클수록 이상). 모두 train에서만 배웁니다."""
    a, b = robust_scale(train, train), robust_scale(train, x)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(a)
    covariance = MinCovDet(random_state=seed).fit(a)
    return {
        "Isolation Forest": forest_score(forest(train, seed), x),
        "전압 폭 최대 하나": x["폭 최대"].to_numpy(),
        "가장 튀는 특징의 z": np.abs(b).max(axis=1),
        "LOF (이웃 20)": -lof.score_samples(b),
        "마할라노비스 (강건)": covariance.mahalanobis(b),
    }


# ---------- 정답을 아는 모의 잡음 ----------
def muscle(shape, sfreq: float, rng) -> np.ndarray:
    """20~80 Hz 잡음에 볼록한 창을 씌운 근육 모양 신호. 채널마다 독립이고 실효값이 1입니다."""
    size = shape[-1]
    freq = np.fft.rfftfreq(size, 1 / sfreq)
    spectrum = np.where((freq >= 20) & (freq <= 80), 1.0, 0.0) * np.exp(1j * rng.uniform(0, 2 * np.pi, (*shape[:-1], len(freq))))
    burst = np.fft.irfft(spectrum, n=size) * np.hanning(size)
    return burst / burst.std(axis=-1, keepdims=True)


def electrode_pop(size: int, sfreq: float, rng) -> np.ndarray:
    """전극이 순간적으로 떨어진 듯 튀었다가 0.2초쯤에 걸쳐 돌아오는 신호. 최댓값이 1입니다."""
    start = rng.integers(int(0.1 * size), int(0.6 * size))
    t = np.arange(size) - start
    return np.where(t >= 0, np.exp(-t / (0.2 * sfreq)), 0.0) * rng.choice([-1, 1])
