"""신뢰구간, 순열 검정, 다중 비교 보정."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import BLOCK_BOOTSTRAP, BOOTSTRAP, CHANNEL_FLIPS, EOG_SHIFTS, PERMUTATIONS, SEED


def bootstrap_ci(values, statistic=np.mean, repeats: int = BOOTSTRAP, seed: int = SEED, level: float = 0.95):
    """독립인 단위(사람·시행)를 다시 뽑아 구한 백분위 신뢰구간. 첫 축이 단위입니다."""
    values = np.asarray(values, float)
    if len(values) < 2:
        raise ValueError("독립인 값이 두 개 이상 필요합니다.")
    rng = np.random.default_rng(seed)
    results = np.array([statistic(values[rng.integers(0, len(values), len(values))], axis=0) for _ in range(repeats)])
    tail = (1 - level) / 2 * 100
    return tuple(np.percentile(results, [tail, 100 - tail], axis=0))


def sign_flip_p(differences, repeats: int = PERMUTATIONS, seed: int = SEED) -> float:
    """대응 차이의 부호를 무작위로 뒤집는 양측 순열 검정. 차이가 0에 대칭이라는 가설을 검정합니다."""
    d = np.asarray(differences, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(repeats, len(d)))
    null = np.abs(signs @ d)
    return float((1 + (null >= abs(d.sum()) - 1e-12 * np.abs(d).sum()).sum()) / (repeats + 1))


def paired_summary(differences) -> dict:
    """평균 차이, 신뢰구간, 효과 크기(d_z = 평균/표준편차), 두 가지 검정."""
    d = np.asarray(differences, float)
    if not np.isfinite(d).all():
        raise ValueError("결측이 있는 짝은 먼저 빼 주세요.")
    low, high = bootstrap_ci(d)
    return {
        "n": len(d),
        "평균 차이": d.mean(),
        "95% 하한": low,
        "95% 상한": high,
        "d_z": d.mean() / d.std(ddof=1),
        "0보다 큰 비율(%)": 100 * (d > 0).mean(),
        "순열 p": sign_flip_p(d),
        "윌콕슨 p": float(stats.wilcoxon(d).pvalue),
    }


def holm(p_values) -> np.ndarray:
    """Holm 보정 p값. 여러 검정 중 하나라도 잘못 유의하다고 할 확률을 묶어 관리합니다."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(stepped, 1)
    return out


def paired_table(differences: dict) -> pd.DataFrame:
    """비교마다 한 줄씩 정리하고 Holm 보정을 붙입니다."""
    table = pd.DataFrame({name: paired_summary(d) for name, d in differences.items()}).T
    table["n"] = table["n"].astype(int)
    table["Holm p"] = holm(table["순열 p"])
    return table


def shift_null(x, y, repeats: int = EOG_SHIFTS, minimum: int = 1, seed: int = SEED) -> np.ndarray:
    """y를 시간축에서 둥글게 밀어 만든 |상관|의 우연 분포.

    두 신호가 저마다 가진 느린 흐름(자기상관)은 그대로 두고 시간 관계만 끊습니다. x는 (성분, 시간)입니다.
    FFT로 모든 밀기의 상관을 한 번에 구한 뒤 그중 repeats개를 뽑습니다.
    """
    x = np.atleast_2d(x) - np.mean(np.atleast_2d(x), axis=1, keepdims=True)
    y = np.asarray(y, float) - np.mean(y)
    size = len(y)
    spectrum = np.fft.rfft(x, axis=1) * np.conj(np.fft.rfft(y))
    corr = np.fft.irfft(spectrum, n=size, axis=1) / (np.linalg.norm(x, axis=1)[:, None] * np.linalg.norm(y))
    shifts = np.random.default_rng(seed).integers(minimum, size - minimum, repeats)
    return np.abs(corr[:, shifts])


def robust_z(values) -> np.ndarray:
    """중앙값과 MAD로 구한 z값. 이상한 값 자신이 평균과 표준편차를 키우는 문제를 피합니다."""
    v = np.asarray(values, float)
    middle = np.median(v)
    spread = 1.4826 * np.median(np.abs(v - middle))
    if not spread > 0:
        raise ValueError("값의 절반 이상이 같거나 결측이 있어 MAD로 z값을 구할 수 없습니다.")
    return (v - middle) / spread


def evoked_power_p(epochs: np.ndarray, span, repeats: int = CHANNEL_FLIPS, seed: int = SEED) -> np.ndarray:
    """채널마다 평균 반응 파워의 p값. 시행의 부호를 뒤집어 만든 '채널 최댓값' 분포와 비교해 다중 비교를 보정합니다."""
    rng = np.random.default_rng(seed)
    part = epochs[..., span]
    signs = rng.choice([-1.0, 1.0], (repeats, len(part)))
    null = ((signs @ part.reshape(len(part), -1) / len(part)).reshape(repeats, *part.shape[1:]) ** 2).mean(-1).max(axis=1)
    observed = (epochs.mean(axis=0)[:, span] ** 2).mean(-1)
    return (1 + (null[:, None] >= observed).sum(axis=0)) / (repeats + 1)


def block_draws(n: int, repeats: int, block: int = 10, seed: int = SEED):
    """이웃한 값이 비슷한 시계열용 부트스트랩. 이어진 block개씩 뽑은 번호를 repeats번 내놓습니다."""
    if not 1 <= block <= n:
        raise ValueError(f"묶음 길이({block})는 1 이상, 자료 수({n}) 이하여야 합니다.")
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    for _ in range(repeats):
        yield np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, int(np.ceil(n / block)))])[:n]


def block_ci(metric, truth, *scores, repeats: int = BLOCK_BOOTSTRAP) -> np.ndarray:
    """metric(정답, 점수...)의 95% 신뢰구간. 정답이 한 종류만 뽑힌 경우는 지표를 구할 수 없어 뺍니다."""
    draws = (d for d in block_draws(len(truth), repeats) if 0 < truth[d].sum() < len(d))
    return np.percentile([metric(truth[d], *(s[d] for s in scores)) for d in draws], [2.5, 97.5])
