"""전처리, ICA, 스펙트럼, SNR 계산. 필터·ICA·FFT는 MNE와 SciPy를 씁니다."""

from __future__ import annotations

import inspect
import warnings

import mne
import numpy as np
from scipy.signal import welch

from . import config


# ---------- 전처리 ----------
def filtered(raw, band, picks=("eeg", "eog")):
    """불량 채널을 빼고 평균 재참조한 뒤 거른 사본. 원본은 바뀌지 않습니다."""
    out = raw.copy().pick(list(picks), exclude="bads")
    out.set_eeg_reference("average", projection=False, verbose=False)
    return out.filter(*band, picks="all", verbose=False)


def cleaned_sample(raw, band=config.WIDE_BAND, remove: bool = True):
    """01번이 저장한 ICA로 눈·심장 성분을 뺀 신호. remove=False이면 필터와 재참조만 합니다."""
    path = config.RESULTS / "sample-ica.fif"
    if not path.exists():
        raise FileNotFoundError("results/sample-ica.fif가 없습니다. 01번 노트북을 먼저 실행해 주세요.")
    out = filtered(raw, band)
    return mne.preprocessing.read_ica(path, verbose=False).apply(out, verbose=False) if remove else out


def region(raw, count: int = 8, back: bool = True) -> list[str]:
    """머리 좌표에서 가장 뒤쪽(또는 앞쪽) 채널 이름."""
    eeg = raw.copy().pick("eeg", exclude="bads")
    position = eeg.get_montage().get_positions()["ch_pos"]
    return sorted(eeg.ch_names, key=lambda n: position[n][1], reverse=not back)[:count]


def left_right(raw, names, midline: float = 0.015):
    """머리 좌표의 좌우로 나눈 채널 이름. 가운데 1.5 cm 안쪽은 뺍니다."""
    position = raw.get_montage().get_positions()["ch_pos"]
    return ([n for n in names if position[n][0] < -midline], [n for n in names if position[n][0] > midline])


def blink_samples(raw) -> np.ndarray:
    """EOG 봉우리의 배열 번호."""
    return mne.preprocessing.find_eog_events(raw, verbose=False)[:, 0] - raw.first_samp


# ---------- ICA ----------
def fit_ica(filtered_raw, seed: int = config.ICA_SEED, method: str = "fastica", fun: str = "logcosh", decim: int = 3):
    """평균 재참조로 줄어든 랭크에 맞춰 성분 수를 정한 ICA."""
    rank = mne.compute_rank(filtered_raw, rank="info", verbose=False)["eeg"]
    rank = min(rank, len(mne.pick_types(filtered_raw.info, eeg=True)) - 1)  # 평균 재참조가 차원 하나를 없앱니다.
    options = {"fun": fun} if method == "fastica" else {"extended": True} if method == "infomax" else {}
    # MNE 1.13부터 난수 인자의 이름이 rng로 바뀌었습니다.
    seed_name = "rng" if "rng" in inspect.signature(mne.preprocessing.ICA.__init__).parameters else "random_state"
    ica = mne.preprocessing.ICA(rank, method=method, max_iter=1000, fit_params=options, **{seed_name: seed})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(filtered_raw, picks="eeg", decim=decim, verbose=False)
    ica.converged = not any("converge" in str(w.message).lower() for w in caught)
    return ica


def abs_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """행끼리의 |상관| (x의 행 수, y의 행 수)."""

    def unit(a):
        a = np.atleast_2d(np.asarray(a, float))
        a = a - a.mean(axis=1, keepdims=True)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    return np.abs(unit(x) @ unit(y).T)


def blink_average(raw, blinks, picks, half: float = 0.4) -> np.ndarray:
    """깜빡임에 맞춘 평균 파형(채널, 시간) μV. 시작 0.1초를 기준선으로 뺍니다."""
    n = int(half * raw.info["sfreq"])
    x = raw.get_data(picks=picks) * 1e6
    cut = np.stack([x[:, b - n : b + n + 1] for b in blinks if b - n >= 0 and b + n < x.shape[1]])
    mean = cut.mean(axis=0)
    return mean - mean[:, : int(0.1 * raw.info["sfreq"])].mean(axis=1, keepdims=True)


def heart_samples(raw_with_mag) -> np.ndarray:
    """심전도 전극이 없을 때, 자기 센서(MEG)로 만든 심전도에서 박동 시점의 배열 번호를 찾습니다."""
    events = mne.preprocessing.find_ecg_events(raw_with_mag, verbose=False)[0]
    return events[:, 0] - raw_with_mag.first_samp


def locked_width(x: np.ndarray, samples, sfreq: float, half: float = 0.3, avoid=None) -> np.ndarray:
    """samples에 맞춰 평균한 파형의 폭(채널마다). avoid가 True인 시점의 사건은 뺍니다."""
    n = int(half * sfreq)
    kept = [s for s in samples if s - n >= 0 and s + n < x.shape[1] and (avoid is None or not avoid[s])]
    return np.ptp(np.mean([x[:, s - n : s + n] for s in kept], axis=0), axis=1)


def blink_mask(n_samples: int, blinks, sfreq: float, half: float = 0.5) -> np.ndarray:
    """깜빡임 앞뒤 half초가 True인 배열."""
    mask = np.zeros(n_samples, bool)
    for b in blinks:
        mask[max(0, int(b - half * sfreq)) : int(b + half * sfreq) + 1] = True
    return mask


# ---------- 스펙트럼 ----------
def psd(x, sfreq: float, seconds: float = config.WELCH_SECONDS, average: str = "mean"):
    """주기형 Hann 창, 절반 겹침, 구간 평균 제거. 입력이 μV이면 출력은 μV²/Hz입니다."""
    size = int(round(seconds * sfreq))
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("신호에 결측이나 무한대가 있습니다. 해당 구간을 먼저 빼 주세요.")
    if x.shape[-1] < size:
        raise ValueError(f"신호({x.shape[-1]}표본)가 Welch 구간({size}표본)보다 짧습니다.")
    return welch(x, sfreq, nperseg=size, average=average)


def band_power(freqs, power, band) -> np.ndarray:
    """[하한, 상한) Hz의 PSD 넓이(μV²)."""
    mask = (freqs >= band[0]) & (freqs < band[1])
    if not mask.any():
        raise ValueError(f"{band} Hz 안에 주파수 칸이 없습니다.")
    return power[..., mask].sum(axis=-1) * (freqs[1] - freqs[0])


def aperiodic_fit(freqs, power, span=config.APERIODIC_RANGE, rounds: int = 3):
    """1/f 배경 log10 P = 절편 - 지수·log10 f 를 봉우리에 덜 끌리게 맞춥니다.

    먼저 모든 칸에 직선을 맞추고, 직선보다 위로 튀어나온 칸(잔차가 상위 1/3)을 빼고 다시 맞추기를 되풀이합니다.
    specparam [5]의 '봉우리를 뺀 뒤 배경을 맞춘다'는 생각을 간단히 만든 것입니다. (절편, 지수, R²)를 돌려줍니다.
    """
    use = (freqs >= span[0]) & (freqs <= span[1])
    x, y = np.log10(freqs[use]), np.log10(power[use])
    keep = np.ones(len(x), bool)
    for _ in range(rounds):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residual = y - (slope * x + intercept)
        keep = residual <= np.quantile(residual, 2 / 3)
    slope, intercept = np.polyfit(x[keep], y[keep], 1)
    offset = np.median((y - slope * x)[keep])
    fitted = slope * x + offset
    r2 = 1 - ((y - fitted)[keep] ** 2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum()
    return float(offset), float(-slope), float(r2)


def above_background(freqs, power, span=config.APERIODIC_RANGE):
    """배경보다 몇 dB 높은지."""
    offset, exponent, _ = aperiodic_fit(freqs, power, span)
    with np.errstate(divide="ignore"):
        return 10 * (np.log10(power) - (offset - exponent * np.log10(freqs)))


def spectral_peaks(freqs, power, band=(6, 14), minimum: float = 3.0):
    """배경보다 minimum dB 넘게 솟은 국소 봉우리 [(주파수, dB), ...]. 높은 순서입니다.

    잔물결을 봉우리로 세지 않도록 양옆 1 Hz 안에서 가장 높은 칸만 셉니다.
    """
    height = above_background(freqs, power)
    reach = max(1, int(round(1.0 / (freqs[1] - freqs[0]))))
    found = []
    for i in np.flatnonzero((freqs >= band[0]) & (freqs <= band[1])):
        around = height[max(0, i - reach) : i + reach + 1]
        if height[i] >= minimum and height[i] == around.max() and height[i] > around.min():
            found.append((float(freqs[i]), float(height[i])))
    return sorted(found, key=lambda peak: -peak[1])


def alpha_peak(freqs, power, band=(7, 14)):
    """band 안의 가장 높은 봉우리 (주파수, dB). 배경보다 높은 봉우리가 없으면 NaN입니다."""
    found = spectral_peaks(freqs, power, band, minimum=0.0)
    return found[0] if found else (np.nan, np.nan)


# ---------- 시간에 따른 변화 ----------
def sliding_log_power(x: np.ndarray, sfreq: float, band, seconds: float = 2.0, step: float = 1.0):
    """(창 가운데 시각, log10 대역 파워의 채널 평균). seconds 길이의 창을 step초씩 옮깁니다. 파워는 임의 단위입니다."""
    size, hop = int(seconds * sfreq), int(step * sfreq)
    if x.shape[-1] < size:
        raise ValueError(f"신호({x.shape[-1]}표본)가 창({size}표본)보다 짧습니다.")
    starts = np.arange(0, x.shape[-1] - size + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=-1)[:, starts]
    frames = (frames - frames.mean(-1, keepdims=True)) * np.hanning(size + 1)[:-1]
    freq = np.fft.rfftfreq(size, 1 / sfreq)
    use = (freq >= band[0]) & (freq < band[1])
    waves = np.exp(-2j * np.pi * np.outer(np.arange(size), freq[use]) / sfreq)
    return (starts + size / 2) / sfreq, np.log10((np.abs(frames @ waves) ** 2).sum(-1).mean(0))


def phase_surrogate(x: np.ndarray, rng) -> np.ndarray:
    """채널 사이의 관계와 스펙트럼은 지키고 위상만 무작위로 바꾼 신호(모든 채널에 같은 위상을 더함)."""
    spectrum = np.fft.rfft(x, axis=-1)
    turn = np.exp(1j * rng.uniform(0, 2 * np.pi, spectrum.shape[-1]))
    turn[0] = 1
    return np.fft.irfft(spectrum * turn, n=x.shape[-1], axis=-1)


# ---------- 평균 반응의 신뢰도 ----------
def cut_epochs(x: np.ndarray, onsets, sfreq: float, window=config.EPOCH, baseline: bool = True):
    """(시행, 채널, 시간)과 시각(초). 자극 전 평균을 기준선으로 뺍니다. 기록 밖으로 나가는 시행은 오류입니다."""
    first, last = (int(round(w * sfreq)) for w in window)
    onsets = np.asarray(onsets)
    if onsets.min() + first < 0 or onsets.max() + last >= x.shape[1]:
        raise ValueError("기록 밖으로 나가는 시행이 있습니다.")
    epochs = np.stack([x[:, o + first : o + last + 1] for o in onsets])
    times = np.arange(first, last + 1) / sfreq
    if baseline:
        epochs = epochs - epochs[..., times <= 0].mean(axis=-1, keepdims=True)
    return epochs, times


def evoked_snr(epochs: np.ndarray, span, noise: str = "alternate") -> float:
    """평균 반응의 파워 ÷ 평균에 남은 잡음의 파워. epochs는 (시행, 시간) 또는 (시행, 채널, 시간)입니다.

    noise="alternate": 부호를 번갈아 붙인 평균의 파워 [7]. 시행 순서에 따라 값이 흔들립니다.
    noise="variance": 시행 간 분산 ÷ N. 위 잡음의 기댓값과 같고 시행 순서에 영향을 받지 않습니다.
    """
    if noise == "variance":
        if len(epochs) < 2:
            raise ValueError("시행이 두 번 이상 필요합니다.")
        rest = epochs[..., span].var(axis=0, ddof=1).mean() / len(epochs)
        return float((epochs.mean(axis=0)[..., span] ** 2).mean() / rest)
    even = len(epochs) // 2 * 2
    if even < 2:
        raise ValueError("시행이 두 번 이상 필요합니다.")
    sign = np.where(np.arange(even) % 2 == 0, 1.0, -1.0).reshape(-1, *[1] * (epochs.ndim - 1))
    rest = ((epochs[:even] * sign).mean(axis=0)[..., span] ** 2).mean()
    return float((epochs[:even].mean(axis=0)[..., span] ** 2).mean() / rest)
