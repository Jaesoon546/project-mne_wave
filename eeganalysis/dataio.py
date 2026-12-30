"""세 공개 자료 읽기."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np

from .config import DATA, NOMINAL

SAMPLE_URL = "https://s3.amazonaws.com/openneuro.org/ds000248/sub-01/meg/sub-01_task-audiovisual_run-01_meg.fif"
SAMPLE_SHA256 = "d92a44c6e6e62503ec75e9e07e70e9b650cf444bc0f0e8ff37e2bed162548966"
EVENT_ID = {"왼쪽 소리": 1, "오른쪽 소리": 2, "왼쪽 시야": 3, "오른쪽 시야": 4}


class SampleUnavailable(RuntimeError):
    """MNE sample FIF가 없고 내려받을 수도 없을 때 납니다."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def channel_index(channels, wanted) -> list[int]:
    """채널 이름의 번호. 없는 이름이 있으면 무엇이 없는지 알려 줍니다."""
    channels = [str(c) for c in channels]
    absent = [name for name in wanted if name not in channels]
    if absent:
        raise ValueError(f"자료에 없는 채널입니다: {', '.join(absent)} (있는 채널: {', '.join(channels)})")
    return [channels.index(name) for name in wanted]


def open_npz(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} 파일이 없습니다. 압축을 다시 풀거나 prepare_data.py로 만들어 주세요.")
    return np.load(path)


def sample_path() -> Path:
    """FIF 위치. 환경변수 EEG_SAMPLE_FIF → data 폴더 → MNE 기본 폴더 순서로 찾고, 없으면 내려받습니다."""
    custom = os.environ.get("EEG_SAMPLE_FIF")
    if custom:
        if not Path(custom).exists():
            raise SampleUnavailable(f"EEG_SAMPLE_FIF에 적은 파일이 없습니다: {custom}")
        return Path(custom)
    target = DATA / "sample_audvis_meg.fif"
    official = Path(mne.datasets.sample.data_path(download=False, verbose=False)) / "MEG/sample/sample_audvis_raw.fif"
    for path in (target, official):
        if path.is_file():
            return path
    print("뇌파 파일을 내려받습니다(약 128MB, 처음 한 번만).")
    part = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(SAMPLE_URL, part)
    except OSError as error:
        raise SampleUnavailable(
            "FIF 파일을 내려받지 못했습니다. 인터넷 연결을 확인하거나 환경변수 EEG_SAMPLE_FIF에 파일 경로를 적어 주세요."
        ) from error
    if file_sha256(part) != SAMPLE_SHA256:
        part.unlink()
        raise SampleUnavailable("내려받은 파일이 원본과 다릅니다(SHA-256 불일치). 다시 실행해 주세요.")
    part.rename(target)
    return target


def load_sample(kinds=("eeg", "eog", "stim")) -> mne.io.BaseRaw:
    """MNE sample(한 사람, 약 4분 38초, 600.6 Hz). 불량 표시된 채널도 남겨 둡니다."""
    raw = mne.io.read_raw_fif(sample_path(), preload=False, verbose=False)
    raw.del_proj()
    return raw.pick(list(kinds), exclude=[]).load_data(verbose=False)


@dataclass
class Session:
    """SSVEP 기록 하나. eeg는 μV이고 windows는 (시작 표본, 끝 표본, 실측 주파수)입니다."""

    name: str
    person: str
    eeg: np.ndarray
    windows: np.ndarray
    is_main: np.ndarray

    @property
    def labels(self) -> np.ndarray:
        """실측 주파수에 가장 가까운 설명서 주파수의 번호."""
        return np.abs(self.windows[:, 2:3] - np.array(NOMINAL)).argmin(axis=1)


def split_adaptation(windows: np.ndarray, sfreq: float) -> np.ndarray:
    """적응 자극이면 False, 본 실험이면 True. 처음 나타나는 20초 넘는 휴식이 둘을 나눕니다."""
    gaps = (windows[1:, 0] - windows[:-1, 1]) / sfreq
    long = np.flatnonzero(gaps > 20)
    if not len(long):
        raise ValueError("적응과 본 실험을 나누는 긴 휴식을 찾지 못했습니다.")
    return np.arange(len(windows)) > long[0]


def load_ssvep(path: Path | None = None):
    """(기록 48개, 채널 이름, 표본화 주파수)."""
    store = open_npz(path or DATA / "ssvep_48sessions.npz")
    sfreq = float(store["sfreq"])
    sessions = []
    for name in map(str, store["records"]):
        windows = store[f"{name}_windows"]
        eeg = store[f"{name}_raw"] / store[f"{name}_gain"][:, None]
        sessions.append(Session(name, name[:4], eeg, windows, split_adaptation(windows, sfreq)))
    return sessions, [str(c) for c in store["channels"]], sfreq


def load_eyes(path: Path | None = None) -> dict:
    """109명의 눈 뜸/눈 감음 요약. psd 모양은 (사람, 상태, 채널, 주파수)이고 단위는 μV²/Hz입니다."""
    store = open_npz(path or DATA / "eyes_open_closed.npz")
    return {key: store[key] for key in store.files}


def eyes_info(channels) -> mne.Info:
    """두피 지도를 그릴 표준 10-05 위치. 실제 측정 위치가 아니라 이름에 맞춘 표준 위치입니다."""
    name = next(n for n in ("colin27_1005", "standard_1005") if n in mne.channels.get_builtin_montages())  # MNE 1.13에서 이름이 바뀜
    montage = mne.channels.make_standard_montage(name)
    by_lower = {name.lower(): name for name in montage.ch_names}
    info = mne.create_info([by_lower[str(c).lower()] for c in channels], 160.0, "eeg")
    return info.set_montage(montage)
