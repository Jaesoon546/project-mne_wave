"""시험에서 함께 쓰는 신호와 경로."""

import sys
from pathlib import Path

import mne
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FS = 250.0


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def make_windows():
    """(구간, 채널, 표본) 모양의 잡음, 표준편차 10 μV."""
    return lambda n=200, channels=12, seed=0: np.random.default_rng(seed).normal(0, 10, (n, channels, int(FS)))


@pytest.fixture(scope="session")
def toy_raw():
    """정답을 아는 모의 기록: 채널 16개, 60초, 앞쪽일수록 큰 깜빡임과 그것을 잰 EOG. (기록, 깜빡임 표본 번호)."""
    random = np.random.default_rng(1)
    names = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "C3", "C4", "Cz", "P3", "P4", "P7", "P8", "O1", "Oz", "O2"]
    front = np.array([1, 1, 0.6, 0.6, 0.6, 0.6, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.02, 0.02, 0.02])
    size = int(60 * FS)
    blinks = np.arange(500, size - 500, 900)
    blink = np.zeros(size)
    for b in blinks:
        blink[b - 25 : b + 25] += np.hanning(50)
    brain = random.normal(size=(16, 12)) @ random.laplace(size=(12, size)) * 2
    data = np.vstack([brain + 100 * front[:, None] * blink + random.normal(0, 1, (16, size)), 300 * blink + random.normal(0, 5, size)]) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info([*names, "EOG"], FS, ["eeg"] * 16 + ["eog"]), verbose=False)
    montage = next(n for n in ("colin27_1005", "standard_1005") if n in mne.channels.get_builtin_montages())
    return raw.set_montage(mne.channels.make_standard_montage(montage), on_missing="ignore"), blinks
