"""첨부 자료의 모양과 파일 오류 처리."""

import numpy as np
import pytest
from scipy import stats as sps

from eeganalysis import dataio, signals


def test_eyes_data_shape_and_montage():
    eyes = dataio.load_eyes()
    assert eyes["psd"].shape[:3] == (109, 2, 64) and np.isfinite(eyes["psd"]).all() and (eyes["psd"] > 0).all()
    assert len(dataio.eyes_info(eyes["channels"]).ch_names) == 64
    direct = signals.band_power(eyes["freqs"], eyes["psd"], (8, 13))
    from_epochs = eyes["epoch_band"][..., 2].mean(axis=2)
    assert sps.spearmanr(direct.ravel(), from_epochs.ravel())[0] > 0.98  # 따로 저장한 두 값이 같은 순서


def test_missing_files_are_explained(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        dataio.load_eyes(tmp_path / "none.npz")
    monkeypatch.setenv("EEG_SAMPLE_FIF", str(tmp_path / "none.fif"))
    with pytest.raises(dataio.SampleUnavailable, match="none.fif"):
        dataio.sample_path()


def test_corrupted_download_is_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("EEG_SAMPLE_FIF", raising=False)
    monkeypatch.setattr(dataio, "DATA", tmp_path)
    monkeypatch.setattr(dataio.mne.datasets.sample, "data_path", lambda **_: tmp_path)
    monkeypatch.setattr(dataio.urllib.request, "urlretrieve", lambda url, path: path.write_bytes(b"broken"))
    with pytest.raises(dataio.SampleUnavailable, match="SHA-256"):
        dataio.sample_path()
    assert list(tmp_path.iterdir()) == []


def test_unknown_channel_is_named():
    assert dataio.channel_index(["O1", "Oz"], ["Oz"]) == [1]
    with pytest.raises(ValueError, match="O9"):
        dataio.channel_index(["O1", "Oz"], ["Oz", "O9"])


def test_adaptation_needs_a_long_gap():
    windows = np.array([[0, 100, 10], [200, 300, 10], [6000, 6100, 10.0]])
    assert dataio.split_adaptation(windows, 100.0).tolist() == [False, False, True]
    with pytest.raises(ValueError):
        dataio.split_adaptation(windows[:2], 100.0)
