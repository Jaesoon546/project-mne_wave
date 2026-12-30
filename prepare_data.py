"""PhysioNet 원본에서 분석에 필요한 부분만 뽑아 data/에 저장합니다.

data/ssvep_48sessions.npz와 data/eyes_open_closed.npz가 이미 들어 있으므로 보통은 실행하지 않아도 됩니다.
원본(약 3GB)은 PhysioNet의 공식 S3 저장소에서 내려받고, 배포처의 SHA-256과 맞는지 확인합니다.

실행: python prepare_data.py [원본을 저장할 폴더]
"""

from __future__ import annotations

import hashlib
import re
import sys
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mne
import numpy as np
import wfdb
from scipy.signal import welch

from eeganalysis.config import BANDS, DATA

MIRROR = "https://physionet-open.s3.amazonaws.com"
SUMS = "https://physionet.org/files/{}/1.0.0/SHA256SUMS.txt"
SSVEP_CHANNELS = ["O1", "Oz", "O2", "Pz", "P7", "P8", "Fz"]


def checksums(database: str) -> dict[str, str]:
    with urllib.request.urlopen(SUMS.format(database)) as page:
        pairs = (line.split(maxsplit=1) for line in page.read().decode().splitlines() if line.strip())
        return {name.strip(): digest for digest, name in pairs}


def fetch(database: str, name: str, digest: str, folder: Path) -> Path:
    path = folder / Path(name).name
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(f"{MIRROR}/{database}/1.0.0/{name}", part)
        part.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name}: 배포처의 SHA-256과 다릅니다. 파일을 지우고 다시 실행해 주세요.")
    return path


def fetch_all(database: str, pattern: str, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {n: d for n, d in checksums(database).items() if re.fullmatch(pattern, n)}
    print(f"{database}: 파일 {len(wanted)}개 확인·다운로드")
    with ThreadPoolExecutor(8) as pool:
        return sorted(pool.map(lambda item: fetch(database, *item, folder), wanted.items()))


def ssvep_record(header: Path):
    """고장 난 채널의 배율이 Inf라 wfdb가 못 읽는 기록이 있어, 필요한 채널만 직접 읽습니다.

    값은 원본 정수 그대로이고, gain으로 나누면 μV입니다(직류 성분은 분석에서 뺍니다).
    """
    lines = header.read_text().splitlines()
    _, n_channels, sfreq, n_samples = lines[0].split()[:4]
    raw = np.fromfile(header.with_suffix(".dat"), dtype="<i2").reshape(int(n_samples), int(n_channels))
    labels = [line.split()[-1] for line in lines[1 : 1 + int(n_channels)]]
    index = [labels.index(name) for name in SSVEP_CHANNELS]
    gains = [float(re.search(r"([\d.]+)\((-?\d+)\)/uV", lines[1 + i]).group(1)) for i in index]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        marks = wfdb.rdann(str(header.with_suffix("")), "win")
    starts = [(s, float(f)) for s, k, f in zip(marks.sample, marks.symbol, marks.aux_note) if k == "("]
    stops = [s for s, k in zip(marks.sample, marks.symbol) if k == ")"]
    windows = np.array([(a, b, f) for (a, f), b in zip(starts, stops, strict=True)])
    return raw[:, index].T, np.array(gains), windows, float(sfreq)


def prepare_ssvep(folder: Path) -> None:
    files = fetch_all("mssvepdb", r"dataset1/S\d{3}[a-e]\.(dat|hea|win)", folder)
    out = {"channels": np.array(SSVEP_CHANNELS)}
    names = []
    for header in (f for f in files if f.suffix == ".hea"):
        name = header.stem
        out[f"{name}_raw"], out[f"{name}_gain"], out[f"{name}_windows"], out["sfreq"] = ssvep_record(header)
        names.append(name)
    np.savez_compressed(DATA / "ssvep_48sessions.npz", records=np.array(names), **out)
    print("SSVEP 기록", len(names))


def eyes_record(path: Path):
    """평균 재참조 뒤 4초 Welch PSD, 겹치지 않는 2초 구간의 대역 파워와 전압 폭을 구합니다."""
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    sfreq, x = raw.info["sfreq"], raw.get_data() * 1e6
    names = [n.strip(".") for n in raw.ch_names]
    averaged = x - x.mean(axis=0)
    ears = x - x[[names.index("T9"), names.index("T10")]].mean(axis=0)
    psd = {}
    for key, signal in (("average", averaged), ("ears", ears)):
        freqs, power = welch(signal, sfreq, nperseg=int(4 * sfreq))
        keep = (freqs >= 1) & (freqs <= 45)
        psd[key] = power[:, keep].astype(np.float32)
    _, robust = welch(averaged, sfreq, nperseg=int(4 * sfreq), average="median")
    psd["median"] = robust[:, keep].astype(np.float32)
    size = int(2 * sfreq)
    count = 30  # 모든 기록이 60초 이상이므로 앞 60초만 씁니다.
    epochs = averaged[:, : count * size].reshape(len(x), count, size).transpose(1, 0, 2)
    f2, p2 = welch(epochs, sfreq, nperseg=size)
    band = np.stack([p2[..., (f2 >= a) & (f2 < b)].sum(-1) * (f2[1] - f2[0]) for a, b in BANDS.values()], -1)
    smooth = mne.filter.filter_data(averaged, sfreq, 1, 45, verbose=False)[:, : count * size]  # 느린 흔들림을 뺀 전압 폭
    width = np.ptp(smooth.reshape(len(x), count, size), axis=-1).T
    return names, sfreq, freqs[keep], psd, band.astype(np.float32), width.astype(np.float32)


def prepare_eyes(folder: Path) -> None:
    files = fetch_all("eegmmidb", r"S\d{3}/S\d{3}R0[12]\.edf", folder)
    people = sorted({f.name[:4] for f in files})
    results = [[eyes_record(folder / f"{p}R{r}.edf") for r in ("01", "02")] for p in people]
    names, sfreq, freqs = results[0][0][:3]
    if any(r[0] != names or r[1] != sfreq for pair in results for r in pair):
        raise ValueError("채널이나 표본화 주파수가 다른 기록이 있습니다.")
    stack = lambda pick: np.stack([[pick(r) for r in pair] for pair in results])
    np.savez_compressed(
        DATA / "eyes_open_closed.npz",
        people=np.array(people),
        states=np.array(["눈 뜸", "눈 감음"]),
        channels=np.array(names),
        sfreq=sfreq,
        freqs=freqs,
        bands=np.array(list(BANDS)),
        psd=stack(lambda r: r[3]["average"]),
        psd_ears=stack(lambda r: r[3]["ears"]),
        psd_median=stack(lambda r: r[3]["median"]),
        epoch_band=stack(lambda r: r[4]),
        epoch_width=stack(lambda r: r[5]),
    )
    print("눈 뜸/감음", len(people), "명")


if __name__ == "__main__":
    store = Path(sys.argv[1] if len(sys.argv) > 1 else DATA / "원본")
    DATA.mkdir(exist_ok=True)
    prepare_eyes(store / "eegmmidb")
    prepare_ssvep(store / "mssvepdb")
