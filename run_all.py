"""노트북을 순서대로, 저마다 새 커널에서 실행합니다.

사용법: python run_all.py            (전체)
        python run_all.py 04 05     (고른 번호만)
07번(보고서)은 앞 노트북이 저장한 CSV를 읽으므로 마지막에 실행합니다.
FIF가 없고 내려받을 수도 없으면 05·07번을 뺀 노트북은 건너뛰고 이유를 남깁니다.
진행 기록은 results/run.log에, 노트북별 결과는 results/실행기록.csv에 남습니다.
"""

from __future__ import annotations

import csv
import logging
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

from eeganalysis import config, dataio

NOTEBOOKS = config.ROOT / "notebooks"
NEEDS_FIF = {"00", "01", "02", "03", "04", "06"}
TIMEOUT = 1800  # 셀 하나의 제한 시간(초)
log = logging.getLogger("run_all")


def start_log() -> None:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(config.RESULTS / "run.log", mode="w", encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)
    logging.getLogger("traitlets").setLevel(logging.WARNING)


def write_record(rows) -> None:
    with open(config.RESULTS / "실행기록.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["노트북", "결과", "걸린 시간(초)", "사유"])
        writer.writerows(rows)


def choose(numbers, folder: Path = NOTEBOOKS) -> list[Path]:
    """번호에 맞는 노트북. 없는 번호가 있으면 ValueError입니다."""
    found = {p.name[:2]: p for p in sorted(folder.glob("[0-9]*.ipynb"))}
    unknown = sorted(set(numbers) - set(found))
    if unknown or not found:
        raise ValueError(f"없는 노트북 번호입니다: {', '.join(unknown)} (있는 번호: {', '.join(found)})")
    return [p for number, p in found.items() if not numbers or number in numbers]


def execute(path: Path) -> str:
    """노트북을 실행해 저장합니다. 성공하면 빈 문자열, 실패하면 이유를 돌려주고 멈춘 상태를 results에 따로 남깁니다."""
    book = nbformat.read(path, as_version=4)
    client = NotebookClient(book, timeout=TIMEOUT, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    try:
        client.execute()
    except CellTimeoutError:
        reason = f"셀 하나가 {TIMEOUT}초를 넘었습니다."
    except DeadKernelError:
        reason = "커널이 갑자기 꺼졌습니다. 메모리가 부족했을 수 있습니다."
    except CellExecutionError as error:
        reason = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).strip().splitlines()[-1]  # 색을 나타내는 기호를 지웁니다.
    else:
        nbformat.write(book, path)
        return ""
    nbformat.write(book, config.RESULTS / f"실패_{path.name}")
    return reason


def main(arguments=None) -> int:
    start_log()
    try:
        notebooks = choose(sys.argv[1:] if arguments is None else arguments)
    except ValueError as error:
        log.error("%s", error)
        return 2
    missing = ""
    if any(p.name[:2] in NEEDS_FIF for p in notebooks):
        try:
            dataio.sample_path()
        except dataio.SampleUnavailable as error:
            missing = str(error)
    rows, failed = [], False
    for path in notebooks:
        if missing and path.name[:2] in NEEDS_FIF:
            log.warning("%s: 건너뜀 (%s)", path.name, missing)
            rows.append([path.name, "미실행", "", missing])
        else:
            log.info("%s: 실행 시작", path.name)
            begin = time.time()
            reason = execute(path)
            seconds = f"{time.time() - begin:.1f}"
            failed |= bool(reason)
            rows.append([path.name, "실패" if reason else "성공", seconds, reason])
            log.log(logging.ERROR if reason else logging.INFO, "%s: %s (%s초) %s", path.name, rows[-1][1], seconds, reason)
        write_record(rows)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
