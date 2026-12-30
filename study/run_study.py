"""개인공부 노트북을 저마다 새 커널에서 실행합니다.

사용법: python study/run_study.py            (전체, 리눅스에서 약 5분)
        python study/run_study.py S05 S09    (고른 번호만)
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from run_all import execute  # noqa: E402


def main(chosen: list[str]) -> int:
    notebooks = [p for p in sorted(HERE.glob("S*.ipynb")) if not chosen or p.name[:3] in chosen]
    if not notebooks:
        print("실행할 노트북이 없습니다. 예: python study/run_study.py S05")
        return 2
    failed = False
    for path in notebooks:
        reason = execute(path)
        failed |= bool(reason)
        print(f"{path.name}: {'실패: ' + reason if reason else '성공'}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
