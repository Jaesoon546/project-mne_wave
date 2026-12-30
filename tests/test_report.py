"""보고서 틀, 인용, PDF 만들기."""

import json
import re

import numpy as np
import pytest

from eeganalysis import config, report
from eeganalysis.references import REFERENCES


def test_report_number_and_p_text():
    assert report.number(-1.25, 1) == "−1.2" and report.number(-0.001, 1) == "0.0" and report.number(np.nan, 1) == "-"
    assert report.p_text(1 / 5001, 5000) == "p ≤ 0.0002" and report.p_text(0.0052, 5000) == "p = 0.0052"


def test_report_numbers_captions_and_escapes_html():
    r = report.Report("제목", "머리말", "이름", "2026. 1. 2.")
    r.h1("1. 장")
    r.table("표", ["a"], [["1 < 2 **굵게**"]])
    r.table("표", ["a"], [["x"]])
    text = r.html({1: 7})
    assert "&lt;표 2&gt;" in text and "1 &lt; 2 <b>굵게</b>" in text and "1. 장<i></i>7" in text and "2026년 1월 2일" in text
    with pytest.raises(ValueError):
        r.references({1: "본문에서 인용하지 않은 문헌"})


def test_every_citation_exists():
    """노트북 설명 글과 설정 파일 주석의 [번호]가 모두 참고문헌에 있습니다."""
    texts = [line.split("#", 1)[1] for line in (config.ROOT / "eeganalysis" / "config.py").read_text(encoding="utf-8").splitlines() if "#" in line]
    for path in (config.ROOT / "notebooks").glob("*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        texts += ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    cited = {int(n) for t in texts for n in re.findall(r"\[(\d{1,2})\]", t)}
    assert cited and cited <= set(REFERENCES)


def test_pdf_page_numbers(tmp_path, monkeypatch):
    if report.browser() is None:
        pytest.skip("크롬 계열 브라우저가 없습니다.")
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    r = report.Report("제목", "머리말", "이름", "2026. 1. 2.")
    r.h1("1. 첫 장")
    r.p("본문")
    r.h1("2. 둘째 장")
    pdf = r.save("시험")
    assert report.heading_pages(pdf) == {1: 2, 2: 3}


def test_without_browser_html_is_still_written(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(report, "browser", lambda: None)
    r = report.Report("제목", "머리말", "이름", "2026. 1. 2.")
    assert r.save("시험") is None and (tmp_path / "시험.html").exists()


def test_report_body_builds_from_saved_results():
    """저장된 CSV로 본문 전체를 만들 수 있고, 빈 값이나 빠진 그림이 없는지 봅니다."""
    if not (config.RESULTS / "06_분석영향.csv").exists():
        pytest.skip("0~6번 노트북을 먼저 실행해야 합니다.")
    from eeganalysis import report_body

    text = report_body.write("시험").html({})
    assert not re.search(r"\bnan\b", re.sub(r'src="data:[^"]+"', "", text), re.IGNORECASE)
    for name in re.findall(r'src="figures/([^"]+)"', text):
        assert (config.FIGURES / name).is_file(), name
