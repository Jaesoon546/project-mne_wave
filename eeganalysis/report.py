"""보고서 틀: 제목, 목차, 장, 표, 그림, 수식을 모아 HTML과 PDF로 만듭니다. 본문은 report_body.py에 있습니다."""

from __future__ import annotations

import base64
import html
import io
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS

STYLE = """
@page { size: letter; margin: 31mm 25.4mm 27mm;
  @top-left { content: "HEAD"; font: bold 10pt FONT; vertical-align: bottom; padding-bottom: 5mm; white-space: nowrap; }
  @bottom-right { content: "BY     /     DAY                              연구 보고서     •     " counter(page); font: 9pt FONT; color: #485F73;
                  white-space: pre; vertical-align: top; padding-top: 6mm; } }
body { font: 10.5pt/1.54 FONT; color: #000; margin: 0; word-break: keep-all; overflow-wrap: anywhere; }
@media screen { body { max-width: 165mm; margin: 20px auto; padding: 0 12px; } }
h1 { font-size: 18pt; line-height: 1.3; margin: 0 0 7pt; break-after: avoid; } h1.sec { break-before: page; } h1.flow { margin-top: 20pt; }
h2 { font-size: 13pt; margin: 12pt 0 5pt; break-after: avoid; } p { margin: 0 0 6.5pt; orphans: 2; widows: 2; }
.title { font-size: 20pt; font-weight: bold; margin: 0 0 4pt; } .by { font-size: 10pt; margin: 0 0 7pt; }
ul { margin: 0 0 7pt; padding-left: 17pt; } li { margin-bottom: 3pt; } .note { font-size: 9.3pt; line-height: 1.5; margin: 4pt 0 7pt; }
.cap { font-weight: bold; font-size: 10pt; margin: 8pt 0 4pt; break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 8.6pt; line-height: 1.45; margin: 0 0 9pt; } thead { display: table-header-group; }
th, td { border: .6pt solid #000; padding: 2.6pt 5pt; text-align: left; vertical-align: middle; } th { background: #BFBFBF; } tr { break-inside: avoid; }
td.c, th.c { text-align: center; } .short { break-inside: avoid; } figure { margin: 0 0 8pt; break-inside: avoid; } figure .cap { margin-top: 6pt; }
figure img { display: block; margin: 0 auto; } .eq { display: flex; align-items: center; margin: 4pt 0 8pt; break-inside: avoid; } .eq span { flex: 1; text-align: center; }
.toc a { display: flex; color: #000; text-decoration: none; font-size: 8.4pt; line-height: 1.1; } .toc a.a { font-weight: bold; font-size: 8.8pt; margin-top: 0; }
.toc a.b { padding-left: 20pt; } .toc i { flex: 1; border-bottom: 1.2pt dotted #000; margin: 0 3pt 2.6pt; } sub { font-size: 70%; line-height: 0; } .ref { font-size: 9pt; line-height: 1.5; margin: 0 0 3pt; }
"""
FONT = "'Malgun Gothic','Apple SD Gothic Neo','NanumGothic',sans-serif"


def inline(text: str) -> str:
    """**굵게**와 f_s 같은 아래 첨자만 바꾸고 나머지 글자는 그대로 보이게 합니다."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(str(text), quote=False))
    return re.sub(r"(?<![A-Za-z])([A-Za-z])_([a-z0-9])(?![A-Za-z0-9])", r"\1<sub>\2</sub>", text)


def number(value, digits: int) -> str:
    """빈 값은 '-', 음수 기호는 '−'로 적습니다."""
    if pd.isna(value):
        return "-"
    text = f"{value:.{digits}f}"
    return (text.lstrip("-") if float(text) == 0 else text).replace("-", "−")


def p_text(p: float, repeats: int | None = None) -> str:
    """'p ≤ 0.0002'처럼 적습니다. repeats를 주면 순열로 나올 수 있는 최솟값인지 확인합니다."""
    if repeats and p <= 1.0001 / (repeats + 1):
        return f"p ≤ {1 / (repeats + 1):.4f}"
    return f"p = {p:.3f}" if p >= 0.01 else f"p = {p:.4f}"


class Report:
    """표·그림·수식의 번호와 목차를 스스로 매기는 보고서."""

    def __init__(self, title: str, head: str, author: str, day: str):
        self.title, self.head, self.author, self.day = title, head, author, day
        self.front, self.body, self.toc = [], [], []
        self.tables = self.figures = self.equations = 0

    def _heading(self, level: int, text: str, css: str = "") -> None:
        self.toc.append((level, text))
        self.body.append(f'<h{level} id="s{len(self.toc)}" class="{css}">{inline(text)}</h{level}>')

    def h1(self, text: str, new_page: bool = True) -> None:
        self._heading(1, text, "sec" if new_page else "flow")

    def h2(self, text: str) -> None:
        self._heading(2, text)

    def p(self, text: str) -> None:
        self.body.append(f"<p>{inline(text)}</p>")

    def note(self, text: str) -> None:
        self.body.append(f'<p class="note">{inline(text)}</p>')

    def bullets(self, items) -> None:
        self.body.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")

    def summary(self, intro: str, items) -> None:
        self.front.append(f"<p>{inline(intro)}</p><ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")

    def table(self, caption: str, header, rows, widths=None, center=()) -> None:
        self.tables += 1
        css = lambda j: ' class="c"' if j in center else ""
        columns = "".join(f'<col style="width:{100 * w / sum(widths):.1f}%">' for w in widths) if widths else ""
        head = "".join(f"<th{css(j)}>{inline(c)}</th>" for j, c in enumerate(header))
        body = "".join("<tr>" + "".join(f"<td{css(j)}>{inline(c)}</td>" for j, c in enumerate(row)) + "</tr>" for row in rows)
        self.body.append(
            f'<div class="{"short" if len(rows) < 13 else ""}"><p class="cap">&lt;표 {self.tables}&gt; {inline(caption)}</p>'
            f"<table><colgroup>{columns}</colgroup><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        )

    def terms(self, rows) -> None:
        """장마다 그 장에서 쓰는 용어를 원어 풀네임과 함께 풀이합니다."""
        self.table("이 장에서 쓰는 용어", ["용어", "풀네임", "설명"], rows, [1.7, 2.7, 6])

    def figure(self, caption: str, name: str, width: int = 100) -> None:
        self.figures += 1
        self.body.append(
            f'<figure><p class="cap">&lt;그림 {self.figures}&gt; {inline(caption)}</p>'
            f'<img src="figures/{name}.png" alt="{html.escape(caption)}" style="width:{width}%"></figure>'
        )

    def equation(self, latex: str) -> None:
        self.equations += 1
        with plt.rc_context({"mathtext.fontset": "cm"}):
            canvas = plt.figure(figsize=(0.1, 0.1))
            canvas.text(0, 0, f"${latex}$", fontsize=14)
            store = io.BytesIO()
            canvas.savefig(store, format="svg", bbox_inches="tight", pad_inches=0.03, transparent=True)
            plt.close(canvas)
        image = base64.b64encode(store.getvalue()).decode()
        self.body.append(
            f'<div class="eq"><span><img alt="{html.escape(latex)}" src="data:image/svg+xml;base64,{image}"></span>({self.equations})</div>'
        )

    def references(self, entries: dict[int, str]) -> None:
        cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", "".join(self.body))}
        if cited != set(entries):
            raise ValueError(f"본문의 인용과 참고문헌이 다릅니다: {sorted(cited ^ set(entries))}")
        self.body += [f'<p class="ref">[{n}] {inline(text)}</p>' for n, text in entries.items()]

    def html(self, pages: dict[int, int]) -> str:
        style = STYLE.replace("FONT", FONT).replace("HEAD", self.head).replace("BY", self.author).replace("DAY", self.day)
        contents = "".join(
            f'<a class="{"a" if level == 1 else "b"}" href="#s{i}">{inline(text)}<i></i>{pages.get(i, "")}</a>'
            for i, (level, text) in enumerate(self.toc, 1)
        )
        year, month, day = (int(v) for v in self.day.strip(". ").split("."))
        return (
            f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>{html.escape(self.title)}</title><style>{style}</style></head><body>"
            f"<p class='title'>{inline(self.title)}</p><p class='by'>{self.author} | {year}년 {month}월 {day}일</p>"
            f"{''.join(self.front)}<h2>목차</h2><div class='toc'>{contents}</div>{''.join(self.body)}</body></html>"
        )

    def save(self, name: str = "요약보고서") -> Path | None:
        """HTML과 PDF를 만듭니다. 먼저 한 번 찍어 쪽 번호를 알아낸 뒤 목차에 채워 다시 찍습니다. 브라우저가 없으면 None입니다."""
        page, pdf = RESULTS / f"{name}.html", RESULTS / f"{name}.pdf"
        page.write_text(self.html({}), encoding="utf-8")
        if not print_pdf(page, pdf):
            return None
        page.write_text(self.html(heading_pages(pdf)), encoding="utf-8")
        return pdf if print_pdf(page, pdf) else None


def heading_pages(pdf: Path) -> dict[int, int]:
    """제목 번호 → 쪽 번호. PDF에 남은 목차 링크의 도착 위치를 읽습니다."""
    from pypdf import PdfReader

    reader = PdfReader(pdf)
    return {
        int(name.strip("/")[1:]): reader.get_destination_page_number(target) + 1
        for name, target in reader.named_destinations.items()
        if re.fullmatch(r"/?s\d+", name)
    }


def browser() -> str | None:
    """PDF로 바꿀 크롬 계열 브라우저. 윈도우에는 Edge가 기본으로 있습니다."""
    custom = os.environ.get("REPORT_BROWSER")
    folders = [os.environ.get(k, "") for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
    windows = [Path(f) / tail for f in folders if f for tail in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]
    others = [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"), Path("/opt/pw-browsers/chromium")]
    for path in ([Path(custom)] if custom else []) + windows + others:
        if path.is_file():
            return str(path)
    return next((found for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge") if (found := shutil.which(n))), None)


def print_pdf(page: Path, pdf: Path) -> bool:
    program = browser()
    if program is None:
        return False
    pdf.unlink(missing_ok=True)
    profile = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # 이미 켜 둔 Edge와 섞이지 않게 임시 프로필을 씁니다.
    command = [
        program,
        "--headless",
        f"--user-data-dir={profile.name}",
        "--no-first-run",
        "--disable-gpu",
        "--disable-background-networking",
        "--disable-component-update",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf}",
        page.as_uri(),
    ]
    command[1:1] = os.environ.get("REPORT_BROWSER_ARGS", "").split()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        command.insert(1, "--no-sandbox")  # 리눅스 관리자 계정에서만 필요합니다.
    try:
        subprocess.run(command, capture_output=True, timeout=180, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return False
    finally:
        profile.cleanup()
    return pdf.is_file() and pdf.stat().st_size > 0
