"""그림 모양과 저장."""

from __future__ import annotations

import matplotlib.pyplot as plt
import mne
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter

from .config import FIGURES, RESULTS

BLUE, ORANGE, AQUA, VIOLET, GRAY, INK = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#c4c4c4", "#4a4a4a"


def setup() -> None:
    """운영체제에 있는 한글 글꼴을 고르고 그림 기본값을 정합니다."""
    mne.set_log_level("ERROR")
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in installed), None)
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "figure.dpi": 100,
            "lines.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#ebebeb",
            "axes.axisbelow": True,
            "axes.edgecolor": "#b5b5b5",
            "axes.titlesize": 11,
            "xtick.color": "#666666",
            "ytick.color": "#666666",
            "legend.frameon": False,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)


def log_y(ax, ticks=None) -> None:
    """로그 세로축의 눈금을 0.1, 1, 10처럼 적습니다."""
    ax.set_yscale("log")
    if ticks is not None:
        ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def save_fig(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.show()


def save_table(table: pd.DataFrame, name: str, index: bool = True) -> pd.DataFrame:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=index, encoding="utf-8-sig")
    return table


def say(text: str) -> None:
    """방금 계산한 값으로 쓴 해석을 표시합니다."""
    from IPython.display import Markdown, display

    display(Markdown(text))
