"""요약 보고서의 본문. 숫자는 모두 results/의 CSV에서 읽으며 손으로 적지 않습니다."""

from __future__ import annotations

import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from . import config
from .references import REFERENCES
from .report import Report, number, p_text

N = config.PERMUTATIONS


def read(name: str, index=None) -> pd.DataFrame:
    path = config.RESULTS / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name}이 없습니다. {name[:2]}번 노트북을 먼저 실행해 주세요.")
    return pd.read_csv(path, index_col=index)


def cells(frame: pd.DataFrame, digits: dict) -> list[list[str]]:
    """digits에 적은 열만 골라 문자열로 바꿉니다. None은 글자 그대로 둡니다."""
    return [
        [str(v) if digits[c] is None else number(v, digits[c]) for c, v in zip(digits, row)] for row in frame[list(digits)].itertuples(index=False)
    ]


def up(row) -> str:
    return f"{int(row['n'])}명 중 {round(row['0보다 큰 비율(%)'] * row['n'] / 100)}명"


def shifts(windows: int) -> int:
    """06번의 AUC 검정에서 정답을 밀어 볼 수 있는 가짓수(양 끝 5칸 제외)."""
    return windows - 10


def write(test_line: str) -> Report:
    r = Report(
        "EEG 데이터 분석 보고서", "EEG 데이터 분석     /     FastICA, PSD, SNR, 뇌파 상태, SSVEP, Isolation Forest", config.AUTHOR, config.REPORT_DAY
    )
    overview(r)
    fastica(r)
    spectrum(r)
    signal_to_noise(r)
    brain_state(r)
    flicker(r)
    anomaly(r)
    conclusion(r, test_line)
    return r


# ---------------------------------------------------------------- 표지 요약과 1장
def overview(r: Report) -> None:
    front = read("01_채널별_깜빡임", 0).iloc[: config.FIRST_CHANNELS].mean()
    peak, needed = read("02_봉우리").iloc[0], read("03_필요시행", 0).iloc[:, 2]
    main, ssvep = read("04_주가설").iloc[0], read("05_주검정", 0).iloc[0]
    causes = read("06_원인", 0)["구간 수"]
    decode = read("05_판별")
    best = decode[(decode["후보"] == "적응 구간에서 잰 값") & (decode["길이(초)"] == 4)]["평균 정확도(%)"].max()
    r.summary(
        "본 보고서는 뇌파(EEG, Electroencephalography, 두피에서 잰 뇌의 전기 신호)에서 눈 깜빡임을 분리하고, 주파수와 신호 품질, 상태, 시각 자극 반응, "
        "이상 구간을 차례로 분석한 결과를 정리한 것이다.",
        [
            f"**FastICA:** 눈과 심장 성분을 제거하여 EEG 001~020 채널의 깜빡임 폭을 {front['제거 전(μV)']:.0f}에서 {front['제거 후(μV)']:.0f} μV로 줄였다.",
            f"**PSD와 SNR:** 뒤쪽 채널에서 {peak.iloc[0]:.2f} Hz 봉우리를 확인하였다. 시각 반응은 약 {needed.min():.0f}~{needed.max():.0f}번 평균하면 잡음의 10배가 되었다.",
            f"**뇌파 상태:** 눈을 감으면 뒤통수의 알파파가 {10 ** main['평균 차이']:.1f}배가 되었고, {up(main)}에서 커졌다.",
            f"**SSVEP:** 깜빡이는 자극과 같은 주파수의 반응이 휴식의 {ssvep['배']:.1f}배였다. 어떤 자극을 보았는지는 {best:.0f}%를 맞혔다(우연 20%).",
            f"**이상 구간:** Isolation Forest로 {causes.sum()}개 구간을 골랐고 {causes['깜빡임']}개가 깜빡임이었다. 깜빡임만 찾을 때는 단순한 전압 기준이 더 정확하였다.",
        ],
    )

    r.h1("1. 분석 개요")
    r.h2("1.1 목적과 범위")
    r.p(
        "본 분석의 목적은 뇌파에 섞인 눈 깜빡임 등의 잡음을 분리하고, 남은 신호에서 뇌의 상태와 시각 자극에 대한 반응을 확인하는 것이다. "
        "각 장은 방법을 고른 근거, 결과, 다른 설정에서도 결과가 유지되는지의 순서로 정리하였다. 용어는 장이 시작될 때마다 풀네임과 함께 설명하였다."
    )
    r.terms(
        [
            ["EEG", "Electroencephalography, 뇌파", "두피에 붙인 전극으로 잰 뇌의 전기 신호. 단위는 μV(마이크로볼트, 백만분의 1볼트)"],
            ["채널", "Channel", "전극 하나가 기록한 신호. sample 자료는 EEG 001~060의 번호로 부른다"],
            ["EOG", "Electrooculography, 안전도", "눈 옆에서 잰 전기 신호. 깜빡임의 시점을 확인하는 데 사용하였다"],
            ["재참조", "Re-reference", "전압의 기준점을 바꾸는 것. 모든 채널의 평균을 0으로 두는 평균 재참조를 사용하였다"],
            ["신뢰구간", "Confidence interval, CI", "자료를 다시 뽑아 계산하기를 반복하였을 때 값이 움직이는 범위. 모두 95% 기준이다"],
            [
                "순열 검정, p값",
                "Permutation test, p-value",
                "차이가 없다고 가정하고 자료를 무작위로 섞었을 때, 실제만큼 큰 차이가 나오는 비율. 0.05보다 작으면 유의하다고 보았다",
            ],
            ["Holm 보정", "Holm correction", "여러 번 검정하면 우연히 유의한 결과가 늘어나므로 p값을 더 엄격하게 고친 것"],
        ]
    )
    r.h2("1.2 자료와 공통 기준")
    quality, sessions = read("00_채널품질", 0), read("00_SSVEP_품질")
    bad = quality[quality["배포처 표시"].notna()]
    chosen = read("01_채널선정", 0)
    overlap = int((chosen["번호로 고른 20개"] & chosen["위치로 고른 앞 20개"]).sum())
    r.table(
        "분석 자료",
        ["자료", "규모", "사용한 장", "선정 이유"],
        [
            ["MNE sample [1]", "1명, EEG 60채널, 4분 38초", "2, 3, 4, 7장", "과제의 예시 코드에서 사용한 자료이며 EOG가 함께 기록됨"],
            [
                "EEG Motor Movement/ Imagery [16]",
                "109명, 64채널, 눈 뜸 1분과 눈 감음 1분",
                "5장",
                "눈을 뜬 상태와 감은 상태가 표시되어 있어 결과가 맞는지 확인할 수 있음",
            ],
            [
                "MAMEM SSVEP 실험 1 [12]",
                f"11명, {len(sessions)}회 기록, {int(sessions['본 실험 시행'].sum())}시행",
                "6장",
                "일정한 주파수로 깜빡이는 자극을 사용함. sample 자료는 자극 간격이 일정하지 않아 SSVEP를 분석할 수 없음",
            ],
        ],
        [2.3, 2.6, 1.3, 4],
    )
    r.table(
        "공통 기준",
        ["항목", "내용"],
        [
            [
                "불량 채널",
                f"{', '.join(bad.index)} 제외. 이웃 채널과의 상관이 {number(bad['이웃 상관'].iloc[0], 2)}로 전체 중앙값 {quality['이웃 상관'].median():.2f}와 크게 달랐고, 배포처의 불량 표시와도 일치",
            ],
            [
                "휴식 구간",
                f"SSVEP의 {int(sessions['본 실험 시행'].sum())}시행에서 휴식 구간이 앞 자극과 겹친 경우 {int(sessions['휴식이 앞 자극과 겹침'].sum())}회",
            ],
            [
                "채널 묶음",
                f"EEG 001~020은 과제 예시 코드의 [:20]과 같이 저장된 번호 순서로 앞의 20개를 고른 것이며 위치로 고른 것이 아님. 좌표로 고른 가장 앞쪽 20개와는 {overlap}개가 겹침. 뒤쪽 8개는 좌표로 가장 뒤쪽을 고름",
            ],
            [
                "난수 시드",
                f"FastICA는 {config.ICA_SEED}(안정성 확인은 {config.ICA_SEEDS[0]}~{config.ICA_SEEDS[-1]}), 나머지 검정과 신뢰구간, Isolation Forest는 {config.SEED}(시드별 비교와 SSVEP 상승 시각의 신뢰구간은 0부터 차례로 사용)",
            ],
            ["재현성", "노트북 8개를 순서대로 실행하는 run_all.py 제공"],
        ],
        [1.5, 8],
    )
    windows = len(read("06_구간별결과"))
    r.table(
        "검정과 신뢰구간의 실제 반복 횟수",
        ["장", "분석", "방법", "반복 횟수"],
        [
            ["2", "성분과 EOG의 우연 상관, 심장 박동의 우연 기준", "시간축에서 무작위로 밀기", f"{config.EOG_SHIFTS:,}회, {config.HEART_SHIFTS}회"],
            ["3", "대역 파워의 변화", "8초 묶음 부트스트랩", f"{config.BOOTSTRAP:,}회"],
            ["3", "봉우리가 다시 나타난 비율", "8초 묶음 부트스트랩", f"{config.PEAK_BOOTSTRAP:,}회"],
            ["4", "채널별 유의성", "시행의 부호 뒤집기", f"{config.CHANNEL_FLIPS:,}회"],
            ["4, 5", "좌우 뒤집힘, 알파 변화의 위치", "군집 순열 검정", f"{config.CLUSTER_PERMUTATIONS:,}회"],
            ["4", "시행 수에 따른 SNR", "시행 무작위 추출", f"시행 수마다 {config.TRIAL_DRAWS}회"],
            ["4", "전처리에 따른 SNR의 차이, 잠복기", "시행 부트스트랩", f"{config.SNR_BOOTSTRAP:,}회, {config.LATENCY_BOOTSTRAP:,}회"],
            ["5, 6", "사람별 차이의 p값", "부호 뒤집기 순열 검정", f"{N:,}회"],
            ["5, 6", "사람별 차이와 정확도의 신뢰구간", "사람 부트스트랩", f"{config.BOOTSTRAP:,}회"],
            ["5", "sample 자료의 알파 변동", "대체 신호", f"{config.SURROGATES}개"],
            ["7", "AUC의 p값", "정답을 시간축에서 밀기", f"가능한 {shifts(windows)}가지 모두"],
            ["7", "AUC와 방법 간 차이의 신뢰구간", "10초 묶음 부트스트랩", f"{config.BLOCK_BOOTSTRAP:,}회"],
        ],
        [0.7, 3.8, 2.8, 2.2],
        center=(0, 3),
    )
    r.note(
        "부트스트랩(Bootstrap)은 자료를 다시 뽑아 계산을 되풀이하는 방법이다. 반복 횟수로 나올 수 있는 가장 작은 p값이 나오면 'p ≤'로 적었다. 그림의 음영은 1,000회로 구하였다.".replace(
            "1,000", f"{config.BAND_BOOTSTRAP:,}"
        )
    )
    r.h2("1.3 방법 선정과 대안 비교")
    r.table(
        "방법의 선정 이유와 대안",
        ["장", "방법", "선정 이유", "비교한 대안", "계산량"],
        [
            [
                "2",
                "FastICA",
                "눈 신호의 모양을 미리 정하지 않아도 여러 채널에서 함께 분리할 수 있음",
                "EOG 회귀, 필터와 함수 8가지, 시작값 20개",
                "반복 1회당 표본 수 × 성분 수²",
            ],
            [
                "3",
                "Welch PSD",
                "구간을 나누어 평균하므로 한 번의 푸리에 변환보다 값이 안정적임",
                "구간 길이 3가지, 중앙값, 멀티테이퍼",
                "표본 수 × log(구간 길이)",
            ],
            ["4", "유발 반응 SNR", "반응이 없는 신호를 따로 재지 않아도 잡음을 추정할 수 있음", "전처리 6가지, 주파수 SNR", "시행 수 × 표본 수"],
            [
                "5",
                "같은 사람 안의 알파 비율",
                "사람마다 다른 전압 크기의 영향을 없앨 수 있음",
                "계산 방법 6가지, 특징 묶음 3가지",
                "사람 수 × 채널 수",
            ],
            [
                "6",
                "이웃 주파수 SNR, 필터뱅크 CCA",
                "정해진 주파수만 커졌는지 확인할 수 있고 학습이 필요 없음",
                "파워, CCA, SNR 설정 6가지",
                "후보 수 × 표본 수 × 채널 수²",
            ],
            ["7", "Isolation Forest", "정답 없이 여러 특징을 함께 볼 수 있음", "전압 폭 기준, z점수, LOF, 마할라노비스", "나무 수 × 256 × log 256"],
        ],
        [0.5, 1.7, 3.2, 2.7, 2],
        center=(0,),
    )


# ---------------------------------------------------------------- 2장
def fastica(r: Report) -> None:
    parts, seeds, heart = read("01_성분표"), read("01_시작값_안정성"), read("01_심장")
    halves, options, stable = read("01_방법비교"), read("01_설정비교", 0), read("01_성분_안정성", 0)
    eye, cardiac = parts[parts["판정"] == "눈 깜빡임"].iloc[0], parts[parts["판정"] == "심장 박동"]
    front = read("01_채널별_깜빡임", 0).iloc[: config.FIRST_CHANNELS].mean()
    chosen = read("01_채널선정", 0)
    ahead = read("01_채널별_깜빡임", 0)[chosen["위치로 고른 앞 20개"]].mean()
    down3 = lambda v: np.floor(v * 1000) / 1000
    r.h1("2. FastICA를 이용한 채널 시각화")
    r.terms(
        [
            ["ICA", "Independent Component Analysis, 독립성분분석", "여러 채널에 섞여 기록된 신호를 서로 독립인 원래 신호로 되돌려 나누는 방법"],
            [
                "FastICA",
                "Fast Independent Component Analysis",
                "ICA를 빠르게 계산하는 알고리즘. 성분이 정규분포에서 가장 멀어지는 방향을 반복해서 찾는다",
            ],
            ["성분, IC", "Independent Component", "ICA가 나눈 신호 하나. IC0은 첫 번째 성분이다"],
            ["EOG", "Electrooculography, 안전도", "눈 옆에서 잰 전기 신호. 어느 성분이 눈 신호인지 가려내는 데 사용하였다"],
            ["두피 분포", "Topography", "성분이나 전압이 머리의 어느 위치에서 강한지 나타낸 그림"],
            ["고역 통과 필터", "High-pass filter", "정한 주파수보다 느린 흔들림을 제거하는 필터"],
            ["EOG 회귀", "EOG regression", "각 채널에서 EOG에 비례하는 부분을 빼는 비교용 방법"],
        ]
    )
    r.h2("2.1 방법과 설정")
    r.p(
        "채널에 기록된 신호 X는 원래 신호 S가 행렬 A로 섞인 것이라고 본다. ICA는 식 (1)의 W를 찾아 성분 S를 구한다. 눈과 심장 성분을 0으로 바꾼 S_0을 다시 섞으면 잡음이 제거된 채널을 얻는다."
    )
    r.equation(r"X = A\,S, \qquad S = W\,X, \qquad X_{\mathrm{clean}} = A\,S_{0}")
    r.p(
        f"불량 채널을 뺀 59개 채널을 평균 재참조하고 1~40 Hz만 남겼다. 1~2 Hz 고역 통과 필터가 ICA의 잡음 제거에 좋았다는 비교 연구[2]를 따른 것이다. 평균 재참조로 차원이 하나 줄어 성분은 {len(parts)}개이다. "
        "정규분포에서 먼 정도를 재는 함수는 여러 종류의 신호에 두루 쓰이는 logcosh[6]로 하였다. "
        f"FastICA는 무작위 시작값에서 출발하므로 시드를 {config.ICA_SEED}으로 고정하였다."
    )
    r.h2("2.2 채널별 결과")
    r.p(
        f"과제 예시와 같이 번호 순서로 앞의 20개 채널(EEG 001~020)을 표시하였다. 이 채널의 평균 깜빡임 폭은 {front['제거 전(μV)']:.1f}에서 {front['제거 후(μV)']:.1f} μV로 줄었다. "
        f"머리 좌표로 고른 가장 앞쪽 20개 채널에서도 {ahead['제거 전(μV)']:.1f}에서 {ahead['제거 후(μV)']:.1f} μV로 줄어 결론은 같았다. 깜빡임이 없는 구간의 파형은 대부분 유지되었다."
    )
    r.p(
        f"눈 성분은 IC{int(eye['성분'])} 하나였다. EOG와의 절대상관이 {eye['EOG 절대상관']:.2f}이고 그다음 성분은 {parts['EOG 절대상관'].nlargest(2).iloc[1]:.2f}이므로, 기준값을 조금 바꾸어도 같은 성분이 선택된다. "
        f"자기 센서로 추정한 심장 박동 시점에 맞추어 평균하였을 때 심장 성분 {len(cardiac)}개(IC{', IC'.join(str(int(v)) for v in cardiac['성분'])})도 확인되었다. 이를 제거하지 않으면 {heart.iloc[0, 3]} 채널에 박동마다 "
        f"{heart.iloc[0, 2]:.0f} μV가 남고, IC{int(cardiac['성분'].iloc[0])}만 제거하여도 최대 {heart.iloc[2, 2]:.0f} μV로 줄어든다. IC{int(cardiac['성분'].iloc[-1])}까지 제거하면 채널 평균이 {heart.iloc[2, 1]:.1f}에서 {heart.iloc[1, 1]:.1f} μV로 조금 더 줄어든다. 4장에서 다룰 시각 반응의 크기가 수 μV이므로 함께 제거하였다."
    )
    r.figure("EEG 001~020 채널의 제거 전과 후 (주황 띠는 깜빡임)", "01_채널_전후", 92)
    r.figure("눈(주황)과 심장(보라) 성분의 두피 분포, 파형, 주파수 (파랑은 비교용 성분)", "01_성분", 86)
    r.figure("깜빡임에 맞추어 평균한 59개 채널의 파형과 두피 분포", "01_깜빡임_전후")
    r.h2("2.3 신뢰성 확인")
    r.p(
        "같은 자료로 배우고 평가하면 효과가 크게 나올 수 있다. 이를 막기 위해 기록의 절반에서 구한 ICA를 나머지 절반에 적용하고, 앞뒤를 바꾸어 평균하였다."
    )
    r.table(
        "배우지 않은 절반에서 잰 깜빡임 제거 효과 (모든 채널)",
        ["방법", "깜빡임 폭(μV)", "폭 감소(%)", "깜빡임 없는 구간의 변화(%)", "뒤통수 알파 변화(%)"],
        cells(halves, dict(zip(halves.columns, [None, 1, 1, 1, 1]))),
        [1.6, 1.3, 1.2, 2, 1.7],
        center=(1, 2, 3, 4),
    )
    ica, reg = halves.iloc[1], halves.iloc[2]
    r.p(
        f"ICA와 EOG 회귀의 깜빡임 감소는 비슷하였다. ICA는 뒤통수 알파의 변화가 {number(ica.iloc[4], 1)}%로 회귀({number(reg.iloc[4], 1)}%)보다 작았고, 깜빡임 없는 구간의 변화는 {ica.iloc[3]:.1f}%로 회귀({reg.iloc[3]:.1f}%)보다 컸다. "
        "EOG 전극이 없어도 쓸 수 있고 심장 성분까지 분리할 수 있어 ICA를 선택하였다."
    )
    steady = (
        ", ".join(
            f"IC{int(k)}이 최소 {down3(stable.loc[k, '안정성(최솟값)']):.3f}(중앙값 {down3(stable.loc[k, '안정성(중앙값)']):.3f})"
            for k in cardiac["성분"]
        )
        + " 일치하였다"
    )
    strong, weak = (f"IC{int(cardiac['성분'].iloc[k])}" for k in (0, -1))
    r.bullets(
        [
            f"시드를 {config.ICA_SEEDS[0]}~{config.ICA_SEEDS[-1]}로 바꾸어 {len(seeds)}번 다시 학습하여도[3] 눈 성분 IC{int(eye['성분'])}의 두피 분포는 {down3(seeds['눈 성분 지도 일치'].min()):.3f} 이상 일치하였다(1이면 같음).",
            f"심장 성분은 {steady}. {weak}도 매번 다시 나타났으나 시작값의 영향을 더 받았고, 박동에 맞춘 평균 폭도 {cardiac['박동 평균 폭(SD)'].iloc[-1]:.2f} SD로 기준인 {config.HEART_LIMIT:.0f} SD를 조금 넘었다. 따라서 심장 성분이라는 근거는 {strong}보다 약하다.",
            f"필터와 함수, 알고리즘을 바꾼 {len(options)}가지 설정에서 깜빡임 폭은 {options['깜빡임 폭 감소(%)'].min():.0f}~{options['깜빡임 폭 감소(%)'].max():.0f}% 줄었다.",
            f"전체 {len(stable)}개 성분 가운데 시작값을 바꾸어도 안정적인 성분(일치 0.9 초과)은 {(stable['안정성(중앙값)'] > 0.9).sum()}개였다. 나머지 성분은 개별적으로 해석하지 않았다.",
        ]
    )


# ---------------------------------------------------------------- 3장
def spectrum(r: Report) -> None:
    bands, methods, peaks, evoked = read("02_대역파워"), read("02_방법비교"), read("02_봉우리"), read("02_자극영향")
    delta = bands[(bands["영역"] == "EEG 001~020") & (bands["대역"] == "델타")].iloc[0]
    r.h1("3. PSD (파워 스펙트럼 밀도)")
    r.terms(
        [
            [
                "PSD",
                "Power Spectral Density, 파워 스펙트럼 밀도",
                "신호의 세기가 주파수별로 얼마나 나뉘어 있는지 나타낸 값. 단위는 μV²/Hz이며, 어떤 범위의 넓이를 구하면 그 대역의 파워(μV²)가 된다",
            ],
            ["Hz", "Hertz, 헤르츠", "1초에 반복되는 횟수"],
            ["Welch 방법", "Welch's method", "신호를 겹치는 구간으로 나누어 PSD를 구한 뒤 평균하는 방법"],
            [
                "델타~감마",
                "Delta, Theta, Alpha, Beta, Gamma",
                "관례에 따른 뇌파의 주파수 대역. 델타 1~4, 세타 4~8, 알파 8~13, 베타 13~30, 감마 30~45 Hz",
            ],
            ["1/f 배경", "Aperiodic (1/f) component", "주파수가 높을수록 완만하게 줄어드는 바탕 파워. 리듬이 없어도 나타난다"],
            ["dB", "Decibel, 데시벨", "비율을 로그로 나타낸 단위. 10 dB는 10배, 3 dB는 약 2배이다"],
        ]
    )
    r.h2("3.1 방법과 설정")
    r.p(
        "Welch 방법[4]은 식 (2)와 같이 K개 구간의 PSD를 평균한다. w는 구간 양 끝을 줄여 주는 Hann 창이고 f_s는 1초당 표본 수이다. 구간은 4초(주파수 간격 0.25 Hz)로 하고 절반씩 겹쳤다."
    )
    r.equation(r"P(f) = \dfrac{1}{K}\sum_{k=1}^{K}\dfrac{2}{f_s\sum_n w_n^2}\left|\sum_n w_n\,x_{k,n}\,e^{-i2\pi fn/f_s}\right|^2")
    r.p(
        "낮은 주파수일수록 배경 파워가 크므로 파워만으로는 리듬이 있는지 알기 어렵다. 따라서 1/f 배경을 따로 맞춘 뒤 그 위로 솟은 높이를 dB로 재었다[5]. 사인파와 실제 자료에서 PSD의 넓이가 신호의 분산과 맞는지도 먼저 확인하였다."
    )
    r.h2("3.2 채널과 대역별 결과")
    r.p(
        f"EEG 001~020의 델타 파워는 눈과 심장 성분을 제거하자 {-delta['변화(%)']:.0f}% 줄었다. 제거하지 않았다면 눈 깜빡임을 느린 뇌파로 잘못 해석하였을 것이다. 뒤쪽 감마는 비율로는 커졌으나 값이 1 μV²보다 작아 해석하지 않았다."
    )
    r.figure("채널별 PSD와 영역 평균", "02_채널별PSD")
    r.table(
        "대역별 파워와 성분 제거의 영향",
        ["영역", "대역", "제거 전(μV²)", "제거 후(μV²)", "변화(%)", "95% 신뢰구간(%)"],
        [
            [
                b["영역"],
                b["대역"],
                number(b.iloc[2], 1),
                number(b.iloc[3], 1),
                number(b["변화(%)"], 0),
                f"{number(b['95% 하한'], 0)} ~ {number(b['95% 상한'], 0)}",
            ]
            for _, b in bands.iterrows()
        ],
        center=(1, 2, 3, 4, 5),
    )
    r.figure("뒤쪽 8개 채널의 1/f 배경과 봉우리", "02_배경과봉우리")
    r.p(
        f"뒤쪽 채널의 가장 높은 봉우리는 {peaks.iloc[0, 0]:.2f} Hz이고 배경보다 {peaks.iloc[0, 1]:.1f} dB 높았다. 자료를 다시 뽑아도 {peaks.iloc[0, 2]:.0f}%에서 나타났다. {peaks.iloc[1, 0]:.0f} Hz의 두 번째 봉우리는 {peaks.iloc[1, 2]:.0f}%에서만 나타나 확실하지 않다. "
        f"자극에 맞추어 평균한 반응을 빼도 {evoked.iloc[1, 1]:.2f} Hz 봉우리는 그대로였으므로, 자극마다 똑같이 나타나는 반응이 만든 봉우리는 아니다."
    )
    r.h2("3.3 계산 방법에 따른 차이")
    r.table(
        "계산 방법별 봉우리와 알파 파워",
        ["방법", "봉우리(Hz)", "높이(dB)", "배경 지수", "알파 파워(μV²)"],
        cells(methods, dict(zip(methods.columns[:5], [None, 2, 1, 2, 1]))),
        [3, 1.2, 1.2, 1.2, 1.5],
        center=(1, 2, 3, 4),
    )
    r.note("멀티테이퍼(Multitaper)는 여러 모양의 창을 써서 평균하는 방법이다. 배경 지수는 1/f 배경이 줄어드는 기울기이며 클수록 빠르게 줄어든다.")
    r.p(
        f"봉우리의 위치는 {methods['봉우리(Hz)'].min():.2f}~{methods['봉우리(Hz)'].max():.2f} Hz로 유지되었으나 알파 파워는 {methods['알파 파워(μV²)'].min():.0f}~{methods['알파 파워(μV²)'].max():.0f} μV²로 달라졌다. 다른 연구와 비교할 때는 파워의 절댓값보다 봉우리의 위치가 알맞다. "
        "이 참가자의 봉우리는 세타와 알파의 경계인 8 Hz에 걸쳐 있으므로 두 대역을 서로 다른 뇌 기능으로 해석하지 않았다. 30 Hz 이상에는 근육 신호가 섞일 수 있다[9]."
    )


# ---------------------------------------------------------------- 4장
def signal_to_noise(r: Report) -> None:
    conditions, flip, needed = read("03_자극별SNR"), read("03_좌우검정"), read("03_필요시행", 0)
    processing, latency, spectral = read("03_전처리비교"), read("03_잠복기와SME"), read("03_스펙트럼SNR")
    seen, heard = (flip[(flip["자극"] == k) & (flip["군집 p"] < 0.05)] for k in ("시야", "소리"))
    r.h1("4. SNR (신호 대 잡음비)")
    r.terms(
        [
            [
                "SNR",
                "Signal-to-Noise Ratio, 신호 대 잡음비",
                "신호의 파워를 잡음의 파워로 나눈 값. 이 장에서는 시행 평균의 SNR을 뜻한다. 1배(0 dB)이면 신호가 잡음과 구별되지 않는다",
            ],
            ["시행", "Trial", "자극을 한 번 보여 주고 기록한 구간. 여러 시행을 평균하면 매번 다른 잡음이 줄어든다"],
            ["VEP", "Visual Evoked Potential, 시각 유발 전위", "그림을 본 뒤 뒤통수에서 나타나는 전압 변화"],
            ["잠복기", "Latency", "자극이 나온 뒤 반응의 봉우리가 나타날 때까지의 시간"],
            ["ICA", "Independent Component Analysis, 독립성분분석", "2장에서 눈과 심장 신호를 분리한 방법"],
            [
                "SME",
                "Standardized Measurement Error, 표준화 측정 오차",
                "평균 반응의 크기를 얼마나 정확하게 재었는지 나타낸 값. 작을수록 정확하다[15]",
            ],
            [
                "군집 순열 검정",
                "Cluster-based permutation test",
                "이어진 시간을 한 덩어리로 묶어 검정하는 방법. 시점마다 따로 검정할 때 생기는 우연한 결과를 막는다[14]",
            ],
        ]
    )
    r.h2("4.1 방법과 설정")
    r.p(
        "자극 뒤 50~300 ms에서 시행 평균의 파워를 신호로 보았다. 잡음은 시행마다 부호를 번갈아 붙여 평균한 파워로 구하였다[7]. 매번 같은 반응은 서로 지워지고 잡음만 남기 때문이다. 식 (3)에서 N은 시행 수, x_k는 k번째 시행, a는 평균 반응, b는 남은 잡음이다."
    )
    r.equation(
        r"\mathrm{SNR} = \dfrac{\mathrm{mean}_t\,[\,a(t)^2\,]}{\mathrm{mean}_t\,[\,b(t)^2\,]}, \qquad a(t) = \dfrac{1}{N}\sum_{k=1}^{N} x_k(t), \qquad b(t) = \dfrac{1}{N}\sum_{k=1}^{N}(-1)^k\,x_k(t)"
    )
    r.p(
        "잡음은 두 가지 방식으로 계산하였다. 자극별 SNR(4.2)과 시행 수에 따른 SNR(4.3)에는 식 (3)의 부호 교대 방식을 사용하였다. 이 방식은 시행의 순서에 따라 값이 조금 달라진다. "
        "따라서 전처리끼리의 작은 차이를 비교할 때(4.3의 전처리 표)는 순서의 영향이 없는 식 (4)의 시행 간 분산 방식을 사용하였다. s²(t)는 시각 t에서 시행 사이의 분산이다. 두 방식은 같은 잡음을 추정하지만 값이 똑같지는 않으므로 서로 비교하지 않았다."
    )
    r.equation(r"\mathrm{SNR}_{\mathrm{var}} = \dfrac{\mathrm{mean}_t\,[\,a(t)^2\,]}{\mathrm{mean}_t\,[\,s^2(t)\,]\,/\,N}")
    r.h2("4.2 자극별 SNR과 시각 반응 확인")
    r.table(
        "자극별 SNR (부호 교대 방식)",
        ["자극", "시행 수", "뒤쪽 8개 채널 중앙값(dB)", "뒤쪽의 유의한 채널", "가장 큰 채널", "최댓값(dB)"],
        cells(conditions, dict(zip([conditions.columns[i] for i in (0, 1, 2, 3, 5, 6)], [None, 0, 1, 0, None, 1]))),
        center=(1, 2, 3, 4, 5),
    )
    r.p(
        "소리 자극에서도 뒤쪽 채널의 SNR이 높았다. 평균 재참조에서는 정수리의 큰 반응이 가장자리 채널에도 나타나기 때문으로 보인다. SNR은 반응이 일정한지를 알려 줄 뿐 어디에서 나온 반응인지는 알려 주지 않는다. "
        "초기 시각 반응의 두피 분포는 자극 위치에 따라 바뀌므로[17], 왼쪽과 오른쪽 자극에서 반응의 좌우가 뒤집히는지를 추가로 검정하였다."
    )
    r.figure("오른쪽에서 왼쪽 뒤통수를 뺀 신호 (회색은 유의한 구간)", "03_좌우뒤집힘", 96)
    r.p(
        f"그림 자극에서는 두 위치의 차이가 최대 {seen['가장 큰 차이(μV)'].abs().max():.1f} μV이고 유의한 구간이 {len(seen)}곳이었다({p_text(seen['군집 p'].min(), config.CLUSTER_PERMUTATIONS - 1)}). 소리 자극에서는 {len(heard)}곳, 최대 {heard['가장 큰 차이(μV)'].abs().max():.1f} μV로 작았다. 따라서 뒤통수의 반응에는 시각 반응이 포함되어 있다고 판단하였다."
    )
    r.table(
        "뒤통수 첫 봉우리의 잠복기와 크기",
        ["자극", "뒤통수", "잠복기(ms)", "95% 신뢰구간(ms)", "크기(μV)", "SME(μV)"],
        [
            [
                v["자극"],
                v["뒤통수"],
                number(v["잠복기(ms)"], 0),
                f"{v['잠복기 95% 하한']:.0f} ~ {v['잠복기 95% 상한']:.0f}",
                number(v["봉우리 크기(μV)"], 1),
                number(v["SME(μV)"], 1),
            ]
            for _, v in latency.iterrows()
        ],
        center=(1, 2, 3, 4, 5),
    )
    r.note(
        f"잠복기는 전체 시행을 평균한 파형에서 50~150 ms의 가장 큰 봉우리로 정하였고, 신뢰구간은 시행을 {config.LATENCY_BOOTSTRAP:,}번 다시 뽑아 구하였다. 크기와 SME는 잠복기와 따로 추정하였다. 시행을 절반으로 나누어 한쪽에서 정한 봉우리 시각의 앞뒤 10 ms 평균을 나머지 절반에서 재고, 바꾸어 한 번 더 하였다. 같은 자료에서 가장 큰 곳을 골라 재면 크기가 부풀려지기 때문이다. 반대쪽은 자극이 나온 시야의 반대쪽 뒤통수를 뜻한다."
    )
    r.h2("4.3 필요한 시행 수와 전처리의 영향")
    r.figure("평균한 시행 수와 SNR (부호 교대 방식, 점은 실제 값, 점선은 이론)", "03_시행수", 84)
    r.p(
        f"SNR은 시행 수에 비례하여 커졌다. 잡음이 1/N로 준다는 이론과 잘 맞았으며(결정계수 R² {needed.iloc[:, 1].min():.2f} 이상, 1이면 완전히 일치), SNR 10 dB에는 약 {needed.iloc[:, 2].min():.0f}~{needed.iloc[:, 2].max():.0f}시행이 필요하였다."
    )
    kinds = processing["전처리"].drop_duplicates()
    side = {k: g.set_index("전처리") for k, g in processing.groupby("자극", sort=False)}
    r.table(
        "전처리에 따른 SNR의 차이 (시행 간 분산 방식, 기본 대비 dB, 괄호는 95% 신뢰구간)",
        ["전처리", *side],
        [
            [
                k,
                *[
                    f"{number(g.loc[k, 'SNR(dB)'], 1)} dB (기준)"
                    if k == kinds.iloc[0]
                    else f"{number(g.loc[k, '기본과의 차이(dB)'], 2)} ({number(g.loc[k, '95% 하한'], 2)} ~ {number(g.loc[k, '95% 상한'], 2)})"
                    for g in side.values()
                ],
            ]
            for k in kinds
        ],
        [2.4, 2.5, 2.5],
        center=(1, 2),
    )
    gain = -processing.loc[processing["전처리"] == "ICA 없음", "기본과의 차이(dB)"]
    r.p(
        f"눈과 심장 성분을 제거하면 SNR이 {gain.min():.1f}~{gain.max():.1f} dB 높아졌다. 깜빡임이 있는 시행을 버리는 방법은 시행 수가 줄어 이득이 뚜렷하지 않았다. SNR은 잡음의 정의에 따라서도 달라진다. 3장의 {read('02_봉우리').iloc[0, 0]:.2f} Hz 봉우리는 정의를 바꾸면 "
        f"{spectral['SNR(dB)'].min():.1f}~{spectral['SNR(dB)'].max():.1f} dB였으므로, SNR을 보고할 때는 계산식을 함께 적어야 한다."
    )


# ---------------------------------------------------------------- 5장
def brain_state(r: Report) -> None:
    main, tests, background = read("04_주가설").iloc[0], read("04_대역별검정"), read("04_배경보정", 0)
    robust, classify, drift = read("04_방법비교"), read("04_상태분류"), read("04_sample_변화", 0)
    state = classify.set_index(["특징", "사람별 보정"])["평균 정확도(%)"]
    r.h1("5. 뇌파의 상태 분석")
    r.terms(
        [
            ["알파파", "Alpha rhythm", "8~13 Hz의 뇌파. 눈을 감고 쉴 때 뒤통수에서 커지는 것이 잘 알려져 있다[8]"],
            ["PSD, 1/f 배경", "Power Spectral Density, Aperiodic component", "주파수별 신호의 세기와, 리듬이 없어도 나타나는 바탕 파워"],
            ["O1, Oz, O2", "Occipital electrodes", "국제 표준 위치에 따른 뒤통수의 왼쪽, 가운데, 오른쪽 전극"],
            ["효과 크기 d_z", "Cohen's d for paired samples", "사람별 차이의 평균을 표준편차로 나눈 값. 보통 0.8 이상이면 크다고 본다"],
            ["새로운 사람 검증", "Group K-fold cross-validation", "시험할 사람을 학습에서 완전히 빼고 정확도를 재는 방법"],
            ["대체 신호", "Surrogate data", "주파수 구성은 실제와 같지만 상태 변화는 없도록 만든 가짜 신호"],
        ]
    )
    r.h2("5.1 방법과 설정")
    r.p(
        "상태를 분석하려면 실제 상태가 무엇이었는지 알 수 있어야 한다. sample 자료에는 상태의 기록이 없으므로, 눈을 뜨고 쉰 1분과 눈을 감고 쉰 1분이 표시된 109명의 자료[16]를 사용하였다. "
        "결과를 보기 전에 주 가설을 '눈을 감으면 뒤통수의 알파 파워가 커진다'로 정하였다. 사람마다 전압의 크기가 다르므로 식 (5)와 같이 같은 사람 안의 비율을 비교하였다."
    )
    r.equation(r"d_i = \log_{10}P_{\alpha,i}^{\mathrm{closed}} - \log_{10}P_{\alpha,i}^{\mathrm{open}}")
    r.h2("5.2 눈 뜸과 눈 감음의 차이")
    r.figure("눈 뜸과 눈 감음의 뒤통수 PSD와 사람별 변화", "04_눈뜸감음")
    r.p(
        f"눈을 감으면 뒤통수의 알파 파워가 {10 ** main['평균 차이']:.1f}배가 되었다(95% 신뢰구간 {10 ** main['95% 하한']:.1f}~{10 ** main['95% 상한']:.1f}배). {up(main)}에서 커졌으며 효과 크기는 {main['d_z']:.2f}였다({p_text(main['순열 p'], N)}). "
        f"1/f 배경을 제외하여도 알파 봉우리가 {background.iloc[1]['평균 차이']:.1f} dB 높아졌으므로, 전체 파워가 커져서 생긴 결과가 아니다."
    )
    r.figure("눈을 감았을 때의 대역별 파워 변화 (붉은색은 증가)", "04_변화지도", 94)
    r.table(
        "영역과 대역별 변화",
        ["영역", "대역", "감음 ÷ 뜸(배)", "효과 크기 d_z", "증가한 사람(%)", "Holm 보정 p"],
        [
            [v["영역"], v["대역"], number(v["배"], 2), number(v["d_z"], 2), number(v["0보다 큰 비율(%)"], 0), number(v["Holm p"], 3)]
            for _, v in tests.iterrows()
        ],
        center=(1, 2, 3, 4, 5),
    )
    r.p("알파는 세 영역에서 모두 커졌고 뒤통수에서 가장 크게 변하였다. 이마의 델타가 줄어든 것에는 눈을 감아 깜빡임이 사라진 영향이 섞였을 수 있다.")
    r.h2("5.3 새로운 사람의 상태 분류")
    r.p(
        "2초 기록만으로 눈을 떴는지 감았는지를 로지스틱 회귀(Logistic regression, 특징을 더해 확률을 구하는 분류 방법)로 맞혔다. 평가에는 사람을 10묶음으로 나누어 한 묶음씩 시험하는 교차 검증(GroupKFold, Group k-fold cross-validation)을 썼으며, 시험할 사람은 학습에 사용하지 않았다."
    )
    r.figure("새로운 사람의 분류 정확도 (점 하나가 한 사람)", "04_상태분류", 64)
    kinds = classify["특징"].drop_duplicates()
    r.table(
        "특징별 분류 정확도 (우연 50%)",
        ["특징", "보정하지 않음(%)", "사람별 평균을 뺌(%)"],
        [[k, number(state[(k, "안 함")], 1), number(state[(k, "함")], 1)] for k in kinds],
        [3, 2, 2],
        center=(1, 2),
    )
    r.p(
        "사람별 평균을 빼는 보정에는 그 사람의 눈 뜸과 눈 감음 기록이 모두 필요하다. 64채널 모델은 정확도가 가장 높으나 깜빡임과 같은 눈 신호도 이용할 수 있다. 뇌의 상태를 구별하였다는 근거로는 뒤통수 알파 하나를 쓴 모델이 더 알맞다."
    )
    r.h2("5.4 신뢰성 확인과 시간에 따른 변화")
    r.table(
        "계산 방법별 알파 증가",
        ["방법", "사람 수", "감음 ÷ 뜸(배)", "효과 크기 d_z", "증가한 사람(%)"],
        cells(robust, dict(zip([robust.columns[0], "n", "배", "d_z", "0보다 큰 비율(%)"], [None, 0, 2, 2, 0]))),
        [3.6, 1, 1.4, 1.4, 1.5],
        center=(1, 2, 3, 4),
    )
    r.p(
        f"계산 방법을 바꾸어도 증가는 {robust['배'].min():.1f}~{robust['배'].max():.1f}배로 유지되었다. 다만 모든 사람이 눈 뜸을 먼저 하였으므로 시간이 지나며 졸려진 영향은 분리할 수 없다."
    )
    r.p(
        f"sample 자료에서는 알파가 시간에 따라 변하는지를 대체 신호 {config.SURROGATES}개와 비교하였다. 실제 변동은 {drift.iloc[0, 0]:.2f}로 대체 신호의 중앙값 {drift.iloc[0, 1]:.2f}보다 컸다({p_text(drift.iloc[0, 2], config.SURROGATES)}). 알파의 세기가 변하였다는 뜻이지만, 상태의 기록이 없으므로 집중이나 졸림과 같은 이름은 붙이지 않았다."
    )


# ---------------------------------------------------------------- 6장
def flicker(r: Report) -> None:
    main, again, by_freq = read("05_주검정"), read("05_재현", 0), read("05_주파수별증가", 0)
    decode, versus, settings, course = read("05_판별"), read("05_방법간검정", 0), read("05_설정비교", 0), read("05_시간경과검정", 0)
    own = decode[(decode["후보"] == "적응 구간에서 잰 값") & (decode["길이(초)"] == 4)].set_index("방법").loc[["파워", "CCA", "필터뱅크 CCA"]]
    book = decode[decode["후보"] == "설명서 값"].set_index("방법")
    first = main.iloc[0]
    r.h1("6. SSVEP와 시각 자극에 따른 변화")
    r.terms(
        [
            [
                "SSVEP",
                "Steady-State Visual Evoked Potential, 정상상태 시각 유발 전위",
                "일정한 빠르기로 깜빡이는 자극을 볼 때 뒤통수에서 같은 주파수로 나타나는 반응[11]",
            ],
            ["SNR", "Signal-to-Noise Ratio, 신호 대 잡음비", "이 장에서는 자극 주파수의 파워를 이웃 주파수의 파워로 나눈 값"],
            ["점멸, 휴식", "Flicker, Rest", "자극이 깜빡인 구간과 그 직전에 쉬는 구간. 각각 4초를 사용하였다"],
            ["기본 주파수, 고조파", "Fundamental, Harmonic", "자극과 같은 주파수(1f)와 그 2배, 3배의 주파수(2f, 3f)"],
            [
                "CCA",
                "Canonical Correlation Analysis, 정준상관분석",
                "여러 채널을 섞은 신호와 후보 주파수의 사인파가 가장 비슷해지는 정도를 구하는 방법",
            ],
            ["필터뱅크 CCA", "Filter Bank CCA, FBCCA", "신호를 여러 주파수 띠로 나누어 CCA를 구한 뒤 합하는 방법. 고조파까지 이용한다[13]"],
            ["적응 구간", "Adaptation period", "본 실험 전에 자극을 미리 보여 준 구간"],
        ]
    )
    r.h2("6.1 방법과 설정")
    r.p(
        "식 (6)과 같이 자극 주파수 f의 파워 P를 이웃 주파수의 평균 파워 Q로 나누어 SNR을 구하였다. SSVEP는 좁은 주파수에 모이고 잡음은 넓게 퍼지기 때문이다. T는 구간의 길이인 4초이고, 이웃은 ±0.5, ±0.75, ±1 Hz이다."
    )
    r.equation(
        r"\mathrm{SNR}(f) = \dfrac{P(f)}{Q(f)}, \qquad Q(f) = \dfrac{1}{6}\sum_{k=2}^{4}\left[P\left(f-\dfrac{k}{T}\right)+P\left(f+\dfrac{k}{T}\right)\right]"
    )
    r.p(
        "직전 휴식 구간도 같은 주파수로 재었다. 알파파처럼 원래 큰 주파수를 자극의 반응으로 잘못 판단하지 않기 위해서이다. 한 사람의 여러 시행은 서로 독립이 아니므로, 720시행을 사람별로 평균한 11개의 값으로 검정하였다."
    )
    r.h2("6.2 자극 주파수의 반응")
    r.figure("자극별 SNR 스펙트럼 (주황 점선은 자극 주파수와 그 2배)", "05_주파수별스펙트럼")
    r.table(
        "점멸과 휴식의 비교",
        ["비교", "비율(배)", "효과 크기 d_z", "증가한 사람(%)", "순열 p", "Holm 보정 p"],
        cells(main, dict(zip([main.columns[0], "배", "d_z", "0보다 큰 비율(%)", "순열 p", "Holm p"], [None, 2, 2, 0, 4, 4]))),
        [2.6, 1.1, 1.3, 1.4, 1.1, 1.3],
        center=(1, 2, 3, 4, 5),
    )
    r.p(
        f"봉우리는 자극의 주파수를 따라 이동하였다. 뒤통수의 기본 주파수 SNR은 휴식의 {first['배']:.1f}배였고(95% 신뢰구간 {2 ** first['95% 하한']:.1f}~{2 ** first['95% 상한']:.1f}배), {up(first)}에서 커졌다. 2배 주파수에서는 모든 사람에서 커졌다. 증가량은 이마보다 뒤통수에서 컸다."
    )
    r.bullets(
        [
            f"첫 기록만 사용하면 {again.iloc[0]['배']:.1f}배, 나머지 37회 기록만 사용하면 {again.iloc[2]['배']:.1f}배였다({p_text(again.iloc[2]['순열 p'], N)}). 같은 사람들의 다른 기록에서도 결과가 반복되었다.",
            f"SNR의 계산 설정을 바꾼 {len(settings)}가지에서 {settings['배'].min():.1f}~{settings['배'].max():.1f}배였다.",
            f"주파수별 증가는 {by_freq['평균 증가(배)'].min():.1f}배({by_freq['평균 증가(배)'].idxmin()})에서 {by_freq['평균 증가(배)'].max():.1f}배({by_freq['평균 증가(배)'].idxmax()})였으나, 11명의 자료로는 주파수 사이의 차이를 확인하지 못하였다.",
        ]
    )
    r.h2("6.3 시간에 따른 변동")
    r.figure("자극 주파수의 SNR과 알파 파워의 시간 경과 (회색은 점멸 5초)", "05_시간경과", 92)
    r.p(
        f"자극이 깜빡이는 동안 자극 주파수의 SNR은 휴식의 {2 ** course.iloc[0]['평균 차이']:.1f}배로 커졌다({p_text(course.iloc[0]['순열 p'], N)}). 반대로 자극 주파수 근처를 제외한 알파 파워는 {2 ** course.iloc[1]['평균 차이']:.2f}배로 줄었다({p_text(course.iloc[1]['순열 p'], N)}). "
        "자극을 보면 같은 주파수의 반응은 커지고 쉬는 상태의 알파파는 줄어드는 것이다. 앞의 비율과 다른 이유는 시간 변화를 보기 위해 1초 창을 사용하였기 때문이다."
    )
    r.h2("6.4 자극 주파수의 판별")
    r.p(
        "뇌파만 보고 다섯 자극 가운데 무엇을 보았는지를 맞혔다. 세 방법 모두 학습이 필요 없다. 혼동행렬(Confusion matrix)은 실제 자극과 맞힌 답을 표로 나타낸 것이며, 대각선이 정답이다."
    )
    r.figure("구간 길이별 정확도, 사람별 정확도, 혼동행렬", "05_판별")
    r.table(
        "4초 구간의 판별 정확도 (우연 20%)",
        ["방법", "평균(%)", "95% 신뢰구간(%)", "가장 낮은 사람(%)", "가장 높은 사람(%)", "설명서 주파수를 쓸 때(%)"],
        [
            [
                k,
                number(v["평균 정확도(%)"], 1),
                f"{v['95% 하한']:.1f} ~ {v['95% 상한']:.1f}",
                number(v["가장 낮은 사람"], 1),
                number(v["가장 높은 사람"], 1),
                number(book.loc[k, "평균 정확도(%)"], 1),
            ]
            for k, v in own.iterrows()
        ],
        [1.5, 1, 1.6, 1.5, 1.5, 1.8],
        center=(1, 2, 3, 4, 5),
    )
    r.p(
        f"두 CCA는 파워보다 정확하였으나(Holm 보정 p {versus.iloc[0]['Holm p']:.3f}, {versus.iloc[1]['Holm p']:.3f}), 두 CCA 사이의 차이는 확인하지 못하였다({p_text(versus.iloc[2]['순열 p'], N)}). 실제 자극의 주파수는 설명서의 값보다 조금 낮아, 설명서 값을 그대로 쓰면 정확도가 크게 떨어졌다. "
        "그래서 후보 주파수를 적응 구간에서 재어 보정하였으며, 시험할 시행의 정답은 사용하지 않았다."
    )
    r.p(
        "본 자료의 자극은 제자리에서 깜빡이는 상자이다. 물체가 움직이는 속도나 방향에 대한 반응은 이 자료로 확인할 수 없다. 자극의 위치에 따른 변화는 4.2에 제시하였다."
    )


# ---------------------------------------------------------------- 7장
def anomaly(r: Report) -> None:
    found, scores, improved = read("06_성능", 0), read("06_방법비교"), read("06_보완")
    causes, usage, options, rates = read("06_원인", 0)["구간 수"], read("06_분석영향", 0), read("06_설정비교", 0), read("06_비율비교")
    windows = len(read("06_구간별결과"))
    auc = found.loc["AUC"]
    r.h1("7. Isolation Forest를 이용한 이상 구간 탐지")
    r.terms(
        [
            ["Isolation Forest", "Isolation Forest, 고립 숲", "자료를 무작위로 계속 나눌 때 빨리 혼자 남는 값을 이상으로 보는 비지도학습 방법[10]"],
            ["비지도학습", "Unsupervised learning", "정답을 알려 주지 않고 자료의 구조만으로 배우는 방법"],
            ["EOG", "Electrooculography, 안전도", "눈 옆에서 잰 전기 신호. 이 장에서는 깜빡임의 정답으로만 사용하였다"],
            ["첨도", "Kurtosis", "평소에는 작다가 가끔 크게 튀는 정도. 깜빡임이 있으면 커진다"],
            ["AUC", "Area Under the ROC Curve", "깜빡임 구간의 점수가 다른 구간보다 높을 확률. 0.5는 우연과 같고 1은 완벽한 구분이다"],
            ["AP", "Average Precision, 평균 정밀도", "점수가 높은 순서로 고를 때의 정밀도를 평균한 값"],
            ["정밀도, 재현율", "Precision, Recall", "고른 구간 중 실제 깜빡임의 비율, 전체 깜빡임 중 찾아낸 비율"],
            ["LOF", "Local Outlier Factor, 국소 이상치 요인", "가까운 이웃보다 얼마나 외딴 곳에 있는지로 이상을 찾는 방법"],
            ["마할라노비스 거리", "Mahalanobis distance", "특징 사이의 상관을 고려하여 평균에서 떨어진 정도를 잰 거리"],
        ]
    )
    r.h2("7.1 방법과 설정")
    r.p(
        f"깜빡임을 제거하지 않은 신호를 1초 구간 {windows}개로 나누었다. 구간마다 전압 폭의 평균과 최댓값, 표준편차, 첨도, 느린 파워(1~4 Hz), 빠른 파워(30~58 Hz)의 6개 특징을 구하였다. "
        "이상 점수 s는 식 (7)과 같다. h(x)는 구간 x가 혼자 남을 때까지 나눈 횟수, c(n)은 그 횟수의 평균적인 값이다. 1에 가까울수록 이상하다."
    )
    r.equation(r"s(x) = 2^{-E[h(x)]\,/\,c(n)}")
    r.p(
        "나무는 200그루, 나무마다 최대 256개 구간을 사용하였다. 점수가 높은 10%를 이상 구간으로 정하였다. EOG는 모델에 넣지 않고 결과를 채점할 때만 사용하였다."
    )
    r.h2("7.2 탐지 결과")
    r.p(
        f"이상 구간은 {causes.sum()}개이며, 원인은 {', '.join(f'{k} {v}개' for k, v in causes.items())}로 나뉘었다. 근육 전극이 없으므로 근육은 의심으로만 표시하였다. "
        f"깜빡임을 정답으로 한 AUC는 {auc['값']:.2f}(95% 신뢰구간 {auc['95% 하한']:.2f}~{auc['95% 상한']:.2f})로 우연보다 높았다({p_text(auc['p'], shifts(windows))})."
    )
    r.figure("이상 구간과 이상 점수 (색은 사후에 확인한 원인)", "06_이상구간")
    r.h2("7.3 다른 방법과의 비교")
    r.table(
        "깜빡임 탐지 성능의 비교",
        ["방법", "AUC", "95% 신뢰구간", "AP", "상위 10% 정밀도(%)", "뒤쪽 40% 시간의 AUC"],
        [
            [
                v["방법"],
                number(v["AUC"], 2),
                f"{v['95% 하한']:.2f} ~ {v['95% 상한']:.2f}",
                number(v["AP"], 2),
                number(v["상위 10% 정밀도(%)"], 0),
                number(v["뒤 40% AUC (앞 60%로 학습)"], 2),
            ]
            for _, v in scores.iterrows()
        ],
        [2.2, 0.8, 1.5, 0.8, 1.6, 1.7],
        center=(1, 2, 3, 4, 5),
    )
    r.note("z는 평소 값(중앙값)에서 떨어진 정도를 흩어진 정도로 나눈 값이다. 마지막 열은 앞쪽 60% 시간에서 배우고 뒤쪽 40% 시간에서 평가한 결과이다.")
    r.p(
        "깜빡임만 찾는다면 전압 폭의 최댓값 하나를 사용하는 방법이 Isolation Forest보다 정확하였다. 깜빡임은 전압이 크게 변하는 잡음이므로 단순한 기준으로도 충분하기 때문이다. Isolation Forest의 장점은 원인을 미리 정하지 않아도 된다는 점이다."
    )
    r.h2("7.4 근육과 전극 잡음 (모의 자료)")
    r.p(
        "근육과 전극 잡음은 정답이 없으므로, 정상 구간에 잡음을 만들어 넣고 찾아내는 비율을 확인하였다. 채널을 평균한 특징은 한 채널만의 고장을 거의 찾지 못하였다. 이를 보완하기 위해 채널마다 평소 값과 비교하는 특징으로 두 번째 모델을 만들었다."
    )
    r.table(
        "특징에 따른 탐지 비율",
        ["항목", "채널 평균 특징", "채널별 기준 특징", "두 모델을 합침"],
        cells(improved, dict(zip(improved.columns, [None, 0, 0, 0]))),
        [3, 1.6, 1.6, 1.6],
        center=(1, 2, 3),
    )
    r.p(
        "채널별 특징을 더하면 채널 끊김과 약한 근육 잡음을 찾을 수 있었으나 실제 깜빡임은 덜 찾게 되었다. 약점을 확인한 뒤에 만든 특징이므로 이 결과는 탐색적인 것이다."
    )
    r.h2("7.5 분석에 주는 영향과 설정의 영향")
    r.p(
        f"EEG 001~020의 델타 파워는 {usage.iloc[0, 0]:.1f} μV²에서, 이상 구간을 제외하면 {usage.iloc[1, 0]:.1f} μV², ICA로 제거하면 {usage.iloc[2, 0]:.1f} μV²가 되었다. 깜빡임은 자료를 버리지 않는 ICA로 제거하고, 이상 구간 탐지는 ICA가 다루지 못하는 잡음을 확인하는 데 쓰는 것이 알맞다."
    )
    r.p(
        f"구간 길이, 채널, 나무 수, 특징을 바꾼 {len(options)}가지 설정에서 AUC는 {options['AUC'].min():.2f}~{options['AUC'].max():.2f}였다. 이상 구간의 비율을 {rates.iloc[0, 0]:.0f}%에서 {rates.iloc[-1, 0]:.0f}%로 높이면 재현율은 {rates.iloc[0]['재현율(%)']:.0f}%에서 "
        f"{rates.iloc[-1]['재현율(%)']:.0f}%로 커지고 정밀도는 {rates.iloc[0]['정밀도(%)']:.0f}%에서 {rates.iloc[-1]['정밀도(%)']:.0f}%로 낮아졌다. 이 비율은 자료로 정할 수 없으므로 목적에 맞게 정해야 한다."
    )


# ---------------------------------------------------------------- 8장
def conclusion(r: Report, test_line: str) -> None:
    r.h1("8. 결론과 한계")
    r.h2("8.1 결론")
    r.bullets(
        [
            "**전처리:** EEG 001~020 채널 델타 파워의 대부분은 눈 깜빡임이었다. 심장 신호도 일부 채널에서 시각 반응보다 크게 남아 있었다. 주파수와 반응을 해석하기 전에 두 성분을 먼저 분리해야 한다.",
            "**비교의 필요성:** 소리 자극과 비교하지 않았다면 높은 SNR을 시각 반응의 증거로, 단순한 방법과 비교하지 않았다면 Isolation Forest를 가장 좋은 방법으로 잘못 판단하였을 것이다.",
            "**상태와 자극:** 눈 뜸과 눈 감음, 깜빡이는 자극의 주파수는 뇌파에서 구별되었다. 두 결과 모두 계산 방법을 바꾸어도 유지되었다.",
        ]
    )
    r.h2("8.2 한계")
    r.table(
        "한계와 영향",
        ["한계", "영향"],
        [
            ["2, 3, 4, 7장은 한 사람의 기록", "수치를 다른 사람에게 일반화할 수 없음"],
            ["5장의 모든 사람이 눈 뜸을 먼저 수행", "순서와 졸림의 영향을 분리할 수 없음. 집중이나 질환을 판정하는 근거로 쓸 수 없음"],
            ["6장은 11명", "주파수나 판별 방법 사이의 작은 차이를 확인하기 어려움"],
            ["심전도와 근전도 전극이 없음", "심장 박동의 시점은 자기 센서로 추정하였고, 근육 잡음은 의심까지만 표시함"],
            ["7장의 근육과 전극 잡음은 모의 자료", "실제 잡음에서는 탐지 비율이 다를 수 있음"],
        ],
        [3.4, 5],
    )
    r.h2("8.3 재현성 확인")
    r.table(
        "실행 환경과 검사",
        ["항목", "내용"],
        [
            ["자동 테스트", test_line],
            [
                "실행 환경",
                f"{platform.system()}, Python {platform.python_version()}, "
                + ", ".join(f"{p} {version(p)}" for p in ("mne", "numpy", "scipy", "pandas", "scikit-learn", "matplotlib")),
            ],
            ["전체 실행", "run_all.py가 노트북 00~07을 새 커널에서 순서대로 실행하고 results/실행기록.csv에 기록"],
        ],
        [1.5, 8],
    )
    r.h2("8.4 참고 자료")
    r.references(REFERENCES)
