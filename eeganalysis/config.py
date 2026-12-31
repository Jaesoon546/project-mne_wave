"""분석 설정과 그 근거. 숫자를 바꾸려면 이 파일만 고치면 됩니다.

[n]은 요약 보고서의 참고문헌 번호입니다. "비교 실험"은 다른 값으로도 결과가 유지되는지 확인한 노트북입니다.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
FIGURES = RESULTS / "figures"

AUTHOR, REPORT_DAY = "박재순", "2026. 12. 31."  # 보고서에 적는 작성자와 날짜

# ---- 난수 시드 ----
SEED = 20261231  # 검정, 신뢰구간, Isolation Forest
ICA_SEED = 0  # 결과에 쓰는 FastICA의 시작값
ICA_SEEDS = range(1, 21)  # 안정성을 볼 때 바꿔 보는 FastICA의 시작값 20개 [3]
FOREST_SEEDS = range(20)  # Isolation Forest의 시작값을 바꿔 볼 때

# ---- 반복 횟수. 분석마다 계산량이 달라 횟수도 다릅니다. ----
BOOTSTRAP = 5000  # 사람·8초 묶음을 다시 뽑는 신뢰구간 (기본)
PERMUTATIONS = 5000  # 사람별 차이의 부호 뒤집기 (기본). p의 최솟값은 1/5001입니다.
EOG_SHIFTS = 1000  # 01 성분과 EOG의 우연 상관
HEART_SHIFTS = 200  # 01 심장 박동 평균의 우연 기준
PEAK_BOOTSTRAP = 1000  # 02 봉우리와 배경 지수
CHANNEL_FLIPS = 1000  # 03 채널별 유발 반응 (59개 채널의 최댓값 분포)
CLUSTER_PERMUTATIONS = 2000  # 03·04 군집 순열 검정. p의 최솟값은 1/2000입니다.
TRIAL_DRAWS = 200  # 03 시행 수마다 다시 뽑기
SNR_BOOTSTRAP = 1000  # 03 전처리 비교
LATENCY_BOOTSTRAP = 2000  # 03 잠복기
SURROGATES = 500  # 04 대체 신호
BAND_BOOTSTRAP = 1000  # 04·05 그림의 음영
RISE_BOOTSTRAP = 2000  # 05 반응이 절반까지 커지는 시각
BLOCK_BOOTSTRAP = 2000  # 06 10초 묶음
ALPHA = 0.05

# ---- 전처리와 ICA (비교 실험: 01) ----
ICA_BAND = (1.0, 40.0)  # 1~2 Hz 고역 통과가 ICA 잡음 제거에 좋았다는 보고 [2]
WIDE_BAND = (0.5, 100.0)  # 근육 신호는 20~80 Hz가 크므로 [9] PSD·이상 탐지에는 넓게 남깁니다.
ERP_BAND = (0.5, 40.0)
FIRST_CHANNELS = 20  # 과제 예시 코드의 [:20]. 위치가 아니라 번호 순서로 앞의 20개(EEG 001~020)입니다.
EOG_LIMIT = 0.4  # 성분과 EOG의 절대상관
HEART_LIMIT = 3.0  # 박동에 맞춘 평균 폭(성분의 표준편차 단위)

# ---- 스펙트럼 (비교 실험: 02, 03) ----
WELCH_SECONDS = 4.0  # 간격 0.25 Hz. 알파 봉우리(폭 약 2 Hz)를 8칸으로 봅니다 [4]
BANDS = {"델타": (1, 4), "세타": (4, 8), "알파": (8, 13), "베타": (13, 30), "감마": (30, 45)}
APERIODIC_RANGE = (2.0, 40.0)  # 1/f 배경을 맞추는 범위 [5]

# ---- VEP (비교 실험: 03) ----
EPOCH = (-0.2, 0.5)
VEP_WINDOW = (0.05, 0.30)

# ---- SSVEP (비교 실험: 05) ----
NOMINAL = (6.66, 7.50, 8.57, 10.00, 12.00)  # 자료 설명서의 다섯 주파수 [12]
REST_SECONDS, STIM_SECONDS = (-4.4, -0.4), (0.4, 4.4)  # 앞뒤 0.4초는 시작·끝 반응을 피하려고 뺍니다.
SNR_NEIGHBORS = (2, 3, 4)
SSVEP_BACK = ("O1", "Oz", "O2")

# ---- 이상 구간 (비교 실험: 06) ----
WINDOW_SECONDS = 1.0  # 눈 깜빡임(약 0.2~0.4초)이 한 구간에 들어가는 길이
N_TREES, SUBSAMPLE = 200, 256  # 원 논문의 기본값은 100그루·256개 [10]
FLAG_RATE = 0.10
