# EEG 데이터 분석

FastICA 채널 시각화, PSD, SNR, 뇌파 상태, SSVEP, Isolation Forest 이상 구간 탐지를 차례로 분석합니다. 과제마다 **질문, 방법을 고른 근거, 결과, 다른 설정에서도 유지되는지, 한계**를 적었습니다. 결론만 보려면 [`results/요약보고서.pdf`](results/요약보고서.pdf)를 여세요.

## 주요 결과

| 과제 | 결과 | 확인한 방법 |
|---|---|---|
| FastICA | EEG 001~020(번호 순서로 앞의 20개)의 깜빡임 폭 33.0 → 7.2 μV | 앞 절반에서 배워 뒤 절반에서 평가, 시작값 20개(제거한 세 성분의 두피 분포 일치 최소 0.958) |
| PSD | 뒤통수 7.75 Hz에 배경보다 11.3 dB 높은 봉우리 | 계산법 7가지, 자극 반응을 뺀 뒤에도 유지 |
| SNR | 시각 반응은 12~13번 평균하면 10 dB | 이론식과 비교, 부호 뒤집기 검정 |
| 뇌파 상태 | 눈을 감으면 뒤통수 알파 5.7배 (109명 중 107명 증가) | 순열 검정, Holm 보정, 처음 보는 사람으로 분류 |
| SSVEP | 자극 주파수의 SNR이 휴식의 4.1배 (11명 중 9명 증가, p = 0.0052) | 기록을 나눠 재현, 설정 6가지 |
| 이상 구간 | 깜빡임 AUC: Isolation Forest 0.88, 단순 전압 폭 기준 0.97 | 대안 4가지, 모의 잡음 |

![사람별 SSVEP 반응](results/figures/05_사람별SNR.png)

## 설치와 실행 (Windows)

1. Python 3.13을 설치합니다(python.org, 첫 화면에서 "Add python.exe to PATH" 체크). 이미 있으면 넘어갑니다.
2. 압축을 풀고, `EEG_분석용` 폴더의 주소창에 `cmd`를 입력해 명령창을 엽니다.
3. 아래를 한 줄씩 실행합니다.

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks
```

4. `00`번부터 차례로 엽니다. **01번이 저장한 ICA를 02·03·04·06번이 읽으므로** 순서를 지켜 주세요.

한 번에 실행하려면 마지막 줄 대신 `python run_all.py`를 씁니다. 리눅스 서버에서 약 7분(`results/실행기록.csv`), 깃허브의 Windows 서버에서 약 12분 걸렸습니다. 가장 오래 걸리는 것은 ICA를 여러 번 반복하는 01번입니다. 설치한 버전이 맞지 않으면 `requirements-lock.txt`(실행을 확인한 버전)로 설치합니다.

뇌파 FIF 파일(약 128MB)은 처음 한 번 자동으로 내려받습니다. 이미 있으면 `data/sample_audvis_meg.fif`로 넣거나 `set EEG_SAMPLE_FIF=파일경로`로 알려 줍니다. 05·07번과 테스트는 이 파일 없이도 실행됩니다.

두 번 실행해 비교하니 결론과 거의 모든 값이 같았고, ICA를 절반 자료로 다시 배운 표만 소수 첫째 자리에서 0.1쯤 달랐습니다. 컴퓨터의 계산 순서 차이 때문으로 보입니다.

### 도커로 실행

```
docker build -t eeg-analysis .
docker run --rm -v "%cd%/results:/app/results" eeg-analysis
```

`%cd%`는 Windows 명령창에서 현재 폴더를 뜻합니다. macOS와 리눅스에서는 `$(pwd)`로 바꿉니다.

### 문제가 생기면

- 실행 기록은 `results/run.log`에 남습니다. 실패한 노트북은 멈춘 상태 그대로 `results/실패_번호.ipynb`로 저장되고, 원래 노트북은 바뀌지 않습니다.
- 내려받은 파일은 SHA-256으로 원본과 같은지 확인합니다. 다르면 지우고 다시 받으라고 알려 줍니다.

PDF는 Windows에 들어 있는 Edge(또는 Chrome)로 만듭니다. 찾지 못하면 `results/요약보고서.html`을 열어 PDF로 인쇄하면 됩니다.

## 노트북

| 번호 | 과제 | 질문 |
|---|---|---|
| 00 | 자료 품질 검사 | 믿고 쓸 수 있는 채널과 기록은 무엇인가 |
| 01 | FastICA 채널 시각화 | 깜빡임은 얼마나 줄고 뇌파는 얼마나 지켜지는가 |
| 02 | PSD | 어느 주파수가 어디에서 강한가 |
| 03 | SNR | 시각 반응은 잡음보다 얼마나 크고, 몇 번 평균해야 하는가 |
| 04 | 뇌파 상태 | 뇌파만 보고 눈 뜸과 눈 감음을 구별할 수 있는가 (109명) |
| 05 | SSVEP | 깜빡이는 자극을 뇌파가 같은 주파수로 따라가는가 (11명, 48회 기록) |
| 06 | Isolation Forest | 정답 없이 이상 구간을 찾을 수 있고, 간단한 방법보다 나은가 |
| 07 | 테스트와 보고서 | CSV를 모아 PDF 만들기 |

## 폴더

| 폴더·파일 | 내용 |
|---|---|
| `eeganalysis/config.py` | **주요 설정값과 그 근거** |
| `eeganalysis/` | `dataio` 자료 읽기, `signals` 전처리·PSD·유발 반응, `cleaning` 깜빡임 제거 비교, `stats` 검정·신뢰구간, `classify` 사람 단위 분류, `ssvep`, `anomaly`, `plots`, `report` 보고서 틀, `report_body` 보고서 본문 |
| `tests/` | 정답을 아는 신호와 잘못된 입력으로 계산을 확인합니다(65개). `python -m pytest tests`. 깃허브에 올릴 때마다 Windows·리눅스·Docker에서 자동으로 돕니다 |
| `results/` | CSV, 그림, 요약 보고서(PDF·HTML), 실행기록 |
| `prepare_data.py` | 첨부 NPZ 두 개를 공개 원자료에서 다시 만드는 코드. 평소에는 실행하지 않아도 됩니다(실행하려면 `pip install wfdb`가 필요합니다) |

## 개인공부

[`study/`](study/README.md)는 과제 제출 뒤에 위의 방법 10가지를 손계산과 직접 구현으로 다시 공부한 노트북입니다. 제출한 분석과는 따로 실행됩니다.

## 자료 파일

| 파일 | 내용 | 모양과 단위 |
|---|---|---|
| `data/sample_audvis_meg.fif` | 한 사람, 4분 38초, 소리·그림 자극 (자동으로 내려받음) | EEG 60채널(불량 1개 포함), 600.6 Hz |
| `data/eyes_open_closed.npz` | 109명의 눈 뜸·눈 감음 | `psd` (사람, 상태, 채널, 주파수) μV²/Hz, `epoch_band` (사람, 상태, 2초 구간, 채널, 대역) μV² |
| `data/ssvep_48sessions.npz` | 11명, 48회 기록 | `기록_raw` (채널, 표본), `기록_gain`으로 나누면 μV, `기록_windows` (시작, 끝, 실제 주파수), 250 Hz |

## 코드로 쓰는 예

```python
import numpy as np
from eeganalysis import dataio, signals

eyes = dataio.load_eyes()
back = dataio.channel_index(eyes["channels"], ["O1", "Oz", "O2"])
alpha = signals.band_power(eyes["freqs"], eyes["psd"][:, :, back], (8, 13)).mean(axis=2)   # (사람, 상태)
print(10 ** np.log10(alpha[:, 1] / alpha[:, 0]).mean())                                    # 약 5.7배
```

## 방법과 비교한 대안

| 과제 | 쓴 방법 | 비교한 대안 |
|---|---|---|
| 1 | FastICA(logcosh, 1~40 Hz) | EOG 회귀, 필터·비선형 함수·알고리즘 8가지 설정, 시작값 20개 |
| 2 | Welch 4초 + 1/f 배경 분리 | 2초·8초, 중앙값, 멀티테이퍼, 다른 재참조, ICA 전 |
| 3 | 부호 교대 SNR + 좌우 군집 검정 | 전처리 바꾸기, 스펙트럼 SNR의 여러 정의 |
| 4 | 같은 사람 안의 알파 비율 | 6가지 계산법, 특징 3종 분류, 상태 변화가 없는 가짜 신호 |
| 5 | 이웃 주파수 SNR, 필터뱅크 CCA | 파워, CCA, 6가지 SNR 설정, 나머지 기록으로 재현 |
| 6 | Isolation Forest | 전압 폭 기준, z점수, LOF, 마할라노비스, 모의 잡음 |

난수 시드와 반복 횟수는 `eeganalysis/config.py` 한곳에 모았습니다. 결과에 쓰는 FastICA의 시드는 0, 안정성 확인은 1~20, 그 밖의 검정·신뢰구간·Isolation Forest는 20261231입니다. 검정마다 실제로 반복한 횟수는 요약보고서 1.2의 표에 있습니다.

계산량은 Welch PSD가 채널 수 C, 표본 수 N, 구간 길이 L에 대해 O(C·N·log L)이고, FastICA가 한 번 반복할 때 O(C²·N), Isolation Forest가 나무 T그루·표본 ψ개로 학습할 때 O(T·ψ·log ψ)입니다. 실제로 가장 오래 걸리는 것은 FastICA를 수십 번 되풀이하는 01번입니다.

## 한계

- 1·2·3·6번은 한 사람의 기록이므로 일반화할 수 없습니다.
- 4번은 눈 뜸과 눈 감음의 구별입니다. 분류는 한 명씩 빼는 LOSO가 아니라 사람을 10묶음으로 나눈 GroupKFold로 평가했습니다. 집중, 이완, 질환의 판정이 아닙니다. 모든 사람이 눈 뜸을 먼저 했습니다.
- 5번은 제자리에서 깜빡이는 자극입니다. 물체의 움직임에 대한 반응이 아닙니다.
- 6번의 근육·전극 잡음 결과는 모의 자료에서 얻었습니다.

## 자료 출처와 개인정보

이 저장소에는 비밀번호나 접속 키가 없고, 파일 위치처럼 PC마다 다른 값은 환경변수(`EEG_SAMPLE_FIF`, `REPORT_BROWSER`, `REPORT_BROWSER_ARGS`)로 받습니다. 공개 자료 속 사람을 다시 알아내려는 시도를 하지 않으며, 다른 사람의 뇌파를 새로 넣을 때는 이름·생년월일 같은 값을 먼저 지우고 `data/`에만 둡니다(`*.fif`는 저장소에 올라가지 않습니다).

모두 이름 없이 번호로 공개된 자료이며, 새로 모은 개인정보는 없습니다.

- MNE sample: OpenNeuro [ds000248](https://openneuro.org/datasets/ds000248), CC0
- EEG Motor Movement/Imagery Dataset 1.0.0: [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/), ODC-BY 1.0. 첨부 NPZ는 109명의 눈 뜸·눈 감음 기록에서 계산한 PSD와 구간별 파워입니다.
- MAMEM SSVEP Database 1.0.0 실험 1: [PhysioNet](https://physionet.org/content/mssvepdb/1.0.0/), ODC-BY 1.0. 첨부 NPZ는 48회 기록에서 채널 7개를 뽑은 것입니다.

논문 목록은 요약 보고서 끝과 `eeganalysis/references.py`에 있습니다.
