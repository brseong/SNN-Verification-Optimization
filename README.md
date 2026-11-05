# TTFS SNN Verification

ETTFS 및 continuous-time LIF TTFS 네트워크의 학습, BC-IBP/CLEB bound,
BnB 정형검증과 논문 실험을 제공합니다. 제출 원고의 사본은
[submissions/neurips-2026](submissions/neurips-2026/README.md)에 있습니다.

## 구조

```text
code/snnverify/
├── verification/  IF·LIF BC-IBP, CLEB, BnB와 검증 계약
├── models/        IF forward, LIF NumPy/Torch forward, convolution
├── training/      ETTFS·LIF 학습, validation tuning, 학습 큐
├── datasets/      데이터 로더, IF bin→continuous time 매핑, 데이터 자산
├── experiments/   논문 실험, 체크포인트 선택, 집계와 구현 감사
└── vendor/        snnTorch와 외부 SMT baseline

code/tests/        데이터 없이 실행하는 회귀검사와 선택적 IF 통합검사
archive/           S4NN 학습 recipe·과거 conversion·Iris 실험과 notebook
code/notebook/     결과 분석과 perturbation-space 그림
results/log/       기존·신규 실행 로그
lat.md/            모델·증명 의무·실험 프로토콜·결과
```

처음 읽을 때는 [코드 안내](code/README.md)의 핵심 파일 순서를 따르세요.
실행 코드는 `code/snnverify` 한 곳에서 관리합니다.

## 설치

Python 3.11 이상을 사용합니다. 기존 연구 환경의 의존성은
[requirements.txt](requirements.txt)에 기록되어 있습니다.
GPU 학습에는 환경에 맞는 PyTorch/CUDA 설치가 필요합니다.

```bash
python -m pip install -r requirements.txt
git submodule update --init external/ETTFS
python -m pip install -e '.[ettfs,ettfs-reference]'
```

SCNN6 suite의 뉴런 컴파일에는 시스템 C++ compiler(`g++`)가 필요합니다.
단일 학습 명령은 `--compile-neurons`를 지정할 때만 컴파일을 사용합니다.

Editable 설치 후에는 실행 위치와 무관하게 저장소의 `data/`, `models/`를
찾습니다. 실행 로그는 `results/log/` 한 곳에 저장하고,
벤치마크 결과는 `results/bench/`를 사용합니다.

체크포인트는 모델 계열별로 `models/` 아래에 나뉩니다
(경로 상수는 `snnverify/paths.py`).

| 폴더 | 내용 |
|---|---|
| `models/if/` | IF NumPy 가중치 (`5_784_10_10/`, `fm_*`, `if_deep_*`) |
| `models/lif/` | LIF 학습 run (`lif_screen_*`, `lif_extend_*`, `lif_deep_*`, `lif_conv_*`, `lif_goltz_*`) |
| `models/ettfs/` | ETTFS 학습 run과 pilot (`ettfs_*`, `pilot_ettfs_*`) |
| `models/legacy_pth/` | 이전 snnTorch `.pth` 모델과 `model_accs.txt` |
| `models/ann/` | ANN 가중치 |

## 실행

공통 진입점은 `snnverify`입니다. `python -m snnverify`로도 실행할 수
있습니다. 각 명령 뒤에 `--help`를 붙이면 옵션을 확인할 수 있습니다.

```bash
# LIF 학습
snnverify train --dataset mnist --hidden 200 --epochs 150

# 완료된 체크포인트를 validation 기준으로 선택
snnverify checkpoints --output results/checkpoint_map.json

# LIF checkpoint coverage 확인 및 width 실험
snnverify lif --suite manifest --checkpoint-map results/checkpoint_map.json
snnverify lif --suite width --checkpoint-map results/checkpoint_map.json

# ETTFS 학습과 검증 (BatchNorm은 검증용 weights/bias로 통합)
snnverify train-ettfs --dataset mnist --hidden 200 --steps 5 --epochs 100
snnverify if --checkpoint models/ettfs/ettfs_mnist_mlp_q5_h200/best.pt --deltas 1 2

# 기존 구조 전체 재훈련 후 각 모델 검증
snnverify ettfs-suite --group mlp --device cuda:6
snnverify ettfs-suite --group scnn6 --device cuda:7

# S4NN 과거 결과 비교용 진입점
snnverify legacy-if --test-type mnist -p example --np \
  --n-hidden-neurons 200 --num-steps 5 --delta-max 1 --num-samples 10
snnverify legacy-if-cross --dataset nmnist --dry-run
snnverify legacy-if-paper cleb --hidden 100 100 --delta 1
```

| 명령 | 역할 |
| --- | --- |
| `train`, `conv` | LIF MLP·convolution 학습 |
| `train-matrix`, `train-queue` | validation tuning과 deep/conv 학습 큐 |
| `lif` | manifest 기반 LIF 실험 suite |
| `if`, `verify-ettfs` | ETTFS checkpoint 검증·통합 가중치 export |
| `train-ettfs`, `ettfs-suite` | ETTFS 직접 학습·전체 구조 재훈련/검증 |
| `legacy-if`, `legacy-if-cross`, `legacy-if-paper` | S4NN 과거 결과 비교 |
| `checkpoints`, `aggregate` | checkpoint 선택과 반복실험 집계 |
| `assets` | 공식 데이터 자산 checksum 확인·준비 |
| `audit-lif`, `legacy-if-filter` | LIF bound 구현 검사·과거 S4NN filter 반례 재현 |

## 검증 및 결과 해석

```bash
python -m pip install pytest mypy
python -m pytest -q
python -m mypy

# 로컬 MNIST 데이터와 pretrained IF weights가 필요한 통합검사
python -m pytest -q -m integration code/tests/test_bnb_ibp.py
```

기본 테스트는 작은 네트워크의 exhaustive oracle, NumPy–Torch forward
일치, decoder·deadline·canonical perturbation·CLEB와 실행 경로를 확인합니다.
정적 타입 검사는 새 CLI, 경로 계약과 통합 event 러너를 대상으로 합니다.

LIF의 soundness와 수치 enclosure는 아직 검토 중이며 결과는 provisional입니다.
IF voltage-margin active-set filter는 joint budget에서 unsound하여 verifier에서
제거했습니다(현재는 모든 픽셀을 탐색). 과거 filter 기반 논문 수치의 해석은
[IF 결과](lat.md/results-if.md)에 기록되어 있습니다.
ETTFS의 구현 차이와 새 실행 계약은 [ETTFS](lat.md/ettfs.md)를 참조하세요.
[모델](lat.md/model.md), [검증](lat.md/verification.md),
[실험](lat.md/experiments.md), [LIF 결과](lat.md/results.md)를 참조하세요.
