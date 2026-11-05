# 코드 읽기 안내

실행·설치 방법은 [루트 README](../README.md)에 있습니다.
소스의 기준은 `snnverify/` 패키지이며 루트에 별도 구현을 두지 않습니다.
회귀검사와 선택적 IF 통합검사는 `tests/`에서 관리합니다.
저장소 루트에서 `python -m pytest -q`로 실행합니다.

## 핵심 파일

| 관심사 | IF | LIF |
| --- | --- | --- |
| First-spike forward | [models/ettfs.py](snnverify/models/ettfs.py) | [models/lif_numpy.py](snnverify/models/lif_numpy.py) |
| 학습용 analytical forward | [ETTFS](snnverify/models/ettfs.py) | [models/lif_torch.py](snnverify/models/lif_torch.py) |
| BC-IBP | [verification/ettfs_bounds.py](snnverify/verification/ettfs_bounds.py) | [verification/lif_bounds.py](snnverify/verification/lif_bounds.py) |
| CLEB | [verification/if_cleb.py](snnverify/verification/if_cleb.py) | [verification/lif_cleb.py](snnverify/verification/lif_cleb.py) |
| 검증 driver | [verification/ettfs_bnb.py](snnverify/verification/ettfs_bnb.py) | [verification/lif_bnb.py](snnverify/verification/lif_bnb.py) |
| 실험 진입점 | `snnverify if`, `ettfs-suite` | `snnverify lif --suite …` |

LIF를 이해하려면 `models/lif_numpy.py`의 forward를 먼저 읽고,
`verification/lif_bounds.py`의 bound, `verification/lif_bnb.py`의 탐색,
`experiments/lif.py`의 실험 기록 순서로 따라가면 됩니다.
학습은 `training/lif.py`, convolution은 `models/convolution.py`와
`training/convolution.py`에서 관리합니다.

## 책임 경계

- `verification/`: bound와 탐색, verdict·method 계약, IF SMT/MILP encoding.
- `models/`: 뉴런 dynamics와 forward, convolution의 dense 표현.
- `training/`: optimizer·loss·checkpoint 저장, tuning과 큐.
- `datasets/`: 원본 데이터 로딩과 TTFS encoding, validation split과 hash.
- `experiments/`: 표본 선택·timeout·재시작·결과 집계.
- `vendor/`: 외부 baseline과 snnTorch. 검증 알고리즘을 찾을 때는 제외합니다.

`paths.py`는 데이터·모델·manifest·로그 위치의 유일한 기준입니다.
실행은 파일 경로 대신 `snnverify` 또는 `python -m snnverify.…`를 사용합니다.

## 논문 실험의 위치

| 실험 | 실행 |
| --- | --- |
| LIF 전체 suite | `snnverify lif --suite all --checkpoint-map …` |
| IF width / budget | `snnverify legacy-if-paper width` / `budget` |
| IF FMNIST / CIFAR | `snnverify legacy-if-paper fmnist` / `cifar` |
| IF event datasets | `snnverify legacy-if-cross --dataset {nmnist,dvs_gesture,dvs_gesture500,cifar10_dvs}` |
| IF multi-hidden | `snnverify legacy-if-paper cleb --hidden 100 100 --delta 1` |
| IF CLEB scaling / sparsity | `snnverify legacy-if-paper cleb-scaling` / `sparsity` |
| IF input distribution | `snnverify legacy-if-paper input-statistics` |
| Reviewer incidence / Δ scaling | `python -m snnverify.experiments.audits.incidence` / `delta_scaling` |
| Reviewer GPU exhaustive | `python -m snnverify.experiments.audits.exact_gpu` |
| Dataset-dependent multilayer IF audit | `python -m snnverify.experiments.audits.multilayer_if` |

ETTFS 학습과 검증의 기준은 `models/ettfs.py`, `training/ettfs.py`,
`verification/ettfs_bounds.py`, `verification/ettfs_bnb.py`입니다.
기존 `if_numpy.py`·`if_verifier.py`·`if_bounds.py`·`if_cleb.py`는
S4NN 과거 결과 비교를 위한 `legacy-*` 명령에서만 사용합니다.
S4NN 학습 recipe는 `archive/s4nn/recipes`에 보존했습니다.

기존 event 러너 4개의 실행 로직은 `experiments/if_cross_dataset.py`로
통합했습니다. 과거 표와 대응하도록 seed·표본 선택·method 설정·JSON 필드는
유지합니다. LIF는 `experiments/manifests/lif_paper.json`을 사용합니다.

S4NN은 Kheradpisheh & Masquelier의 release에서, SMT baseline은
Banerjee et al.의 release에서 가져온 코드입니다. S4NN의 라이선스는
[archive/s4nn/recipes/LICENSE](../archive/s4nn/recipes/LICENSE)에 유지합니다.

LIF의 provisional 상태와 IF filter의 soundness 제한은
[verification.md](../lat.md/verification.md),
[results.md](../lat.md/results.md), [results-if.md](../lat.md/results-if.md)가
기준입니다. 코드 구조 정리는 이론적 soundness 검토의 완료를 의미하지 않습니다.
