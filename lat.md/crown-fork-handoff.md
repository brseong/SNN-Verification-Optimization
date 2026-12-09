# IF 및 LIF CROWN 포크 인계

2026-12-09 KST 기준. 사용자가 직접 두 채팅을 포크하기 전에 정리한 공통 출발점이다. 이번 준비에서는 알고리즘과 실험 설정을 변경하지 않았다.

- [순수 SMT 최적 경계 작업](crown-smt-plan.md)
- [점진적 경계 개선 작업](crown-incremental-plan.md)
- 준비 당시 소스, 환경, 테스트 기록: results/if_crown_fork_prep_20261209/

## 두 작업의 공통 목적

입력 스파이크 시각에서 뉴런의 최초 발화 시각을 직접 둘러싸는 다변수 선형 상·하한을 구하고, 출력 클래스 간 시각 차이부터 역전파하는 CROWN에 사용한다. 양·음수 가중치를 모두 다루며 연속시간 LIF 확장 가능성도 고려한다.

현재 국소 경계의 비교 목적은 입력 박스 중심에서 하한을 최대화하고 상한을 최소화하는 것이다. 목적함수 없이 유일한 최적 선형 경계가 있다고 가정하지 않는다. 이 국소 최적화와 CROWN 전체의 최종 출력 마진 공동 최적화를 구분한다.

S-CROWN은 이미 사용자와 논의한 선행연구다. 이를 새 해결책으로 재소개하거나 스칼라 임계값 경계를 구한 것만으로 다변수 최초 발화 시각 문제가 해결됐다고 쓰지 않는다.

## 실제 IF 의미

기준 구현은 code/snnverify/models/if_numpy.py의 forward다. 새로운 ETTFS 체크포인트와 구별되는 기존 누적 IF 모델이다.

- 입력 시각은 정수 bin이다. 전압은 도착한 스파이크 가중치의 누적합이다.
- 발화 조건은 임계값 초과이며 등호는 발화하지 않는다. 임계값은 100이다.
- 가중 층마다 지연 1을 적용하고 terminal bin으로 clamp한다.
- 동시 도착 입력은 함께 합산한다. 억제 입력이 나중에 도착해도 이미 발생한 최초 발화를 지우지 않는다.
- 출력은 가장 이른 시각의 클래스이며 동률이면 가장 작은 인덱스다.
- 국소 DIRECT_LP는 정수 입력 박스 전체를 감싼다. 입력의 공유 L1 예산은 별도의 입력 선형식 최적화에서 반영된다. 박스와 예산 영역의 최적 경계를 혼동하지 않는다.

## 실제 LIF 의미

권위 문서는 [model.md](model.md), 기준 코드는 code/snnverify/models/lif_numpy.py의 lif_first_spike_layer다.

- reset 없이 첫 스파이크만 다루는 feed-forward 연속시간 모델이다.
- membrane 및 synaptic time constant가 같고 현재 둘 다 1이다. leak 계수와 임계값도 1이다.
- PSP는 alpha(age) = (age / tau_s) exp(-age / tau_s) for age >= 0이며, 음수 age에서는 0이다. peak는 1/e이다.
- 인과적인 입력 prefix별 최초 상승 교차 후보를 principal Lambert W branch로 계산한다.
- 입력 순서를 고정해도 시각 간격에 따라 발화 여부와 시각이 변한다. 입력 사이에도 교차가 발생할 수 있다.
- 입력 레벨 수와 inference deadline은 다르다. 현재 deadline은 10이다.
- deadline 이전에 발화하지 않은 hidden neuron은 activity flag가 false이며 downstream에 스파이크를 전달하지 않는다.
- 앞선 채팅의 단순 지수 감쇠 impulse LIF 예시는 시간 간격의 중요성을 설명하기 위한 별도 모델이다. 실제 저장소 LIF의 수식으로 사용하면 안 된다.
- exp와 Lambert W가 있는 연속시간 LIF까지 일반 SMT의 완전성·종료·정확 최적화를 보장한다고 주장하지 않는다. 수치적 enclosure 의무는 [verification.md](verification.md)에 있다.

## 기준 사례

두 작업은 우선 같은 작은 사례에서 정확도와 시간을 비교한다.

| 항목 | 값 |
|---|---|
| 가중치 | (200, -200) |
| 임계값, 지연, terminal | 100, 1, 4 |
| 국소 입력 | 각 좌표 0, 1, 2, 3, 4인 정수 박스 |
| 비교 위치 | 입력 박스 중심 (2, 2) |
| 실제 함수 | s1 < s2이면 min(s1 + 1, 4), 나머지는 4 |
| 최적 하한 중심값 | 2.5; 한 최적 직선은 1 + 0.75 s1 |
| 최적 상한 중심값 | 4; 한 최적 직선은 상수 4 |

최적 계수는 유일하지 않을 수 있으므로 계수 배열의 일치보다 유효성과 목적값을 비교한다. 기존 연속 입력 데모와 정수 25점 문제는 같은 정의역이 아니다. 연속 경계에서는 동시 도착 값과 양쪽 극한을 모두 안전하게 포함해야 한다.

추가 사례는 code/tests/test_if_direct_lp.py의 signed weights, strict threshold, roundoff band, 공유 조상 상쇄 사례를 재사용한다. 작은 입력의 전수 비교는 개발용 독립 기준이지 새 알고리즘이 열거를 피했다는 증거가 아니다.

## 현재 코드 연결 위치

| 파일 또는 진입점 | 역할 |
|---|---|
| verification/if_affine.py : IFDirectLPOptimizer | 현재 LP 후보 생성과 SMT 검증 |
| 같은 파일 : _solve_master_lp, _fit_side | HiGHS IPM, 중심 목적, 절편 보정, 반례 추가 |
| 같은 파일 : _IFIntegerGraph | 정수 입력, signed weights, 최초 교차, 부동소수점 band |
| 같은 파일 : _fit_time_grid_batch | 이미 구현된 값싼 시간축 합성 경계 |
| 같은 파일 : _backward_float, _float_support | 출력 차이 역전파, float64 배치 연산, L1/L-infinity 입력 처리 |
| verification/if_bnb.py | 같은 분기 순서에서 IBP 또는 BC-IBP, hybrid, standalone CROWN 비교 |
| experiments/audits/if_affine_mnist.py | 기존 심층 MNIST 비교 실행과 실패 관찰 |

표의 상대 경로는 code/snnverify/ 기준이다. 현재 cache는 완전히 인증한 뉴런의 두 경계만 최대 1,024개 저장한다. 진행 중 LP 상태를 복구하는 checkpoint는 없다.

현재 LP는 float64 최적화 후 보수적으로 절편을 보정한다. SMT 검증은 계수를 정확한 dyadic rational로 해석하지만, 이것이 보정 전 LP 목적값의 정확 최적성을 증명하는 것은 아니다. UNKNOWN, timeout, solver failure는 인증이 아니다.

## 보존할 실험 상태

MNIST 기준은 784→100→100→10, 5 bins, signed float64 weights, samples 6252, 1731, 6340, 576, 6363이다. 모델은 models/if/5_784_100_100_10/에 있다.

- L1 delta 3: results/if_affine_mnist_direct_lp_d3_20261130/summary.json에 5/15개 완료 기록이 있다. BC-IBP 3 robust, 1 not_robust 및 hybrid 1 error다.
- L-infinity epsilon 3 IPM: results/if_affine_mnist_direct_lp_linf3_ipm_20261130/summary.json에 1/15개 완료 기록이 있다. sample 6252의 IBP not_robust다.
- 저장된 진행 기록에서 L-infinity CROWN 작업들은 첫 뉴런에서 수십 시간을 사용했다. LP 누적 시간이 주된 비용이었다. 첫 뉴런의 경계를 완성하지 못한 기록은 심층 CROWN 검증 결과가 아니다.
- 준비 시점에는 해당 실험과 collector가 실행 중이 아니다. 예전 summary의 active_searches, PID, 문서의 실행 중 표현은 현재 상태가 아니다. 진행 JSON은 재시작 checkpoint가 아니다.
- 과거 작업 로그에는 disk full로 진행 기록 저장이 실패한 흔적이 있다. 대형 실험을 재개할 때 기록 실패로 계산까지 종료되는 경로를 점검한다.
- 이 5개 sample은 uniform delay로 L-infinity epsilon 1에서도 독립적인 반례가 확인됐다. epsilon 3 비교의 oracle evidence이며 측정 알고리즘에 초기 반례로 주입하지 않는다.
- 기존 TIME_GRID 결과와 DIRECT_LP 결과, L1와 L-infinity, 초기 simplex와 후속 IPM 결과를 합치지 않는다.

완료 수는 이번 준비에서 기존 JSON을 읽어 확인했다. 이전 실행의 frozen source와 결과 파일을 덮어쓰지 않는다. 상세 기록은 [results-if.md](results-if.md)에 있다.

## 실행 환경과 기준 테스트

Gurobi 14.0.0은 기본 Python과 snn-verification 환경 모두 import 및 실제 LP/MILP 최적화까지 동작했다. Gurobi는 SMT solver가 아니다.

| 항목 | 기본 환경 | snn-verification 환경 |
|---|---|---|
| Python | /opt/conda/bin/python | /opt/conda/envs/snn-verification/bin/python |
| SciPy | 1.17.1 | 1.18.0 |
| Z3 | 4.8.16.0 | 4.8.16.0 |
| pytest | 9.1.1 | 준비 시 설치되어 있지 않음 |

기준 테스트는 다음 순서로 53 passed였다. 환경변수는 과다 스레드 사용을 막기 위한 것으로 HiGHS 전역 설정 충돌을 자체적으로 해결하지는 않는다.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/conda/bin/python -m pytest code/tests/test_if_direct_lp.py code/tests/test_if_affine.py code/tests/test_if_linf.py -q

순서를 바꾸어 test_if_affine.py를 먼저 실행하면 38 passed, 15 failed였다. 기본 thread 설정의 LP가 HiGHS 전역 scheduler를 64 threads로 초기화한 뒤 DIRECT_LP가 threads=1을 요청하면 오류가 발생한다. 두 변수 LP로도 재현했고 native 메시지는 다음과 같았다.

    Option 'threads' is set to 1 but global scheduler has already been initialized to use 64 threads.

이는 기존 테스트·실행 경로의 순서 의존성이다. 이번 준비에서는 제품 코드나 solver 설정을 수정하지 않았다. 성공과 실패 로그를 모두 준비 결과 폴더에 보존했다.

## 포크와 파일 충돌

현재 checkout에는 다른 작업의 수정과 다수의 untracked 파일이 있다. 특히 if_affine.py, if_bnb.py와 관련 테스트도 untracked이므로 HEAD만으로 새 worktree를 만들면 이 구현이 빠질 수 있다.

두 채팅이 같은 디렉터리를 사용하면 같은 파일을 실시간으로 공유한다. 독립 실행을 시작하기 전에 각 채팅의 실제 cwd와 첨부 worktree를 확인한다. 준비 폴더의 source_snapshot.tar.gz와 source_manifest.json은 현재 관련 소스의 복구·비교 기준이며 Git commit을 대신하지는 않는다. 압축 해제 전에 대상의 변경과 diff를 확인한다.

같은 checkout을 계속 사용할 경우 SMT 쪽은 if_smt.py, 점진적 개선 쪽은 if_incremental.py처럼 작업 파일을 분리하는 방안을 권한다. 공통 if_affine.py 및 if_bnb.py 연결 부분을 동시에 수정하지 않도록 조율한다. 이는 제안 경로이며 아직 생성한 구현은 아니다.

준비 폴더의 manifest 및 테스트 기록을 먼저 읽고 각 작업의 성과는 별도의 새 결과 디렉터리에 기록한다.
