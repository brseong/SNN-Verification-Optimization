# 과거 실험 보관

이 폴더는 현재 실행 경로에서 제외된 연구 시도와 이전 notebook을 보존합니다.
실행 코드의 기준은 [code/snnverify](../code/README.md)입니다.

- `conversion/`: CLEB 이전 pair-bound와 과거 ReLU→TTFS conversion 시도.
- `conversion/relu_to_s4nn.py`: 이전 논문 Appendix D의 ReLU→S4NN 변환 recipe.
- `s4nn/recipes/`: ETTFS로 교체한 dataset별 S4NN 학습 recipe와 원본 LICENSE.
- `s4nn/`: 과거 multi-hidden S4NN·greedy 학습, 원본 notebook·pretrained weights.
- `s4nn/S4NN_cifar.py`: 저장소에 포함되지 않은 `cifar10` generator를 요구하는 과거 recipe.
- `training/`: 취소된 deep IF 학습과 이전 ANN 학습 코드.
- `iris/`: 초기 Iris 실험.
- `notebooks/`: 루트에 남아 있던 이전 결과 분석 notebook.
- `legacy_baseline/`: 이전 `baseline/` 폴더에 남아 있던 `.pth` 모델(`Models/`)과 Z3 식 캐시(`eqn/`). 현재 코드는 참조하지 않음.

루트와 `code/`의 동일 복사본은 하나만 유지합니다. 대체된 루트 IF 구현은
Git 이력의 구조 정리 전 버전에서 복원할 수 있습니다.
이전 실험의 저장 결과와 데이터·checkpoint는 이동하지 않았습니다.
