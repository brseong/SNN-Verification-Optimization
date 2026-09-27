# Adversarial Robustness Verification for Time-to-First-Spike Spiking Neural Networks

Reference implementation accompanying a post-submission working revision of
the NeurIPS 2026 TTFS verification manuscript. The pre-edit local PDF is
preserved in [the manuscript archive](../submissions/neurips-2026/README.md).

The verifier checks local adversarial robustness of TTFS (time-to-first-spike)
spiking neural networks against an L¹-bounded perturbation of input spike
times. BC-IBP and CLEB provide sufficient bounds; a completed exhaustive
search decides the finite threat set. The historical IF filter results and
their soundness limitations are recorded in
[results-if.md](../lat.md/results-if.md).

The historical IF benchmark combines the following components with a
depth-first BnB driver:

1. **Incremental voltage caching** — rank-1 update of the hidden
   potential on each branch/unbranch (paper §4).
2. **Voltage-margin temporal-causality filter** — restricts the active input
   set in the benchmark configuration; its general soundness is unresolved
   (paper §4 and [filter audit](../lat.md/results-if.md#soundness-status)).
3. **Budget-Coupled IBP (BC-IBP)** — 0/1-knapsack DP per `(h, t)`
   that certifies pruning under the joint L¹ budget (paper §5.2).
4. **Cross-Layer Exact Bound (CLEB)** — input-perturbation enumeration
   for multi-hidden networks at Δ ≤ 2; sound and tight by Theorem 4
   (paper §5.3).

The local linear-envelope analysis shows that an ambiguous step activation
has a unit gap at the threshold; it does not rule out tighter relational
or network-level CROWN-style methods (paper §5.1).

Z3 (QF-LIRA) and PuLP/CBC (big-M MILP) encodings are included as
principled sound-and-complete baselines (paper §3).

## Repository layout

```text
code/
├── bnb_ibp.py                    BC-IBP and multi-hidden bound primitives
├── bnb_ibp_pair.py               CLEB (cross-layer enumeration, GPU vectorised)
├── adv_rob_mnist_module.py       Verifier core: Z3 / MILP / NumPy BnB drivers
├── batch_test.py                 Single-run entry point ((dataset, n_h, Δ))
├── train_relu_to_ttfs.py         Single-scalar ReLU→TTFS conversion (App. C.7)
│
├── *_benchmark.py                One driver per paper row (see below)
├── cleb_benchmark.py             Multi-hidden CLEB / oracle benchmark (Table 4)
├── temporal_sparsity_analysis.py Per-sample C aggregation (Fig. 3)
├── compute_input_distrib_metrics.py  Dataset-level C / entropy summaries
│
├── test_bnb_ibp.py               BC-IBP soundness regression (single-hidden)
├── test_multilayer_bcibp.py      BC-IBP soundness regression (multi-hidden)
│
├── result_analysis.ipynb         Renders Tables 1–4 from bench_results JSONs
├── theoretical_analysis.ipynb    Theorem 1 perturbation-space plot
│
├── utils/                        CFG, dataset loaders, forward simulator
├── baseline/                     SMT baseline of Banerjee et al. (2023)
├── S4NN/                         TTFS training (Kheradpisheh & Masquelier)
├── snntorch/                     Vendored neuromorphic dataset loaders
├── data/                         Datasets (gitignored — see Datasets)
├── models/                       Trained weights (gitignored — see Training)
└── archive_legacy/               Earlier conversion / pair-bound attempts
                                  not used by the paper.
```

The LaTeX source lives in the sibling `paper/` directory.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Tested on Python 3.12, Linux, AMD EPYC 7763. The verifier itself is
single-thread CPU by design (`OMP_NUM_THREADS=1` is set on import).
A CUDA GPU is required only for the multi-hidden CLEB enumeration
(`bnb_ibp_pair.ibp_prove_robust_multilayer_exact_gpu`) and the optional
PyTorch ReLU pre-train.

## Datasets

```text
data/
├── mnist/MNIST/raw/              python mnist_download.py
├── FashionMNIST/                 torchvision auto-download (first run)
├── cifar-10-batches-py/          torchvision auto-download (first run)
├── nmnist/                       https://www.garrickorchard.com/datasets/n-mnist
├── dvsgesture/                   https://research.ibm.com/interactive/dvsgesture
└── cifar10_dvs/                  https://figshare.com/articles/CIFAR10-DVS_New/4724671
```

Loaders live in [utils/load.py](utils/load.py). Event-driven datasets
are TTFS-encoded once and cached as `*_ttfs_T{T}.npz` next to the raw
files; subsequent runs reuse the cache.

## Training

Single-hidden TTFS networks use the original
[S4NN](S4NN/) recipe; one driver per dataset:

```bash
python S4NN/S4NN.py              # MNIST  (T=5, n_h ∈ {10, …, 500})
python S4NN/S4NN_fmnist.py       # FashionMNIST (T=256)
python S4NN/S4NN_cifar.py        # CIFAR-10
python S4NN/S4NN_nmnist.py       # N-MNIST
python S4NN/S4NN_dvs_gesture.py  # DVS Gesture
python S4NN/S4NN_cifar10_dvs.py  # CIFAR10-DVS
```

Each writes weights into `models/<T>_<n_in>_<n_h>_<n_out>/` (the layout
that [utils/mnist_net.py](utils/mnist_net.py) `prepare_weights()`
expects). The threshold is fixed at θ = 100 across all experiments.

The two multi-hidden TTFS fixtures used in Table 4 are produced by
ReLU→TTFS conversion (paper App. C.7):

```bash
python train_relu_to_ttfs.py --hidden 100 100 --tmax 4 --epochs 5  --scale 100
python train_relu_to_ttfs.py --hidden 200 200 --tmax 4 --epochs 30 --scale 100
```

These write `models/5_784_100_100_10/` and `models/5_784_200_200_10/`
respectively.

## CLI flags

`batch_test.py` exposes the verifier:

| Flag | Meaning |
| --- | --- |
| `--test-type` | One of `mnist`, `fmnist`, `cifar`, `nmnist`, `dvs_gesture`, `cifar10_dvs` |
| `--n-hidden-neurons` | Hidden width n_h |
| `--num-steps` | Time horizon T |
| `--delta-max` | L¹ perturbation budget Δ |
| `--num-samples` | Number of test samples (paper uses 10) |
| `--seed` | Sample-selection seed (paper: 42) |
| `--np` | NumPy/Numba BnB backend (the paper's pipeline) |
| `--milp` | MILP encoding via PuLP/CBC (paper §3) |
| `--z3` | SMT encoding via Z3 (paper §3) |

Verifier environment variables (defaults shown in parentheses):

| Variable | Default | Effect |
| --- | --- | --- |
| `SNN_BNB_LEGACY_ACTIVE_SET` | 0 | Historical temporal cutoff; empirically audited but not proved sound for all inputs |
| `SNN_BNB_EFFICIENT` | 1 | Single-pixel sensitivity filter; unsound for Δ ≥ 2, so set 0 for verification claims |
| `SNN_BNB_IBP` | 0 | Enable BC-IBP |
| `SNN_BNB_IBP_COUPLED` | 0 | Use the budget-coupled knapsack DP (paper §5.2); =0 reproduces the uncoupled IBP ablation row |
| `SNN_BNB_IBP_EVERY` | 100 | Call BC-IBP every K visits (paper: κ = 100) |

The paper's headline configuration (Tables 2–3) is
`SNN_BNB_LEGACY_ACTIVE_SET=1 SNN_BNB_EFFICIENT=0 SNN_BNB_IBP=1 SNN_BNB_IBP_COUPLED=1 SNN_BNB_IBP_EVERY=100`.

## Reproducing the paper experiments

All drivers use `--seed 42`, 10 samples per configuration, and a
300 s per-sample timeout. Each writes a JSON to `bench_results/`.

| Paper artefact | Driver / command |
| --- | --- |
| **Table 1** (small-N SMT vs. MILP vs. DFS) | `python batch_test.py -p small_N10  --test-type mnist --np --milp --z3 --num-steps 5 --delta-max 1 --n-hidden-neurons 10  --num-samples 14` and `--n-hidden-neurons 20`. |
| **Table 2** (MNIST scaling, Δ ∈ {1, …, 4}, n_h ∈ {100, 200, 300, 500}) | `python realistic_large_benchmark.py` (Δ = 1) and `python delta_high_benchmark.py` (Δ ≥ 2). |
| **Table 3 (a)** FMNIST | `python fmnist_benchmark.py` |
| **Table 3 (a)** CIFAR-10 | `python cifar_benchmark.py` |
| **Table 3 (b)** N-MNIST | `python nmnist_benchmark.py` |
| **Table 3 (b)** DVS Gesture, n_h = 100 | `python dvs_gesture_benchmark.py` |
| **Table 3 (b)** DVS Gesture, n_h = 500 | `python dvs_gesture500_benchmark.py` |
| **Table 3 (b)** CIFAR10-DVS | `python cifar10_dvs_benchmark.py` |
| **Table 4** (multi-hidden CLEB) | `python cleb_benchmark.py --hidden 100 100 --tmax 4 --delta {1,2}` and `--hidden 200 200`. |
| **Table 5** (App. C.2 small-N detail) | Same as Table 1; `result_analysis.ipynb` aggregates. |
| **Table 6** (App. C.3 κ sweep on sample 9144) | `for K in 10 20 50 100 200 500 1000; do SNN_BNB_IBP_EVERY=$K python batch_test.py -p kappa_$K --test-type mnist --np --n-hidden-neurons 500 --delta-max 2 --num-samples 1 --manual-indices 9144 --num-steps 5; done` |
| **Table 7** (App. C.4 per-sample n_h = 500, Δ = 2) | Subset of `delta_high_benchmark.py` output, rendered by `result_analysis.ipynb`. |
| **Figure 1** (local linear envelope) | TikZ figure in [paper/main.tex](../paper/main.tex), no script. |
| **Figure 2** (App. C.5 SMT/MILP scalability) | `result_analysis.ipynb` reads the `realistic_bench_*.json` files. |
| **Figure 3** (App. C.6 temporal-sparsity scatter) | `python temporal_sparsity_analysis.py` |
| **Figure 4** (verifier overview) | TikZ figure in `paper/main.tex`, no script. |

`compute_input_distrib_metrics.py` reports per-dataset C and entropy
summaries underlying §7.3.

## Soundness regressions

```bash
python test_bnb_ibp.py             # single-hidden BC-IBP vs. forward simulation
python test_multilayer_bcibp.py    # multi-hidden BC-IBP vs. exhaustive DFS oracle
python cleb_benchmark.py --hidden 100 100 --delta 1 --n-samples 10
                                   # also serves as CLEB soundness check
```

The multi-hidden tests reproduce the soundness validation of
Appendix C.7.

## Acknowledgements (third-party code)

- The SMT baseline in [baseline/](baseline/) is adapted from the
  open-source release of Banerjee et al. (2023) — see paper.
- The TTFS training in [S4NN/](S4NN/) is from the original S4NN release
  (Kheradpisheh & Masquelier, 2020).
- [snntorch/](snntorch/) is a vendored copy used only for the
  neuromorphic dataset loaders.

All other code is original.

## Continuous-time LIF extension

The LIF code implements reset-free, feed-forward, first-spike dynamics with
equal membrane and synaptic time constants:

- `lif_bnb_ibp.py` computes continuous-time alpha-PSP bounds and propagates
  first-spike intervals through later layers.
- `lif_bnb.py` searches the finite input-shift set by DFS/BnB.
- `lif_bnb_experiments.py` reads `lif_paper_manifest.json`, selects immutable
  checkpoint snapshots, and records jobs in resumable JSONL.

The number of input levels $Q$ determines the time-bin step
$\eta=1.85/(Q-1)$ on $[0.15,2.0]$; the inference deadline is separately
$T_{\mathrm{end}}=10$. The decoder uses output first-spike times and
lowest-index ties, including class 0 when every output is silent. Silent
hidden neurons do not propagate a terminal sentinel. See
[model.md](../lat.md/model.md) and the
[experiment protocol](../lat.md/experiments.md).

The earlier h350 checkpoint is a smoke test because its inputs did not reuse
the IF time bins. Eligible primary checkpoints and current provisional
results are listed in [results.md](../lat.md/results.md). The verification
matrix has `width`, `budget`, `ablation`, `kappa`, `per_sample`,
`cross_dataset`, `cleb`, and `sparsity` suites; `manifest` reports checkpoint
coverage without running verification. For example, from the repository root:

```bash
PYTHONPATH=code python code/lif_bnb_experiments.py \
  --suite manifest \
  --checkpoint-map results/lif_paper_provisional_h200/checkpoint_map_selection.json \
  --results-dir results/lif_paper_provisional_h200
```

LIF BC-IBP soundness and numerical enclosure remain under audit. Its results
are marked `provisional_pending_soundness_audit` and are not evidence of the
IF manuscript's speedups. The current proof draft is
[`lif_soundness_draft.tex`](../lif_soundness_draft.tex).
