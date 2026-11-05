# Reported IF Results

This ledger preserves the discrete-time IF evidence that the LIF extension is intended to reproduce. It does not transfer any IF timing, pruning, or soundness claim to continuous-time LIF.

## Soundness status

The reported timings and witnessed counterexamples remain useful, but the original voltage-filter theorem is not valid for every multi-pixel budget.

The module's `efficient` single-pixel filter is unsound for $\Delta\ge2$: the
audit found 7/150 false-robust cases at MNIST h200, $\Delta=2$, 9/100 at h500,
and at least 19/120 at h200, $\Delta=3$. It was not used by the benchmark
drivers, which explicitly selected the separate `legacy` temporal cutoff.

On MNIST $Q=5$, the reported `legacy` filter is inactive for $\Delta\ge2$ and
the full input set is searched; at $\Delta=1$, single-pixel reasoning is sound.
On FashionMNIST $Q=256$, the cutoff is active and matched a full-set rerun on
all 60 test samples, including eight witnessed adversaries. This is empirical
agreement, not a general proof: a hand-built $Q=13,\Delta=3$ counterexample
defeats the cutoff.

Accordingly, cite the IF efficiency measurements and completed-oracle
agreement, but do not retain a global sound-and-complete claim for the filter.
A formal claim requires removing it from the pruning path or proving a sound
replacement as specified in [[verification#Soundness obligations]].

## Main benchmark protocol

The paper draft uses S4NN-trained IF networks, usually $Q=5$, ten deterministically selected samples per configuration, a 300 s per-sample timeout, and an AMD EPYC 7763 CPU.

All completed main-paper verdicts were reported to agree with the exhaustive
oracle. Times exclude about 7 s of fixed model and data loading. The paper's
tables are the canonical source for timing, subject to the soundness caveat
above and the final test-split corrections below.

## Scaling and headline ablation

The established IF result is that coupling the shared perturbation budget makes BC-IBP effective at $\Delta=2$; this is precisely the behavior absent from the current LIF results in [[results#Verification results]].

At $\Delta=1$, the voltage-margin filter dominates and the mean time stays near
milliseconds as width increases. At $\Delta\ge2$, the filter alone becomes
ineffective and motivates the coupled bound. These are historical timings: the
active-set filters were removed from the verifier as unsound under a joint
budget, so the filter rows must be remeasured with full search.

| IF method, MNIST $Q=5$ | h100, $\Delta=1$ | h200, $\Delta=1$ | h300, $\Delta=1$ | h500, $\Delta=1$ | h200, $\Delta=2$ |
|---|---:|---:|---:|---:|---:|
| Exhaustive DFS | .58 s | .65 s | .67 s | .74 s | 225.5 s |
| BnB baseline | .15 s | .20 s | .23 s | .27 s | 52.0 s |
| BnB + voltage filter | .024 s | .034 s | .041 s | .050 s | 52.2 s |
| MILP | 5.63 s | 74.60 s | 195.8 s, 4/10 | all skipped | all timeout |

The cumulative $\Delta=2$ ablation is the paper's primary efficiency result.

| Configuration | h200 mean | h200 median | h200 R avg | h200 NR avg | h500 mean |
|---|---:|---:|---:|---:|---:|
| BnB baseline | 52.05 s | 72.67 s | 74.0 s | 1.3 s | 94.0 s |
| + voltage filter | 52.21 s | 73.28 s | 74.0 s | 1.3 s | 94.0 s |
| + uncoupled BC-IBP | 18.30 s | 22.56 s | 25.64 s | 1.18 s | 42.14 s |
| + coupled BC-IBP | .81 s | .07 s | .92 s | .56 s | 8.65 s |

For h200, coupled BC-IBP gives $64\times$ mean and $1047\times$ median
speedup over the base row. For h500, it gives $10.9\times$ mean and
$607\times$ median speedup; sample 9144 dominates the mean with 66.19 s.

## Cross-dataset benchmark

The original IF matrix spans frame and event inputs, dimensions 784 to 32,768, horizons 5 to 256, and widths 100 to 1,024.

Times are medians. A lower-bound speedup uses $300/\text{BC-IBP}$ when the
baseline timed out. FashionMNIST h512 contains one sample and should not be
read as a stable distributional estimate.

| Dataset | $Q$ | Width | $\Delta$ | Baseline | BC-IBP | Speedup and verdicts |
|---|---:|---:|---:|---:|---:|---|
| MNIST | 5 | 500 | 1 | .06 s | .05 s | $1.2\times$, 9R/1NR |
| MNIST | 5 | 200 | 2 | 72.9 s | .07 s | $1047\times$, 7R/3NR |
| MNIST | 5 | 500 | 2 | 115 s | .19 s | $607\times$, 8R/2NR |
| FashionMNIST | 256 | 512 | 2 | timeout, $>321$ s | 57 s | $\ge5.6\times$, 0R/1NR |
| FashionMNIST | 256 | 1,024 | 2 | 24.4 s | 25.0 s | $.97\times$, 5R/5NR |
| CIFAR-10 | 5 | 512 | 1 | 10.3 s | 6.81 s | $1.52\times$, 7R/3NR |
| CIFAR-10 | 5 | 512 | 2 | stack failure | 54.9 s | recovered, 7R/3NR |
| N-MNIST | 5 | 100 | 1 | .37 s | .084 s | $4.4\times$, 10R/0NR |
| N-MNIST | 5 | 100 | 2 | timeout | .15 s | $\ge2000\times$, 10R/0NR |
| DVS Gesture | 5 | 100 | 1 | 2.67 s | .66 s | $4.1\times$, 10R/0NR |
| DVS Gesture | 5 | 100 | 2 | timeout | 2.55 s | $\ge117\times$, 10R/0NR |
| DVS Gesture | 5 | 500 | 1 | 5.87 s | 2.72 s | $2.2\times$, 10R/0NR |
| DVS Gesture | 5 | 500 | 2 | timeout | 8.22 s | $\ge36\times$, 10R/0NR |
| CIFAR10-DVS | 5 | 100 | 1 | 10.6 s | 7.60 s | $1.4\times$, 10R/0NR |
| CIFAR10-DVS | 5 | 100 | 2 | timeout | 8.77 s | $\ge34\times$, 10R/0NR |

The cross-dataset claim is conditional: BC-IBP is strong where budget
coupling tightens the bound, while the voltage filter remains preferable in
the high-$Q$ FashionMNIST h1024 case.

## Multi-hidden CLEB

CLEB supplies the exact small-budget cross-layer primitive that interval propagation lacks on the paper's two-hidden IF fixtures.

| Architecture | $\Delta$ | Interval BC-IBP root proofs | CLEB root proofs | CLEB time on RTX 4090 |
|---|---:|---:|---:|---:|
| 784-100-100-10 | 1 | 2/6 | 6/6 | .021-.215 s |
| 784-100-100-10 | 2 | 1/5 | 5/5 | .096-.277 s |
| 784-200-200-10 | 1 | 0/2 | 2/2 | .034-.035 s |
| 784-200-200-10 | 2 | 0/2 | 2/2 | .132-.133 s |

The denominator is the truly robust subset established by exhaustive search
or CLEB. These results justify CLEB for $\Delta\le2$ only; its cost is
$O(N^\Delta n_h Q)$ and does not support a larger-budget scalability claim.

## Reviewer-response experiments

The final reviewer reruns add attack incidence, enumeration scaling, and larger-budget evidence without changing the main-paper benchmark.

### Exact adversarial incidence

The final test-split rerun used 50 correctly classified, unique-winner MNIST samples from a 92.47%-accurate h200 IF model and filter-free float64 enumeration.

| Budget | Not robust | Robust | Timeout or error | Adversarial incidence, 95% Wilson CI |
|---:|---:|---:|---:|---:|
| 1 | 4/50 | 46/50 | 0 | 8%, 3.2%-18.8% |
| 2 | 10/50 | 40/50 | 0 | 20%, 11.2%-33.0% |

Every saved witness reproduced under the ordinary NumPy forward path. The
$\Delta=2$ robust cases enumerated 342,308-383,968 candidates each; median GPU
enumeration time was .291 s. The minimum observed hidden threshold margin was
$1.54\times10^{-7}$, and 250 NumPy/GPU comparison perturbations had identical
predictions.

### CLEB enumeration cost

The synthetic two-hidden scaling run isolates the cost of enumerating every directional budget split on an RTX A6000.

| Hidden width | Active pixels | $\Delta$ | Trajectories | Median | Peak memory |
|---:|---:|---:|---:|---:|---:|
| 100 | 64 | 1 | 130 | .0055 s | 9.8 MiB |
| 100 | 64 | 2 | 8,409 | .0107 s | 89.8 MiB |
| 100 | 784 | 1 | 1,570 | .0175 s | 24.2 MiB |
| 100 | 784 | 2 | 1,231,920 | .3043 s | 187.9 MiB |
| 200 | 784 | 1 | 1,570 | .0242 s | 40.2 MiB |
| 200 | 784 | 2 | 1,231,920 | .4955 s | 359.2 MiB |

At 784 active pixels, a leading-term $\Delta=3$ projection already contains
640,063,872 triple candidates. This is evidence for the stated $\Delta\le2$
scope, not for scalable exact enumeration.

### Budget 1-5 pilot

The budget pilot used a stricter 120 s process timeout, including about 7 s of loading, so it is reported separately from the 300 s main table.

| Width | $\Delta$ | Robust | Not robust | Timeout | Completed-case median |
|---:|---:|---:|---:|---:|---:|
| 200 | 1 | 9 | 1 | 0 | .011 s |
| 200 | 2 | 7 | 3 | 0 | .094 s |
| 200 | 3 | 6 | 3 | 1 | .150 s |
| 200 | 4 | 2 | 3 | 5 | .221 s |
| 200 | 5 | 1 | 4 | 5 | .303 s |
| 500 | 1 | 9 | 1 | 0 | .019 s |
| 500 | 2 | 9 | 1 | 0 | .209 s |
| 500 | 3 | 2 | 1 | 7 | .231 s |
| 500 | 4 | 0 | 2 | 8 | 7.275 s |
| 500 | 5 | 0 | 2 | 8 | .134 s |

High-budget completed medians are selection-biased because easy adversaries
finish while hard robust cases time out. Outcome counts, not those medians,
support the conclusion that performance degrades sharply above $\Delta=2$.

## Model-quality and scope caveats

Historical IF checkpoint quality limits what the computational scaling rows can establish.

FashionMNIST h512, h1024, and h2048 checkpoints reached 74.5%, 53.0%, and
50.0% on the first 200 test samples. The h2048 row demonstrates executable
width and $Q=256$, not useful predictive quality. The deeper S4NN-style IF
training failures are catalogued in [[results#Excluded IF diagnostics and smoke models]].

The exact incidence pilot that used the training split and the earlier
active-filter incidence run are superseded. Their positive witnesses may be
valid, but their negative verdicts and aggregate rates must not be cited.

## Source artifacts

The paper draft and final test-split reruns are the authoritative human-readable and machine-readable sources for this ledger.

- Main IF tables: `paper/main.tex`, Tables `scaling`, `ablation`, `main-results`, `cleb`, `every`, and `per-sample`
- Reviewer report: `reports/openreview_experiment_report.md`
- Final incidence: `results/bench/reviewer_incidence_exact_test_20260727.json`
- CLEB scaling: `results/bench/cleb_scaling_20260724.json`
- Budget pilot: `results/bench/reviewer_delta_scaling_test_20260724.json`
- Filter audit: `reports/filter_soundness_rerun_results.md`
