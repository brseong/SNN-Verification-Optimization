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

## Deep cumulative-IF CROWN and branch-and-bound audit (2026-11-27)

This synthetic study tests the historical discrete-time cumulative IF model implemented by `snnverify.models.if_numpy.forward`.

The threshold is strictly exceeded, every weighted layer adds one time bin, outputs are clamped to the terminal bin, and the decoder chooses the lowest-index earliest output. These results concern this IF model; they do not establish deep LIF or ETTFS verification performance or trained-network scalability.

### Protocol and backward CROWN

The matched suite contains 136 cases: hidden depths 1, 3, 7 and 15, width 3, two output neurons, total input-time L1 budgets 1 and 2, and seed 42. Every depth has 16 random signed cases, 16 active signed cases, and two controlled cases.

All depths use 26 time bins, with terminal bin 25. Within each model and family, the input center, hidden-weight prefixes, readout weights and horizon are shared across depths. No case is filtered by verdict or output ties. Each case has only three input times; budgets 1 and 2 allow 7 and 24 inputs respectively, giving 2,108 exact executions across the suite.

Active signed rows contain both positive and negative weights and have total
weight above threshold. Every neuron in that family fires before the terminal
bin on every allowed input. Random signed models can instead become entirely
terminal-clamped at depth. Controlled models preserve copied input channels
with distinct baseline output times.

CROWN starts directly from each competitor's output time minus the baseline
class's output time. At every preceding layer, contributions to the same graph
node are summed before its lower or upper affine bound is selected. A zero
aggregate coefficient is therefore cancelled before relaxing that node.
Intermediate neuron intervals are also obtained by backward substitution.
Local IF affine bounds use input-order cells, LP slopes optimized at the box
midpoint, and exact-rational intercept correction and validation. Slopes are
fixed during backward substitution. A shared nonlinear ancestor cancels
exactly in the regression controls at all four tested depths.

The earlier forward-affine experiment had 59 root certificates; corrected
backward CROWN has 60 on the same 136 cases. BC-IBP has 66. BC-IBP alone
certifies ten cases missed by CROWN, and CROWN alone certifies four cases
missed by BC-IBP. BC-IBP enforces the budget in its first-layer voltage bound;
CROWN's local IF planes are fitted over boxes and can include jointly
budget-infeasible spike orders. These implementations are empirically
complementary.

### Verification with bounds at every branch

At every visited node, BC-IBP checks all required directional budget splits. In the combined method, every BC-IBP failure triggers CROWN, without a periodic or depth-dependent call filter.

Both methods use the same branching order: fix consecutive input coordinates, trying values in increasing shift cost and then time. The fixed prefix is immutable within a node; its L1 cost is subtracted from the original budget, and only unfixed coordinates receive the remaining budget. A failed bound is inconclusive. Non-robust verdicts require replay by the canonical forward; a discharged tree proves robustness.

The latest unprofiled rerun, stored under
`results/if_affine_profile_deep_20261127/baseline/`, gives:

| Method | Robust | Not robust | Timeout | Root certificates | Visited nodes | Sum of search times |
|---|---:|---:|---:|---:|---:|---:|
| BC-IBP + branching | 129 | 7 | 0 | 66 | 797 | 0.9253 s |
| BC-IBP, then CROWN, then branching | 129 | 7 | 0 | 70 | 702 | 20.1927 s |

CROWN is called 187 times and proves 17 node domains: four roots and 13 child
nodes. Visited nodes decrease by 11.9%, but the combined search takes about
21.8 times as long in this small-input setting. Both methods' final verdicts
match complete enumeration in all 136 cases. Each pruned node is checked
against every matching oracle input; the combined run also performs 3,830
checks of its backward CROWN margin forms against exact output differences.

| Hidden layers | Cases | Final robust / not robust, both methods | Root certificates, BC-IBP | Root certificates, combined | Nodes, BC-IBP | Nodes, combined |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34 | 29 / 5 | 18 | 21 | 113 | 95 |
| 3 | 34 | 32 / 2 | 14 | 15 | 263 | 197 |
| 7 | 34 | 34 / 0 | 16 | 16 | 231 | 220 |
| 15 | 34 | 34 / 0 | 18 | 18 | 190 | 190 |

The active signed family separates depth effects from forced-terminal
outputs. Its results are:

| Hidden layers | Cases | Final robust / not robust, both methods | Root BC-IBP | Root CROWN alone | Root combined | Nodes, BC-IBP / combined |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 13 / 3 | 4 | 3 | 5 | 78 / 67 |
| 3 | 16 | 15 / 1 | 1 | 0 | 1 | 184 / 150 |
| 7 | 16 | 16 / 0 | 0 | 0 | 0 | 172 / 161 |
| 15 | 16 | 16 / 0 | 0 | 0 | 0 | 172 / 172 |

Baseline output ties occur in 10, 14, 14 and 16 of these 16 cases at the four
respective depths. Deep random-signed root success also includes entirely
terminal-clamped models. Thus aggregate root success must not be interpreted
as effective discrimination in normally firing deep networks. Complete BnB
resolves all tested cases because their input threat sets are small; this is
not evidence of efficient verification of high-dimensional trained networks.

For `active_signed_m02_h7_d2`, backward CROWN improves the output-difference
lower bound from -35.6061 in the previous forward-affine report to -2.4865.
All 24 admissible inputs actually have output difference zero. From the
second weighted layer onward, every neuron within a layer fires at the same
time on each admissible input, while the independently fitted local planes
still permit slack. Coefficient cancellation for the same graph node works;
these local relaxations do not fully recover the equalities between distinct
neurons in this example.

### Time spent constructing local affine bounds

"Rebuilding a bound" here means constructing a neuron's local affine lower and upper planes again for a different presynaptic time box.

A cache miss triggers input-order feasibility and vertex enumeration, up to two LP solves, exact-rational intercept correction, and checks at the constraint points. The cache key includes weights, input-box endpoints and IF dynamics. A changed box therefore often needs another entry.

The 187 CROWN calls request 4,121 local bounds. Of these, 969 are cache hits
and 3,152 are newly constructed; the miss rate is 76.5%. The run executes
5,056 LP solves. Existing cache reuse is preserved between nodes within a
search, with a cold local cache at the start of each case.

An unprofiled replay of exactly the same node domains takes 19.5530 s with
this ordinary cache policy. Replaying with all required local bounds already
cached takes 1.8092 s on average over two repeats, a 90.7% reduction. Every
complete exact-rational certificate is identical in the cold-cache,
warm-cache and profiled replays. This fully cached replay is a control that
isolates construction cost; it is not an implemented speedup for previously
unseen child domains.

| Hidden layers | CROWN calls | Ordinary-cache mean time per call | Fully cached mean time per call |
|---:|---:|---:|---:|
| 1 | 30 | 25.59 ms | 1.16 ms |
| 3 | 58 | 43.80 ms | 2.65 ms |
| 7 | 55 | 109.22 ms | 7.90 ms |
| 15 | 44 | 232.68 ms | 26.96 ms |

A separate cProfile replay attributes 90.4% of instrumented CROWN time to
local-bound construction, 7.4% to backward substitution, 1.6% to optimizing
linear forms over the input domain, and 0.6% elsewhere. LP solves account
for 6.8% of total instrumented time, as a subset of local-bound construction.
Input-order vertex generation, Fraction comparisons, arithmetic, hashing and
rational certificate checks account for much of the remaining construction
cost. These percentages include profiler overhead: cProfile takes 237.8 s
versus 19.55 s for the unprofiled cold-cache replay. The unprofiled cache
control is the basis for the construction-cost conclusion.

Intermediate neuron bounds cause 8,616 backward-substitution calls across the
187 CROWN invocations. At 15 hidden layers, each invocation performs 96
backward substitutions, including the intermediate lower/upper bounds and
two output specifications. Repeated intermediate-bound back-substitution is
a secondary cost that remains after local planes are cached.

### Cache space and temporary allocations

Cache storage grows linearly with the number of retained neuron-bound entries and their fan-in, with additional dependence on the bit length of exact rational numerators and denominators. The LRU cache is capped at 4,096 entries.

It retains lookup keys and final affine bounds plus small metadata; order-cell vertex sets and LP matrices are temporary.

The largest cache in this suite occurs at
`active_signed_m02_h15_d2`: 170 entries across nine CROWN calls. A separate
tracemalloc run measures:

| Allocation | Python-tracked memory |
|---|---:|
| Retained local-bound cache, measured by clearing it | 318,724 bytes, about 311 KiB |
| Peak extra allocation during ordinary-cache replay, including the cache | 818,212 bytes, about 799 KiB |
| Extra retention of nine full certificates for profiling comparisons | 476,860 bytes, about 466 KiB |

Libraries are initialized before measurement, garbage collection precedes
snapshots, and native LP-solver allocations are outside this measurement.
The ordinary replay ends with 170 entries and the warm replay also ends with
170; warming adds no new cache entry. The aggregate 3,152 cache misses across
all cases are not simultaneously retained: the experiment clears the cache
between cases. Keeping full certificates for equality checks is profiling
storage, not a requirement of the search.

Parent-plane reuse on contained child boxes and integer processing of
integer-valued order-cell vertices are follow-up optimization candidates.
Neither optimization is included in the timings above.

### Reproduction and artifacts

Command and output locations for reproducing the deep audit.

```bash
PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m snnverify.experiments.audits.if_affine \
  --suite deep --hidden-depths 1 3 7 15 --models-per-depth 8 \
  --budgets 1 2 --width 3 --seed 42 --branch-and-bound \
  --branch-timeout 30 \
  --compare-to results/if_affine_bnb_deep_20261127/summary.json \
  --output results/if_affine_profile_deep_20261127/baseline/summary.json

PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m snnverify.experiments.audits.if_affine_profile
```

The search uses the same 30-second per-case/per-method limit and deterministic
branch order for both methods. Its times include search and certificate
construction, excluding oracle enumeration and post-run oracle checking.
The completed study also passes the 23 affine/search regression tests and
static type checks of the affected verifier and audit modules.

- `results/if_affine_crown_deep_20261127/summary.json`: corrected root certificates and exact margin ranges.
- `results/if_affine_bnb_deep_20261127/`: first every-node branching comparison.
- `results/if_affine_profile_deep_20261127/baseline/`: latest oracle-checked search rerun, per-case and per-depth CSVs.
- `results/if_affine_profile_deep_20261127/summary.json`: replay protocol and per-case stage/counter data.
- `results/if_affine_profile_deep_20261127/nodes.csv`, `functions.csv`, `profiles/*.prof`: per-node cache data and function profiles.
- `results/if_affine_profile_deep_20261127/profile.png` and `.pdf`: unprofiled replay time and instrumented stage attribution.
- `results/if_affine_profile_deep_20261127/memory.json`: cache and profiling-retention allocation measurement.

## MNIST two-hidden CROWN replay (2026-11-27)

This replay uses the existing `models/if/5_784_100_100_10` checkpoint and the recorded MNIST test samples, rather than the three-input synthetic networks above.

The architecture is 784--100--100--10, the threshold is 100, and there are five integer time bins. Weights, input encoding, synaptic delay, terminal clamp and lowest-index decoder are unchanged. Checkpoint metadata is in `convert_meta.txt`; no model is retrained for this experiment.

### Matched cases and method

The source reports are `results/bench/cleb_bench_784_100_100_10_d1.json` and
`cleb_bench_784_100_100_10_d2.json`, both using seed 42 and the test split.
Sample IDs are taken directly from their rows:

- Budget 1: 6252, 1731, 6340, 576, 6363, 3999, 6033, 9930, 7051, 8158.
- Budget 2: 6252, 1731, 6340, 576, 6363.

These saved JSON counts differ from the historical paper-table denominators
elsewhere in this ledger; the replay reports its own matched cohorts.
Baseline predictions and labels match the saved rows for every case. Weight,
reference-report and verifier-source hashes are saved with the results.

Large fan-in uses `IFAffineRelaxation.TIME_GRID` in the same affine verifier.
The small-fan-in order-cell LP reference remains a separately selected
relaxation. The time-grid construction bounds binary spike-arrival
indicators, signed voltage sums, strict threshold indicators and the OR of
all preceding crossings. A first-spike time is the terminal bin minus the
number of pre-terminal time positions at which a crossing has already
occurred. This gives local affine time bounds without enumerating input
orders or solving neuron LPs. Coefficients and intercepts are represented by
exact rationals; downward-rounded dyadic threshold slopes avoid unrelated
large denominator factors. The construction covers float64 forward voltage
roundoff as well as the strict threshold.

Both search methods use BC-IBP with conservative voltage-roundoff margins.
For CROWN, intermediate intervals are the union of BC-IBP intervals over all
directional budget splits at that node. A node whose output time is fixed
by these intervals is substituted as an exact constant on the same input
domain. The remaining nodes use the time-grid planes. Output differences
are back-substituted directly, with shared-node coefficient aggregation.

Both methods use the same input-coordinate DFS and remaining total-L1
budget. Every BC-IBP failure invokes CROWN in the combined method; there are
no input filters or selective CROWN schedules. Constructing an input box now
computes the fixed-prefix cost once per endpoint vector, avoiding the former
repeated summation for every input coordinate.

Search limits reuse each source report's oracle-timeout setting: 120 s per
case/method at budget 1, and 30 s at budget 2. The timer is checked at node
and certificate boundaries; one in-flight certificate can overrun it. The
largest observed overrun is 2.293 s. Reported search times exclude data
loading, independent oracle enumeration and shared static network preparation,
including precomputation of roundoff margins. They include baseline forward,
all branch processing and certificate work. Runs are sequential with one
OpenBLAS/OMP thread and a cold time-grid bound cache at each search's start.

### Completed comparison

All 30 scheduled searches finished with a verdict or timeout:

| Budget | Method | Cases | Robust | Not robust | Timeout | Root certificates | Sum of search times |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BC-IBP + branching | 10 | 7 | 3 | 0 | 4 | 21.986 s |
| 1 | BC-IBP, then CROWN, then branching | 10 | 6 | 1 | 3 | 4 | 665.931 s |
| 2 | BC-IBP + branching | 5 | 3 | 1 | 1 | 0 | 78.202 s |
| 2 | BC-IBP, then CROWN, then branching | 5 | 0 | 0 | 5 | 0 | 154.997 s |

CROWN runs 2,553 times, including 2,458 calls at budget 1 and 95 at budget 2.
It supplies zero additional root or child-node certificates. The seven cases
that finish under both methods have identical visited-node counts. Smaller
aggregate node counts under the combined method are caused by timeouts and
must not be described as a pruning gain.

Examples:

| Budget | Sample | BC-IBP + branching | Combined method |
|---:|---:|---|---|
| 1 | 3999 | Robust, 5.321 s | Timeout, 120.086 s |
| 1 | 6033 | Robust, 3.799 s | Robust, 111.004 s |
| 1 | 9930 | Robust, 2.347 s | Robust, 102.021 s |
| 2 | 1731 | Robust, 16.507 s | Timeout, 30.016 s |
| 2 | 6340 | Robust, 10.379 s | Timeout, 31.033 s |
| 2 | 576 | Timeout, 30.003 s | Timeout, 30.989 s |
| 2 | 6363 | Robust, 15.465 s | Timeout, 30.666 s |

With these planes and this exact-rational implementation, adding CROWN at
every node provides no additional pruning and worsens the number of resolved
cases within the matched time limits. This is a result for the implemented
time-grid relaxation on this checkpoint, not a comparison using the
exponentially enumerated order-cell planes at fan-in 784.

### Validation and reproduction

A new independent budget-one enumeration uses the canonical NumPy forward, with no filters or certificate pruning.

It completes all ten cases and all 8,510 admissible inputs, reproducing seven robust cases and three adversarial cases from the saved report. Every completed budget-one search agrees with this oracle, and every search witness at either budget is replayed through the canonical forward and checked against the L1 budget.

The four saved budget-two DFS-oracle timeouts are not relabelled as fresh
complete-enumeration results. Their saved CLEB verdicts were robust; the
three new budget-two robust search verdicts agree with those verdicts. The
remaining sample 576 is unresolved by both searches at 30 s.

The 25 affine/search regression tests pass, including exhaustive five-input
signed-neuron grids, near-threshold float64 cancellation, and backward
CROWN with BC-IBP intervals. Static checks pass for all seven affected verifier,
audit and test modules.

```bash
PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m snnverify.experiments.audits.if_affine_mnist
```

The runner resumes only when saved configuration, checkpoint hashes and
verifier-source hashes match. Main artifacts are under
`results/if_affine_mnist_20261127/`:

- `summary.json`: configuration, hashes, per-search records, fresh budget-one oracles and aggregate counts.
- `cases.csv`: outcomes, times, node counts and bound-call counts for all 30 searches.
- `aggregate.csv`: the four budget/method rows above.

Initial interrupted measurements before the input-box cost fix and before
constant-node substitution are retained separately under
`results/if_affine_mnist_before_domain_fix_20261127/` and
`results/if_affine_mnist_before_constant_folding_20261127/`; neither is included
in the completed comparison.

### Standalone CROWN comparison (2026-11-27)

The added `IFBranchMethod.CROWN` mode performs no BC-IBP calls, budget-DP initialization, BC-IBP pruning, or substitution of nodes fixed by BC-IBP.

Its intermediate neuron time boxes are computed by CROWN unit back-substitution, and its class differences use the same backward CROWN engine and time-grid local affine relaxation as the combined method. Local voltage intervals inside the time-grid relaxation are part of that primitive, not BC-IBP precomputed intervals. The standalone mode is tested independently against every admissible input of a small signed network.

All three methods are rerun on the same 15 recorded sample/budget pairs.
These 45 fresh searches use four independent workers pinned to distinct
physical CPU cores 1, 3, 5 and 6. Within a matched case, the three methods run
sequentially on the same core, with one OpenBLAS/OMP thread, identical input
DFS, and the same 120 s / 30 s limits for budgets 1 / 2. Each method starts
with a cold time-grid cache. Checkpoints inside local-bound construction and
backward substitution interrupt an unfinished CROWN query when its search
deadline expires; an interrupted query supplies no certificate. These
checkpoints apply to both CROWN-enabled modes. The largest timeout overrun
in this comparison is 0.089 s.

The following times belong to this four-core comparison, not the preceding
single-process replay. They are sums of per-search wall times, including
timeouts, rather than total parallel elapsed time or repeated paper timings.

| Budget | Method | Cases | Robust | Not robust | Timeout | Root certificates | Sum of search times |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BC-IBP + branching | 10 | 7 | 3 | 0 | 4 | 22.562 s |
| 1 | BC-IBP, then CROWN, then branching | 10 | 6 | 1 | 3 | 4 | 667.520 s |
| 1 | Standalone CROWN + branching | 10 | 0 | 0 | 10 | 0 | 1200.134 s |
| 2 | BC-IBP + branching | 5 | 3 | 1 | 1 | 0 | 78.865 s |
| 2 | BC-IBP, then CROWN, then branching | 5 | 0 | 0 | 5 | 0 | 150.232 s |
| 2 | Standalone CROWN + branching | 5 | 0 | 0 | 5 | 0 | 150.235 s |

All 15 standalone rows have zero BC-IBP calls, zero directional-split calls,
zero BC-IBP pruning and zero BC-IBP time. Standalone CROWN attempts 493
certificate queries, including queries interrupted by the deadline, and
supplies zero pruning certificates. It visits 44--50 nodes per budget-one
case and four nodes per budget-two case. Every standalone search evaluates
only the baseline through the canonical forward: the baseline-first DFS
spends its time computing bounds along the unchanged prefix before reaching
a distinct candidate input. Thus its lack of witnessed adversaries is
inconclusive, not evidence of robustness. The combined method also supplies
zero CROWN pruning certificates in this fresh comparison.

The standalone interval initialization adds 420 intermediate-neuron
lower/upper specifications per completed CROWN query on this architecture,
followed by ten output specifications. The combined method instead reuses
BC-IBP intervals and queries only the output specifications. Removing BC-IBP
therefore changes both interval tightness and the amount of backward work;
this standalone result does not isolate just the cost of the BC-IBP pruning
predicate while holding its intermediate intervals fixed.

A separate root diagnostic on sample 1731, budget 1, illustrates the
resulting tightness loss. The baseline class is 3. BC-IBP proves the root:
the target time is fixed at 3, lower-index competitors are fixed at 4, and
higher-index competitors have lower time bounds of at least 3. Standalone
CROWN instead returns \[3,4] for every output and the constant lower
difference -1 for every competing class. All input coefficients in these
margin forms are zero. This identifies a loss of useful dependencies in
the selected local time-grid planes with CROWN-generated intermediate boxes
for this example. The separate diagnostic's BC-IBP reference computation is
not used by its standalone CROWN query or any standalone benchmark search.

Every completed budget-one result agrees with the freshly enumerated 8,510
canonical inputs, and every reported search witness is replayed and checked
for its L1 cost. The four saved budget-two DFS timeouts remain separate from
fresh complete-enumeration evidence, as in the preceding comparison. The
26 affine/search regression tests and static checks pass, including a
standalone search with zero BC-IBP calls, exhaustive checks of its margin
forms, and expiration of an internal CROWN deadline.

Artifacts are under `results/if_affine_mnist_crown_only_20261127/`:

- `summary.json`: all 45 rows, six aggregate rows, source/weight hashes,
  per-case CPU assignment and hashes of the component reports.
- `cases.csv`, `aggregate.csv`: per-search and aggregate comparison data.
- `cases/d*_s*/summary.json`: the 15 component reports, each containing all
  three methods on the same sample and CPU.
- `root_diagnostic.json`: the standalone and BC-IBP root bounds for sample 1731.

A sequential reproduction on one physical core can use a separate output
folder; its execution timing should be reported separately from the pinned
four-worker measurements above:

```bash
taskset -c 1 env PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m snnverify.experiments.audits.if_affine_mnist \
  --methods bc_ibp bc_ibp_crown crown \
  --output results/if_affine_mnist_three_methods_replay
```

To reproduce a component report, additionally pass its `--budgets` and
`--sample-ids`, pin it to its recorded CPU, and use a new output folder. Each
report records the intermediate-interval source separately for each method.

### Float64 batched CROWN comparison (2026-11-27)

The MNIST `TIME_GRID` path now constructs local planes for all neurons of a layer with NumPy float64 arrays.

CROWN back-substitution processes a matrix of specifications: the 100/100/10 neuron lower and upper queries are six batch queries, followed by one batch of ten direct output differences. Contributions to each shared node are summed before selecting the next local lower or upper plane. Intermediate and local affine batches stay as arrays; scalar forms are materialized only when an audit inspects them. The obsolete rational time-grid implementation and its cache are removed. The distinct, fan-in-at-most-four `ORDER_CELLS` relaxation remains an explicit rational reference for the small order-cell audits; the MNIST runner never selects it or falls back to it.

Float64 operations receive conservative absolute error corrections. Local
arrival planes, voltage reductions, crossing planes, prefix sums, backward
matrix products and final L1 support calculations all account for roundoff;
coefficient errors are absorbed into outward corrections of the intercept using
the nonnegative input-time box. Strict crossings also include the canonical
float64 forward's voltage error. These corrections assume finite, nonoverflowing
binary64 arithmetic and ordinary rounded BLAS operations. Arithmetic overflow
raises an error rather than returning a certificate. This preserves a
conservative numerical contract instead of simply casting the rational code to
float64. Plane selection at the reference point can differ under conservative
roundoff corrections; this experiment does not claim coefficient-wise identity
with the previous rational implementation.

All 45 searches are rerun on the same 15 sample/budget pairs, checkpoint hashes,
5 time bins, threshold 100, directional budget splits, input DFS and 120 s /
30 s per-case limits as the preceding three-method comparison. The four workers
use the same physical cores 1, 3, 5 and 6 and the same sample/core assignment;
each case runs its three methods sequentially with one BLAS/OMP thread. The
float64 time-grid implementation has no cache carried between queries. BC-IBP
is rerun as a control, with no numerical or search-policy changes. Times below
sum per-search wall times, including timeouts; they are not parallel elapsed
times. The largest timeout overrun is 0.105 s, from an in-flight BC-IBP call.

| Budget | Method | Robust | Not robust | Timeout | Previous Fraction time | Float64 time |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BC-IBP + branching | 7 | 3 | 0 | 22.562 s | 23.282 s |
| 1 | BC-IBP, then CROWN, then branching | 7 | 3 | 0 | 667.520 s | 85.244 s |
| 1 | Standalone CROWN + branching | 7 | 3 | 0 | 1200.134 s | 300.408 s |
| 2 | BC-IBP + branching | 3 | 1 | 1 | 78.865 s | 80.096 s |
| 2 | BC-IBP, then CROWN, then branching | 1 | 1 | 3 | 150.232 s | 136.900 s |
| 2 | Standalone CROWN + branching | 0 | 1 | 4 | 150.235 s | 136.532 s |

The outcome counts in the table describe the float64 rerun. In the previous
Fraction comparison, the combined method had 6 robust / 1 not robust / 3
timeouts at budget one, while standalone CROWN timed out on all ten. Both
CROWN modes timed out on all five budget-two cases. Faster execution now lets
standalone CROWN discharge all ten budget-one cases and replay an adversary
at budget two. Thus the previous all-timeout standalone result was strongly
influenced by implementation cost. It is not a general limitation of CROWN.

BC-IBP remains fastest here. At budget one the combined method visits the
same 4,858 nodes as BC-IBP and supplies zero additional CROWN prunes from
3,105 CROWN calls. Its CROWN time is 49.925 s; collecting BC-IBP intervals over
all directional splits also costs more than BC-IBP's failure-short-circuit
path. Standalone CROWN visits 10,859 nodes and supplies 4,901 non-root prunes,
but no root certificates. BC-IBP supplies four root certificates. At budget
two the combined method still supplies zero CROWN prunes, while standalone
CROWN supplies 1,280 non-root prunes before its four timeouts or its witnessed
counterexample. The local time-grid relaxation and unchanged DFS therefore
still have substantial costs despite removing rational arithmetic.

A separate arithmetic/timing audit compares the frozen previous source and
the float64 source on identical root domains for samples 1731, 3999 and 6252,
with both standalone and BC-IBP-supplied intermediate intervals. It uses core
2, three unprofiled repetitions per configuration and cold Fraction caches.
All six comparisons have identical integer class-difference lower bounds and
identical intermediate integer time boxes. Standalone median times change
from 7.30--8.23 s to 0.029--0.031 s, a 237--274-fold reduction. With BC-IBP
intervals the medians change from 0.68--1.41 s to 0.0155--0.0165 s, a
44--86-fold reduction. These are matched single-query measurements, distinct
from timeout-capped search totals. Profiling each float64 root query finds
zero calls in `fractions.py`. In particular, sample 1731's standalone root
still has output boxes \[3,4] and integer competitor lower differences -1;
faster arithmetic has not repaired that root's loose local planes.

All 29 affine/search regression tests pass, including exact rational
interpretation of stored float coefficients, signed three-layer matrix
composition, cancellation, integer L1 support with fixed prefixes, subnormal
and strict-threshold cases, and exhaustive canonical-forward checks of signed
IF neurons and searched domains. Static checking passes for the verifier,
search, dependent audit runners and tests. Fresh independent budget-one
oracles again enumerate 8,510 canonical inputs; all 30 budget-one search
verdicts agree with them. Every search witness is replayed with the canonical
forward and checked against the total budget. Budget-two timeouts remain
inconclusive; the saved historical timeout rows are not treated as exhaustive
robustness evidence.

Artifacts are under `results/if_affine_mnist_float64_20261127/`:

- `summary.json`, `cases.csv`, `aggregate.csv`: all 45 searches, six aggregate
  rows, fresh oracles, source/checkpoint hashes, CPU assignment and component
  report hashes.
- `comparison.csv`: matched old/new times and outcome counts.
- `cases/d*_s*/summary.json`: the 15 component reports and their configuration.
- `root_arithmetic_comparison.json`: six matched root comparisons, three
  repetitions each, integer-bound agreement and Fraction-call profiles.
- `fraction_reference_source.txt`: frozen previous experimental source, whose
  SHA256 matches the previous three-method report; an offline audit artifact,
  not a verification fallback.
- `root_arithmetic_check.py`: reproduction of the root audit using that frozen
  source and the canonical current verifier.

A sequential replay, whose timing should be reported separately from the
four-worker comparison, uses a new output folder:

```bash
taskset -c 1 env PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m snnverify.experiments.audits.if_affine_mnist \
  --methods bc_ibp bc_ibp_crown crown \
  --output results/if_affine_mnist_float64_replay
```

For a matched component, also pass `--budgets` and `--sample-ids` and use its
recorded CPU. The root arithmetic audit can be rerun from the repository root
with `PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python
results/if_affine_mnist_float64_20261127/root_arithmetic_check.py`; it pins core
2 and overwrites its diagnostic JSON.

### Budget-three MNIST comparison (2026-11-27)

The float64 experiment is extended to budget 3 on the same cumulative-IF 784→100→100→10 checkpoint, 5 time bins, threshold 100, integer total-L1 threat set and input DFS.

Samples are the five recorded budget-two test inputs: 6252, 1731, 6340, 576 and 6363. Each method receives 30 s per sample, matching the budget-two limit. Four workers retain the previous sample/core assignment on physical cores 1, 3, 5 and 6, with one BLAS/OMP thread; all three methods run sequentially for each sample. All 15 searches are fresh. The verifier, BC-IBP and branch-search source hashes are identical to the preceding float64 comparison, as are the checkpoint hashes. Only the experiment runner is extended for budget-three selection, aggregation and provenance.

Budget 3 uses the budget-two report for sample IDs, baseline labels and the
default timeout. Every budget-three historical oracle is explicitly UNKNOWN;
no budget-two robustness verdict or witness is used to initialize the new
search. The runner records `reference_budget: 2` separately from the tested
budget. Existing budget-one/two cohort selection is unchanged, and aggregate
results now include the requested budget rather than only budgets one and two.

| Method | Robust | Not robust | Timeout | Nodes | CROWN prunes | Sum of search times |
|---|---:|---:|---:|---:|---:|---:|
| BC-IBP + branching | 0 | 1 | 4 | 21,984 | 0 | 128.420 s |
| BC-IBP, then CROWN, then branching | 0 | 0 | 5 | 2,275 | 0 | 150.053 s |
| Standalone CROWN + branching | 0 | 1 | 4 | 5,187 | 1,387 | 137.478 s |

Times sum per-search wall times, including timeouts; they are not parallel
elapsed times. The largest timeout overrun is 0.024 s. No method supplies a
root certificate. Standalone CROWN's 1,387 prunes all occur below the root;
its BC-IBP call count and BC-IBP time remain zero. The combined method attempts
CROWN at all 2,275 visited nodes and obtains zero CROWN pruning certificates.
Its time includes 107.336 s collecting BC-IBP intervals over all directional
budget splits and 35.868 s in CROWN, which prevents it from reaching the
counterexample found by the other methods within 30 s.

| Sample | BC-IBP | BC-IBP then CROWN | Standalone CROWN |
|---:|---|---|---|
| 6252 | Not robust, 8.411 s | Timeout | Not robust, 17.476 s |
| 1731 | Timeout | Timeout | Timeout |
| 6340 | Timeout | Timeout | Timeout |
| 576 | Timeout | Timeout | Timeout |
| 6363 | Timeout | Timeout | Timeout |

Both witnesses for sample 6252 change two input bins by one step each, for
total L1 cost 2, and change the canonical decoded class from 6 to 4. Thus the
witnessed attack already lies inside budget 2. Fresh independent replay of
the saved baseline and witnesses confirms their classes, horizon constraints
and costs. The other four samples remain unresolved at budget 3 under this
30 s limit. The three samples certified by BC-IBP at budget 2 now time out;
these timeouts do not establish an adversarial example or robustness at the
larger budget.

As an additional budget-three correctness check, all three methods are run
on six small signed networks with one or three hidden layers. All 18 search
verdicts agree with independent full enumeration of their 342 admissible
inputs across the six networks, covering both robust and non-robust cases.
This small-network evidence is kept separate from MNIST: no full budget-three
MNIST enumeration is claimed. The runner and dependent verifier/search modules
pass static checking; budget-one/two selection preservation, unknown oracle
provenance at budget three and budget-three aggregation are also checked.

Artifacts are under `results/if_affine_mnist_float64_d3_20261127/`:

- `summary.json`, `cases.csv`, `aggregate.csv`: all 15 searches, three aggregate
  rows, source/checkpoint/runner hashes, CPU assignment, component report
  hashes and independently replayed witness costs.
- `comparison.csv`: budget-two versus budget-three outcomes and times on the
  same five samples.
- `cases/d3_s*/summary.json`: all five component reports and their configuration.
- `small_delta3_oracle_check.json`: the 18 signed-network checks against full
  enumeration, separate from the MNIST comparison.

A sequential replay uses a new output folder; its timing should be reported
separately from the four-worker comparison:

```bash
taskset -c 1 env PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m snnverify.experiments.audits.if_affine_mnist \
  --budgets 3 --sample-ids 6252 1731 6340 576 6363 \
  --methods bc_ibp bc_ibp_crown crown --timeout 30 \
  --output results/if_affine_mnist_float64_d3_replay
```

<!-- unlimited-if-d3:start -->
### Unlimited budget-three MNIST follow-up (2026-11-27)

The same 15 searches use `--no-timeout`: five samples, three methods, the same checkpoint, float64 relaxations, DFS and physical CPU assignment. `None` disables both the branch-search and internal CROWN deadlines; timeouts are JSON null.

No oracle result or previous witness initializes a search.

Completed searches: **11/15**. The four unfinished standalone searches were stopped for the user-requested direct IF LP replacement; completed results are preserved.

The table covers completed searches only; the target is five cases per method.

| Method | Completed | Robust | Not robust | CROWN prunes | Sum of completed times |
|---|---:|---:|---:|---:|---:|
| bc_ibp | 5/5 | 4 | 1 | 0 | 28975.535 s |
| bc_ibp_crown | 5/5 | 4 | 1 | 0 | 89313.832 s |
| crown | 1/5 | 0 | 1 | 2 | 17.572 s |

Independent classification evidence for this specific time horizon is recorded below.
It is separate from the measured methods and is never supplied to their searches.

With three unit-delay weight layers and terminal bin 4, output times are 3 or 4.
Time 3 depends only on input arrivals at 0, first-hidden spikes at 1 and second-hidden
spikes at 2. Thus classification depends only on whether each input time is zero.
Turning a baseline-zero input off costs one; turning a positive-time input on costs
its baseline time. Enumerating all indicator flips with total minimum cost at most 3
therefore covers every classification reachable in the original integer time domain.
The original time domains contain about 100--113 million inputs per sample.

The independent checker uses float64 batches with twice the canonical voltage roundoff
guard to cover both dot implementations. Any threshold-ambiguous candidate is replayed
with the full temporal forward, and every discovered adversary is replayed as well.
The four robust cases had no ambiguous candidates. This check applies to the matched
three-weight-layer, five-bin setting.

| Sample | Independent verdict | Indicator configurations checked | Time |
|---:|---|---:|---:|
| 6252 | not_robust | 2048 / 158562 | 0.015 s |
| 1731 | robust | 329564 / 329564 | 2.356 s |
| 6340 | robust | 368929 / 368929 | 2.586 s |
| 576 | robust | 352241 / 352241 | 2.407 s |
| 6363 | robust | 212021 / 212021 | 1.543 s |

The independent results are four robust cases and one verified cost-one adversary
for sample 6252 (class 6 to 4). Their summed check time is 8.908 s, excluding data loading.
The reduction agrees with 1,250 full temporal executions on ten small signed networks,
reachable indicator sets at all 125 small input centers, and 500 additional MNIST
temporal executions. Source/checkpoint hashes and witness replay are recorded separately.

Artifacts: `results/if_affine_mnist_float64_d3_unlimited_20261127/` contains live
`summary.json`, `cases.csv`, `aggregate.csv`, per-case reports/logs, `domain_sizes.json`,
`earliest_output_oracle.py`, its result/validation JSON, and `collect_results.py`.
The collector refreshes completed-search records and this section as each method ends.
`active_searches` reports process elapsed times; individual search node counts are saved
when that method finishes. Independent oracle evidence is not counted as a BC-IBP or CROWN result.

Replay a component with the canonical runner's `--budgets 3 --sample-ids ID` and
`--methods bc_ibp bc_ibp_crown crown --no-timeout`, using a new output folder and
the recorded CPU. A sequential replay has a different timing protocol from the four-worker run.
<!-- unlimited-if-d3:end -->

#### Execution interruption and restart (2026-11-28)

A status check found that the search workers and collector had exited; the available logs do not record their termination cause. The last saved collector update was 2026-11-27 10:44 UTC (19:44 KST).

Four completed method results are preserved: all three methods found an adversary for sample 6252, and BC-IBP certified sample 6340 after 2,266.632 s and 297,540 nodes.

At 2026-11-28 07:15 UTC (16:15 KST), the remaining eleven method searches were
restarted in a detached tmux session, retaining the same source/checkpoint
hashes, CPU assignment and unlimited time settings. Sample 6340 continues with
the combined method; samples 1731, 576 and 6363 restart their incomplete BC-IBP
searches. Completed methods are skipped. Incomplete branch frontiers were not
saved and therefore restart from the root. Reported completed-method times
exclude computation spent in interrupted attempts; they must not be interpreted
as uninterrupted end-to-end compute totals.

The dedicated tmux socket is `snn-if-d3-unlimited`, session `d3-unlimited`.
Four search windows and a collector window were confirmed running after the
launching command had exited. `execution_events.json` in the experiment folder
records the interruption/restart and retained-result count. The live summary
and automatically generated table above report completed results and current
processes separately.




#### Live dashboard (2026-11-28)

The read-only dashboard is available at <http://127.0.0.1:8765/> in the Codex browser preview.

It reads the canonical experiment summary every ten seconds and displays per-sample/method results, completed-run counts, queued work, process elapsed times and method aggregates. The collector continues to update the underlying summary about every thirty seconds. The dashboard marks unfinished states as unconfirmed if the summary is older than ninety seconds or a refresh fails; a completed experiment remains complete after the collector exits. Separate classification-oracle evidence is shown in its own expandable section and is not added to the measured methods' counts.

The source files are `index.html` and `dashboard.ts` in the unlimited
experiment directory; `dashboard.js` is generated from that TypeScript source.
The preview server serves only that experiment directory, binds loopback,
and runs in the `dashboard` window of the existing detached tmux session.
`dashboard_connection.json` records the URL and refresh intervals. This view
does not change or restart any verification search.


<!-- direct-lp-if-d3:start -->
### Direct IF firing-time LP comparison (2026-11-30)

This run replaces the analytical time-grid neuron planes with LP planes of the direct integer IF firing-time function. The master LP maximizes its lower plane or minimizes its upper plane at the local box midpoint.

Missing graph constraints are supplied by exact integer separation until no violating input exists. The graph retains signed weights, strict crossings, first-crossing history and the terminal clamp. A conservative canonical-float64 voltage band is used unless all dyadic sums are provably exact. Solver UNKNOWN/failure never supplies a certificate and never falls back to analytical time-grid planes.

The checkpoint is 784→100→100→10 with five time bins and threshold 100; budget is
3 on samples 6252, 1731, 6340, 576 and 6363. All three methods are rerun with no time
limit, one BLAS/OMP thread and the same per-case physical CPU assignment. CROWN
back-substitution remains float64 and begins with direct output differences.

Completed searches: **5/15**. Unfinished searches continue without a time limit.

The table counts finished searches; errors are not robustness certificates.

| Method | Finished | Robust | Not robust | Errors | LP solves | Separation checks | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| bc_ibp | 4/5 | 3 | 1 | 0 | 0 | 0 | 24483.817 s |
| bc_ibp_crown | 1/5 | 0 | 0 | 1 | 82 | 648 | 435.085 s |

Artifacts: `results/if_affine_mnist_direct_lp_d3_20261130/`. The live summary and dashboard
include per-neuron LP stage, generated constraints and separation statistics.
The previous analytical experiment is preserved separately as the reference.
Independent classification-oracle evidence is used only to check completed verdicts;
it is never supplied to measured searches, their LP fits or their initial witnesses.
<!-- direct-lp-if-d3:end -->

### Direct LP implementation and validation

The `direct_lp` option is owned by `IFDirectLPOptimizer` in `code/snnverify/verification/if_affine.py`. For each neuron it optimizes an unrestricted affine lower plane at the midpoint of the neuron's input box.

Every input in that integer box supplies the constraint that the plane is no larger than the neuron's firing time. The upper plane is obtained by solving the same problem for the negative firing time. These are local midpoint objectives; they do not optimize all neuron slopes jointly for the final classification margin.

The domain here is the actual integer time-bin domain of the MNIST IF model.
This differs from the continuous order-cell closure used in the earlier small
IF example. Neither the neuron LP nor its separation step is restricted to a
sampled subset of the graph. Initial graph points seed a smaller master LP;
an exact integer solver then finds any point where the candidate plane fails,
and those points become additional LP constraints. A plane is accepted only
when every output-time case is proved to have no violating input. Splitting
by output time enforces both the current crossing and all earlier noncrossings,
so inhibitory weights cannot erase a spike that has already occurred.

HiGHS solves the master LP in float64. Candidate coefficients and intercepts
are interpreted as exact dyadic rationals in the graph check. An outward
intercept correction covers master-constraint roundoff. The firing graph
also encloses the canonical float64 voltage calculation with its existing
roundoff guard; the band is zero when all partial sums are provably exactly
representable. Thus graph validity is checked exactly, while numerical
optimality of the midpoint objective retains the LP solver's tolerance.
No unproved LP output, solver UNKNOWN, or analytical time-grid fallback can
be counted as a CROWN certificate.

CROWN still back-substitutes output differences through batched float64
matrices. One optimizer per method execution reuses only fully certified
local planes with identical weights and normalized input boxes; the cache is
bounded at 1,024 neurons. Exact BC-IBP constants are allowed in the hybrid,
while standalone CROWN makes no BC-IBP calls. All three measured searches
start fresh; the independent classification oracle checks finished verdicts
only and supplies no constraints, witnesses or warm starts.

Validation before the matched run: **42 tests passed**, including exhaustive
signed small-neuron graph containment, agreement with fully enumerated graph
LP midpoint optima, canonical floating-point threshold cases, shared-ancestor
cancellation, all three branch methods, cache validity, and rejection of an
external solver UNKNOWN. Static checking passed for the affected Python
interfaces and the strict TypeScript dashboard. The live dashboard was checked
against real LP progress, including mobile layout and JavaScript errors.

The matched experiment stores an immutable package and checkpoint snapshot in
`results/if_affine_mnist_direct_lp_d3_20261130/source/`, so queued sample 1731
uses exactly the same numerical implementation as the already running cases.
The previous analytical run stopped at 11 completed searches; its measurements
and original numerical sources are preserved separately. No old measurements
are reused as new direct-LP measurements. A persistent tmux session runs the
new workers and collector without search or solver deadlines. The collector
updates the table above as methods finish. Per-neuron LP solves, separation
checks, generated constraints, certified-neuron counts and separate solver
times appear in the live progress; counts in the completed-search table exclude
work still in progress.

<!-- linf-if-d3:start -->
### MNIST IF comparison with an L-infinity radius of three (2026-11-30)

This run replaces the analytical time-grid neuron planes with LP planes of the direct integer IF firing-time function. The master LP maximizes its lower plane or minimizes its upper plane at the local box midpoint.

Missing graph constraints are supplied by exact integer separation until no violating input exists. The graph retains signed weights, strict crossings, first-crossing history and the terminal clamp. A conservative canonical-float64 voltage band is used unless all dyadic sums are provably exact. Solver UNKNOWN/failure never supplies a certificate and never falls back to analytical time-grid planes.

The checkpoint is 784→100→100→10 with five time bins and threshold 100; coordinate radius is
3 on samples 6252, 1731, 6340, 576 and 6363. All three methods are rerun with no time
limit and one BLAS/OMP thread; each sample/method has its own assigned CPU. CROWN
back-substitution remains float64 and begins with direct output differences.

Completed searches: **1/15**. Unfinished searches continue without a time limit.

The table counts finished searches; errors are not robustness certificates.

| Method | Finished | Robust | Not robust | Errors | LP solves | Separation checks | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| ibp | 1/5 | 0 | 1 | 0 | 0 | 0 | 4.150 s |

Artifacts: `results/if_affine_mnist_direct_lp_linf3_ipm_20261130/`. The live summary and dashboard
include per-neuron LP stage, generated constraints and separation statistics.
The preceding L1 experiment is preserved separately; its verdicts do not transfer.

The input domain is the integer box with independent coordinate radius 3, clipped
to bins 0 through 4. Its interval methods are IBP and IBP followed by CROWN;
there is no shared-budget allocation, directional split or knapsack. Standalone
CROWN uses no IBP intervals. All 15 searches are independent workers, so a slow
neuron LP does not prevent another method or sample from starting. The L1
classification oracle does not apply to this larger domain and is not used.
<!-- linf-if-d3:end -->

### L-infinity witness results and the five-bin horizon

All five matched MNIST cases are **not robust at L-infinity radius 1**, and therefore also not robust at radius 3. The independent witness check sets each input time to `min(4, original_time + 1)` and replays the canonical temporal forward.

It does not initialize any measured search or replace its result.

| Sample | Original prediction | Prediction after the radius-one delay | Output times |
|---:|---:|---:|---|
| 6252 | 6 | 0 | All ten are 4 |
| 1731 | 3 | 0 | All ten are 4 |
| 6340 | 2 | 0 | All ten are 4 |
| 576 | 3 | 0 | All ten are 4 |
| 6363 | 7 | 0 | All ten are 4 |

This follows from the current horizon and model semantics: every delayed input
arrives at time 1 or later. Three unit-delay weight layers cannot produce an
output spike before time 4. The terminal clamp is also 4, so all output times
are 4, and the canonical argmin tie-break selects class 0. This explains the
failure in the present 784→100→100→10, five-bin setting; it is not an empirical
claim about IF networks with arbitrary horizons.

The same check also replayed coordinate radius 3 directly, with the same five
prediction changes. Exact witness arrays, their L1 and L-infinity distances,
checkpoint hashes, and all output times are saved in
`results/if_affine_mnist_direct_lp_linf3_20261130/uniform_delay_witnesses.json`.
The adjacent `uniform_delay_check.py` replays them using the frozen package.
These are direct counterexamples, not CROWN certificates or measured-method
completions. The dashboard displays them in a separate panel.

Implementation: `IFTimeDomain` now represents L1 or L-infinity domains through
an explicit norm enum. Fixing a coordinate does not consume another
coordinate's L-infinity radius. Linear support uses the clipped box endpoints.
The L-infinity interval methods are named `ibp` and `ibp_crown`; they perform
no directional budget splits or knapsack calls. Their first layer and the
existing budget-coupled first layer share the same later-layer IF interval
propagation. CROWN still fits direct IF planes by LP, checks them by exact
integer separation and back-substitutes output differences. Standalone CROWN
uses neither IBP nor BC-IBP intervals.

Validation: 50 tests passed across the L-infinity, direct-LP and existing IF
affine suites. New tests exhaustively check clipped-domain linear support,
fixed prefixes, signed deep interval containment, all three L-infinity branch
methods against canonical enumeration, and backward margin bounds. Static
checking covers the changed Python interfaces, and the dashboard compiles
with strict TypeScript.

The measured searches remain a separate 15-worker experiment, with one CPU
per sample/method, one BLAS/OMP thread, identical branching and no deadlines.
Initial sample 6252 IBP found its own counterexample in 4.147 seconds and 608
nodes, at L-infinity distance 1 and L1 distance 2. HiGHS failures in the CROWN
methods are recorded as errors, not as robustness or counterexample results.
Temporary 60-second solver probes did not establish a completed replacement
bound; the measured numerical implementation and solver were retained.
The preceding L1 experiment runs from its own frozen package. Source/checkpoint
snapshots and worker commands make both protocols reproducible.

### Reproduced LP solver failures and the interior-point change (2026-11-30)

The repeated CROWN errors occurred while constructing the first nonconstant neuron's local IF planes, before backward CROWN could run. Two actual failing master LPs were captured without replacing the solver, the graph, or the fitter.

Both are first-layer, first-neuron lower planes for the L-infinity radius-three experiment. Their arrays are saved in `results/if_affine_lp_diagnosis_20261130/` and copied into regression fixtures.

| Sample | Master iteration | Constraints | Variables | Default/simplex | Interior-point | Midpoint optimum |
|---:|---:|---:|---:|---|---|---:|
| 576 | 22 | 251 | 785 | UNKNOWN, about 0.45 s | Optimal, about 0.70 s | 1.5 |
| 1731 | 59 | 547 | 785 | UNKNOWN, about 5.92 s | Optimal, about 4.13 s | 1.5 |

Each solver comparison uses identical arrays, not a new graph fit with different
cuts. HiGHS 1.12.0's default solver logs show the EKK dual simplex path. Explicit
`highs-ds` reproduces the same failure. Turning presolve off does not fix it.
Explicit `highs-ipm` succeeds with presolve on or off. SciPy 1.17.1 reports the
failed native status 15 as status 4, with model status UNKNOWN and primal status
Infeasible; this is not a mathematical infeasibility certificate.

The constant lower plane zero satisfies every stored constraint strictly, with
at least one unit of slack. Thus the failure cannot mean the local IF bounds do
not exist. Matrix entries have magnitude at most 2 and the right-hand sides are
between 1 and 4. The numerical ranks are 208 and 501 respectively; many equivalent
coefficient directions remain unconstrained. This degeneracy is a plausible
trigger for the native simplex failure. The observations isolate the failing
algorithm but do not identify a particular internal pivot or library defect.

The canonical `IFDirectLPOptimizer` now uses `highs-ipm` for all direct-IF master
LPs. The mathematical LP, midpoint objective, free slopes, conservative intercept
correction and exact graph separation are unchanged. This is not a replacement
by analytical time-grid planes. A successful master LP is still only a candidate;
it must pass separation before the neuron can be certified.

Failures now have an explicit observation hook. The MNIST runner saves the actual
objective, matrix and right-hand side under `lp_failures/`, together with solver
status, sample, method, layer, neuron, side, iteration and source hashes. A failed
solver never supplies a certificate. Captured-problem regression tests exercise
the production master solver directly; separate exhaustive graph tests cover
soundness and optimality of completed local fits.

Artifacts include `reproduce.py`, `analyze.py`, per-sample `failed_lp.npz`, solver
comparisons, the native simplex log and a hash-verified archive of the pre-fix
source. The L-infinity comparison has restarted as 15 fresh interior-point
searches in `results/if_affine_mnist_direct_lp_linf3_ipm_20261130/`, using the same
15 CPU assignments and no deadlines. The previous attempt's nine finished
records are retained separately, including its errors. The earlier L1 searches
continue from their own immutable packages. Validation passed 53 tests and
static checking of the affected Python interfaces. Solving the captured master
problems does not establish completion of the full MNIST CROWN search or all
of a neuron's subsequent constraint-generation iterations.

### SMT-only local IF bounds and backward CROWN (2026-12-09)

The DIRECT_SMT option synthesizes both slopes and intercepts with Z3, without calling an external LP solver or the old LP--SMT counterexample loop. Its objective is the same local input-box midpoint objective as DIRECT_LP.

This does not jointly optimize every local plane for the final network margin.

The implementation is owned by code/snnverify/verification/if_smt.py. It reuses
the exact integer IF graph from if_affine.py, including signed weights, strict
threshold crossings, simultaneous arrivals, first-crossing history, the delay
and terminal clamp. The existing canonical-float64 voltage band is retained.
Thus exact optimality refers to this graph relation; when the band is nonzero,
the relation can be wider than the canonical forward function.

There are two explicit ways to establish a local optimum.

1. A valid constant bound is midpoint-optimal among all affine bounds if two
   graph points average to the input-box midpoint and both have that output
   value. Z3 searches for these witnesses, the exported points are checked
   exactly, and an independent SMT query proves whole-graph validity. This
   certificate proves free-slope optimality rather than merely optimizing a
   fixed zero slope.
2. Otherwise all affine coefficients remain unknown and all input times are
   universally quantified. A coefficient times a bounded integer input is
   expressed as a sum of ITE terms with constant multipliers, avoiding
   variable-variable multiplication. Z3 qe2 eliminates the input quantifiers;
   Optimize then solves the resulting quantifier-free formula. The optimum
   must have equal exact rational objective bounds and an attaining model.
   Separate SMT queries exclude every strictly better free-slope plane and
   refute violations of the extracted plane against the original IF graph.

Quantified formulas are never passed directly to Optimize in this verifier.
The installed Z3 4.8.16 reports that quantified optimization is unsupported.
Adding explicit objective bounds can make such a call return SAT without
establishing the desired optimum, so a SAT return alone is insufficient.
General quantified reasoning also has no blanket completeness guarantee;
see the [Z3 quantifier documentation](https://microsoft.github.io/z3guide/docs/logic/Quantifiers/).
Z3's own optimization portfolio includes linear-arithmetic optimization;
"SMT-only" here means one SMT toolchain rather than the absence of internal
linear optimization. See the [Z3 optimization documentation](https://microsoft.github.io/z3guide/docs/optimization/intro/).

Exact rational certificates are available through IFSMTOptimizer.fit_certificate.
The CROWN interface converts them to float64 with an exact bound on coefficient
conversion error and an outward intercept adjustment. The batched backward
implementation still starts from each output-class difference. There is no
separate output-lower-minus-output-upper path. Both optimizers implement the
same IFNeuronAffineOptimizer interface. The public optimizer argument replaces
the previous LP-specific argument, and all active callers have been migrated.

Only fully certified neuron pairs enter the bounded cache. UNKNOWN, timeout,
incomplete quantifier elimination and solver failure never supply a bound.
SMT progress records the current stage, layer, neuron and side independently
of LP statistics. The MNIST runner accepts --relaxation direct_smt.

#### Matched local comparison

Each row fits both neuron bounds over the integer box \[0,4]^n, with threshold 100, delay 1 and terminal 4. Both methods use the same midpoint objective, fresh isolated worker processes and one BLAS/OMP thread.

Times exclude process imports but include fitting and certificate checks. Canonical-forward enumeration for fan-in at most four occurs only after fitting and supplies no constraints or warm starts. Weights are stored in each row of the report.

| Fan-in | SMT-only seconds | LP--SMT seconds | Exact SMT midpoint lower, upper | Peak RSS MB, SMT / LP |
|---:|---:|---:|---|---:|
| 2 | 0.072 | 0.025 | 2.5, 4 | 719.6 / 714.7 |
| 3 | 0.139 | 0.075 | 1, 3.75 | 720.6 / 716.1 |
| 4 | 0.411 | 0.043 | 2.5, 4 | 720.6 / 715.8 |
| 6 | 0.051 | 0.158 | 1, 4 | 716.0 / 716.4 |
| 8 | 0.053 | 0.444 | 1, 4 | 715.6 / 717.9 |
| 16 | 0.083 | 1.198 | 1, 4 | 716.7 / 719.4 |
| 32 | 0.136 | 3.179 | 1, 4 | 716.8 / 723.2 |

RSS includes the common Python/Torch import baseline and must not be read as
solver-only storage. The 6--32 input examples admit constant optima on both
sides; their speed does not establish fast generation of nonconstant bounds
at those dimensions. The nonconstant 2--4 input examples are slower than
LP--SMT. Numerical midpoint values agree with the complete-graph LP or the
certified LP--SMT result within the latter's conservative float64 correction.

Artifacts: results/if_smt_verified_20261209/summary.json, summary.csv and its
source snapshots. Earlier qe and qe2 comparisons remain separately in
results/if_smt_20261209/ and results/if_smt_qe2_20261209/. Native qe stalled at
four inputs with a five-second budget; qe2 resolved that case. No prior
measurements have been overwritten or relabeled.

#### Actual MNIST first-neuron diagnosis

The deep smoke test uses the existing 784--100--100--10 checkpoint, sample 6252, L-infinity radius 3, standalone CROWN and a ten-second search budget. It returns timeout after 10.034 seconds at the root, with zero CROWN prunes.

It does not provide a network robustness verdict.

For layer 1, neuron 0, the lower plane has exact midpoint-optimal value 1.
Its two witness inputs average to the midpoint of the clipped local box,
which is generally different from the original image. Replaying both points
through the canonical forward gives first-neuron time 1, and the guarded
graph's ranges are \[1,1]. The single-side certificate and witness coordinates
are saved in results/if_smt_mnist_diagnosis_20261209/first_neuron_lower_certificate.json.

The initial upper-side two-point query timed out even with a sixty-second
budget. Its failure has an exact structural explanation: at time bin 2 the
minimum combined voltage over a point and its reflection is about 809.814,
whereas both terminal-time executions would require a combined voltage at
most about 200, including the roundoff band. The shared graph now computes
these coordinatewise exact paired-voltage extrema and rejects such impossible
two-point certificates before asking SMT to search for them.

This only excludes that sufficient two-point certificate. It does not prove
that the constant upper plane 4 is suboptimal, because more general convex
combinations could still establish it. Four-point, Boolean-arrival,
rounded-weight necessary-condition and finite-domain diagnostic encodings did
not resolve this case within their recorded 5--20 second solver limits.
Z3 5.5.0 was tested in an isolated temporary installation; the base environment
remains on 4.8.16. The four-point linear one-hot diagnostic includes a replayable
SMT-LIB file. These experimental encodings are not alternate production paths.

After the paired-voltage check was added, the deep smoke test reaches upper
quantifier elimination instead of spending its budget on the impossible
two-point query. It still does not finish the first neuron's upper bound.
Recorded time is 7.557 seconds in quantifier elimination and 0.195 seconds
in SMT checks; one lower-side constant optimum is established, while the
completed-neuron-pair count remains zero.

Artifacts: results/if_smt_mnist_verified_20261209/summary.json and the separate
diagnostic directory results/if_smt_mnist_diagnosis_20261209/. None of these
results resumes the stopped unlimited experiments or uses their independent
adversarial witnesses as measured-search inputs.

#### Validation and remaining scope

The existing 53 tests and 21 SMT tests pass together: 74 passed.

Checks cover all small signed input points, exact midpoint optima, threshold equality, canonical float64 threshold cases, safe rational-to-float conversion, shared ancestor cancellation, L1 and L-infinity search, cache equivalence, progress observations, timeout and UNKNOWN rejection, and exact paired-voltage extrema. The SMT tests also pass with isolated Z3 5.5.0. Static checking passes for the eight affected source and test interfaces.

The signed finite-domain IF backend is implemented and connected to CROWN;
practical deep MNIST completion remains unresolved. Continuous-time alpha-PSP
LIF is not implemented in this SMT backend. Its input-gap dependence,
Lambert W crossings, silence and deadline semantics cannot be replaced by
the integer IF encoding.

## Incremental Gurobi CROWN bounds (2026-12-09)

The incremental fork returns valid neuron planes before any expensive work and keeps every earlier certificate while spending more LP rounds.

The owner is `code/snnverify/verification/if_incremental.py`; it feeds the existing float64 output-difference back-substitution in `if_affine.py` through the `incremental` relaxation. DIRECT_LP and its measurements remain a separate baseline. No SMT query is made on this path.

### Construction and validity

Round zero is the analytical TIME_GRID plane pair and performs no LP solve. Later rounds keep one persistent continuous Gurobi LP per neuron and input box.

It holds arrival indicators tied to their shared input time, per-bin crossing states and the prefix OR of the first crossing. For an integer input time `s` in `[lo, hi]` the indicators are monotone and sum to `hi - s`. Crossing rows use the same dyadic weights and canonical-forward voltage band as DIRECT_LP, so the polyhedron is an outer relaxation, not an exact encoding of the strict threshold.

Refinement adds, in order:

- Threshold cover cuts found greedily from the fractional LP point. Their
  sufficiency is checked with exact rational weights, independent of that point.
- Prefix covers: a first crossing by a bin needs enough excitatory arrivals by
  that bin, and later inhibition cannot revoke it.
- When covers stop producing cuts, a continuous disaggregation over the
  first-output bin. Each component carries its own copies of the arrivals,
  the earlier noncrossings and its crossing. No integer variable is introduced.
- From round three, first-layer rows for the shared L1 input budget (the exact
  per-input displacement cost written on arrival indicators) and a sparse set
  of guaranteed input time gaps. They apply to layer one only and are keyed by
  the root input domain; child domains may reuse them, never the reverse.

Every returned plane is rebuilt from the LP dual multipliers in exact dyadic
arithmetic: inequality multipliers are clipped to their valid sign, and the
remaining stationarity residual is minimized over the explicit variable box.
Solver feasibility tolerances are therefore not trusted. A timeout, a solver
error or an unfinished round leaves the previous planes in place.

`IFIncrementalVerifier` keeps, per competitor class, the best certified margin
across rounds. From round three it also re-scores stored planes by the actual
CROWN margin (at most 128 trial substitutions per call) instead of the local
midpoint value. Margin improvement per round is not guaranteed; only
non-regression of the retained margin is.

### Small exhaustive audit

`results/if_incremental_20261209/final/summary.json` (seed 42, source hashes
recorded) compares every admissible input with the canonical forward.

| Rounds | Small networks proved (113 robust of 125) | Deep networks proved (12 robust of 12) | Local lower optimum reached (of 121) | Local upper optimum reached (of 121) |
|---:|---:|---:|---:|---:|
| 0 | 82 | 2 | 57 | 90 |
| 1 | 98 | 3 | 73 | 94 |
| 2 | 102 | 7 | 117 | 117 |
| 4 | 106 | 7 | 119 | 120 |
| 8 | 110 | 8 | 121 | 120 |

No non-robust case was certified in any round. Deep networks have hidden depth
1, 3, 7 and 15, width three and L1 budget one. Seven robust networks stay
unproved after eight rounds: three small ones and four deep ones (depth 3, 7,
7 and 15). The local columns compare the midpoint value with a separate
full-graph LP over all enumerated inputs; they are small-fan-in cases only.

The reference neuron (weights 200 and -200, box 0..4) moves its lower midpoint
value from 1 to the optimum 2.5 at round two; its upper value is already 4.

### Large fan-in: the midpoint objective is already optimal

For the first neuron of the 784-input MNIST layer (five samples, L-infinity radius three) the lower midpoint value stays at 1 in every round.

This is not slack in the relaxation: `find_if_midpoint_minimum` constructs two genuine inputs that average to the box midpoint and both fire at time 1, so no valid affine lower bound can exceed 1 there. The upper midpoint value also stays at 4 through eight rounds, with one LP of about 13,000 variables and 23,500 rows and 3 to 21 s per neuron. Improving the local midpoint objective is therefore the wrong target at this fan-in; only planes chosen for the final class margin can help.

### Full MNIST network at the root, with BC-IBP intervals

This is a root-only probe on 784→100→100→10 (five bins, threshold 100), not a search and not a timing benchmark.

Without external intervals the incremental verifier does not move: on sample 1731 with L1 budget 1 its own CROWN intervals leave 44 to 88 first-layer neurons unstable where enumeration finds 11, and every competitor margin stays at -1 through four rounds (65 s, 2,508 LP solves).

`IFIncrementalVerifier` therefore accepts `layer_intervals`. The probe passes
the root BC-IBP union over directional budget splits, as `bc_ibp_crown` does.
Each cell is: weakest competitor margin / competitor classes still unproved /
seconds for that refinement call (one thread, 120 s limit per call, none hit).

| Sample | L1 budget | BC-IBP proves root | Unstable neurons per layer | Round 0 | Round 1 | Round 2 |
|---:|---:|---|---|---|---|---|
| 6252 | 1 | no | 21/31/4 | -0.44 / 4 / 0.3 s | -0.36 / 4 / 1.4 s | -0.36 / 4 / 2.3 s |
| 6252 | 2 | no | 27/45/6 | -1.65 / 7 / 0.3 s | -1.65 / 7 / 6.2 s | -1.65 / 7 / 23.5 s |
| 6252 | 3 | no | 32/76/10 | -1.41 / 9 / 0.5 s | -1.40 / 9 / 11.1 s | -1.40 / 9 / 71.8 s |
| 1731 | 1 | yes | 11/12/1 | -0.55 / 0 / 0.1 s | -0.51 / 0 / 0.7 s | -0.51 / 0 / 1.5 s |
| 1731 | 2 | no | 17/21/4 | -1.25 / 3 / 0.2 s | -1.13 / 3 / 3.5 s | -1.13 / 3 / 15.3 s |
| 1731 | 3 | no | 24/55/10 | -4.89 / 9 / 0.3 s | -1.76 / 9 / 8.0 s | -1.76 / 9 / 51.2 s |
| 6340 | 1 | yes | 8/15/0 | 1.00 / 0 / 0.1 s | 1.00 / 0 / 0.6 s | 1.00 / 0 / 1.1 s |
| 6340 | 2 | no | 15/30/3 | -0.23 / 1 / 0.2 s | -0.17 / 1 / 3.4 s | -0.17 / 1 / 13.0 s |
| 6340 | 3 | no | 18/39/8 | -1.51 / 7 / 0.3 s | -1.42 / 7 / 5.9 s | -1.42 / 7 / 35.2 s |
| 576 | 1 | yes | 10/19/0 | 1.00 / 0 / 0.1 s | 1.00 / 0 / 0.7 s | 1.00 / 0 / 1.2 s |
| 576 | 2 | no | 22/39/5 | -0.81 / 2 / 0.3 s | -0.34 / 2 / 4.7 s | -0.34 / 2 / 19.1 s |
| 576 | 3 | no | 26/54/8 | -2.61 / 9 / 0.4 s | -1.99 / 7 / 8.8 s | -1.99 / 7 / 47.3 s |
| 6363 | 1 | yes | 8/19/1 | -0.00 / 0 / 0.1 s | -0.00 / 0 / 0.5 s | -0.00 / 0 / 0.8 s |
| 6363 | 2 | no | 16/35/4 | -0.50 / 3 / 0.2 s | -0.38 / 3 / 3.4 s | -0.38 / 3 / 20.0 s |
| 6363 | 3 | no | 22/53/9 | -1.79 / 9 / 0.3 s | -1.56 / 9 / 7.3 s | -1.56 / 9 / 41.2 s |

Findings:

- No root is newly certified. In all eleven cases that BC-IBP leaves open, the
  incremental certificate is still open after two rounds; only sample 576 at
  budget 3 reduces the number of open classes (9 to 7). Sample 6252 is recorded
  as not robust at budgets 1 and 2, so its three rows cannot be certified.
- Round one (plain LP planes from duals, tens of cuts) gives the whole measured
  gain, largest on sample 1731 at budget 3 (weakest margin -4.90 to -1.76).
- Round two adds the first-output-bin disaggregation: 200,000 to 700,000 rows
  at budgets 2 and 3, 2 to 7 times the round-one time, and no change in the
  weakest margin in any case. On sample 1731 a four-round call hit the 120 s limit at budgets 2 and 3
  with no further gain.
- The four budget-1 roots BC-IBP already proves are also proved at round zero.

Artifacts: `results/if_incremental_20261209/mnist_root/` (`probe.py`,
`rows.jsonl`). Whether these root margins help inside the branch-and-bound
search has not been measured.

### Reproduction

Commands and output locations for reproducing the incremental-bound audit.

```
python -m snnverify.experiments.audits.if_incremental \
  --output results/if_incremental_20261209/final --random-cases 120 \
  --rounds 0 1 2 4 8 --deep-depths 1 3 7 15 --mnist-data data/mnist/MNIST/raw
pytest code/tests/test_if_incremental.py
```

Gurobi 14 is required (`pip install -e .[if-gurobi]`). The MNIST models exceed
the size-limited license (about 13,000 variables for one first-layer neuron). Earlier snapshots of the same
day (`initial/`, `objective_aware/`, `improved/`, `deep/`) are kept for
comparison and were produced by earlier source states.

## TIME_SHIFT root comparison (2026-12-19)

The translating-line relaxation [[if-time-shift]] does not certify more root cases than box IBP on MNIST IF L-infinity boxes, and is roughly level with TIME_GRID.

Setting: historical MNIST IF network 784-100-100-10, five bins, threshold 100. The first 100 correctly classified test images; for each, a random subset of 10, 20, 40, 80 or 160 pixels is freed by an L-infinity radius of 1 or 2 and the rest are fixed, because the full radius-one box is never robust. This gives 1000 root domains. No branching. Thirty random points of each box are replayed; 181 domains have a replayed counterexample and no certified domain has one.

| free | radius | box IBP | TIME_GRID | TIME_SHIFT | TIME_GRID + IBP boxes | TIME_SHIFT + IBP boxes |
|---|---|---|---|---|---|---|
| 10 | 1 | 84 | 81 | 84 | 77 | 84 |
| 10 | 2 | 82 | 81 | 82 | 79 | 82 |
| 20 | 1 | 68 | 66 | 67 | 62 | 67 |
| 20 | 2 | 62 | 61 | 62 | 59 | 62 |
| 40 | 1 | 43 | 42 | 43 | 38 | 43 |
| 40 | 2 | 40 | 39 | 37 | 40 | 38 |
| 80 | 1 | 12 | 12 | 12 | 11 | 12 |
| 80 | 2 | 8 | 8 | 7 | 8 | 6 |
| 160 | 1 | 1 | 1 | 1 | 1 | 0 |
| 160 | 2 | 0 | 0 | 0 | 0 | 0 |
| total of 1000 | | 400 | 391 | 395 | 375 | 394 |

Entries are certified domains out of 100. "+ IBP boxes" passes the box-IBP layer intervals as `layer_intervals`; without them each method derives its own boxes by back-substitution.

- Neither CROWN variant certifies a domain that box IBP misses (0 of 1000 for both). Box IBP certifies 5 that TIME_SHIFT misses and 9 that TIME_GRID misses.
- TIME_SHIFT against TIME_GRID, own boxes: 8 domains only TIME_SHIFT, 4 only TIME_GRID. The weakest competitor margin is better in 190 domains, equal in 413 and worse in 397; mean difference -0.167 bins.
- With IBP boxes: 25 only TIME_SHIFT, 6 only TIME_GRID; margin better in 230, equal in 414, worse in 356; mean difference +0.069 bins.
- TIME_SHIFT is tighter where few pixels are free and looser at 80 and 160 free pixels, where firing windows are wide and the fixed-slope lines flatten.
- Mean seconds per root on an otherwise idle machine (first run, 2026-12-16): box IBP 0.001, TIME_GRID 0.064, TIME_SHIFT 0.117 (two fits per layer), TIME_GRID with IBP boxes 0.028, TIME_SHIFT with IBP boxes 0.026. The seconds stored in `rows.json` come from the 2026-12-19 rerun, which shared the machine with seven other jobs and is about 3.5 times slower across all methods.
- A variant that fitted a slope-free chord when the firing window holds a single instant dropped TIME_SHIFT to 369 of 1000: the chord is tighter at the box centre but falls further below the window elsewhere in the box, which hurts after back-substitution. It was removed.

Soundness checks: exhaustive integer enumeration of 400 single neurons and 150 three-layer L-infinity networks found no violated plane, interval or certificate; `code/tests/test_if_time_shift.py` keeps a reduced version.

Reproduce with `python -m snnverify.experiments.audits.if_time_shift --samples 100` from `code/`. Artifacts: `results/if_time_shift_20261216/rows.json` and `summary.json`. DIRECT_LP was not run in this comparison.

## TIME_SHIFT on ETTFS MNIST MLPs (2026-12-19)

On the ETTFS-trained deep MNIST MLPs the time-shift CROWN certificate equals box IBP on every root domain: same certified set, same margin, same unstable-neuron counts.

Setting: paper-mode fused ETTFS MLPs (`models/ettfs/ettfs_mnist_mlp_*/verification/fused_paper.pt`), TTFS input coding, threshold 1, per-step bias, non-strict firing, same-bin transmission, earliest-spike decoder. The verifier is `code/snnverify/verification/ettfs_affine.py`, which reuses the time-shift fit with `delay=0`, a bias ramp and `strict=False`, refits twice and intersects with the box. For each of 100 correctly classified test images, 10, 20, 40, 80, 160, 320 or 784 random pixels are freed by an L-infinity radius of 1 or 2: 1400 root domains per model, 30 random replays each. No certified domain has a replayed counterexample.

| model (bins, hidden) | box IBP | TIME_SHIFT CROWN | CROWN only | margin better | replayed counterexample |
|---|---|---|---|---|---|
| q5, 100x100 | 415 | 415 | 0 | 0 | 204 |
| q5, 200x200 | 374 | 374 | 0 | 0 | 183 |
| q5, 200x200x200 | 191 | 191 | 0 | 0 | 202 |
| q5, 200x5 | 95 | 95 | 0 | 0 | 208 |
| q16, 200x200 | 301 | 301 | 0 | 0 | 178 |
| q16, 200x200x200 | 174 | 174 | 0 | 0 | 230 |
| q16, 200x5 | 148 | 148 | 0 | 0 | 284 |

- Certified counts fall with depth because unstable neurons multiply layer by layer. With 10 free pixels at radius 1, the mean unstable count per hidden layer of the q5 five-hidden-layer model is 13.1, 39.9, 85.2, 130.0, 154.8 of 200.
- The planes add nothing because the ETTFS voltage is not monotone in time (late inhibition) and the firing windows of unstable neurons span almost all bins, so one line in time rarely gives a non-constant plane; in a probe, 1 or 2 of 25 unstable first-layer neurons received one.
- The verifier's reference execution agrees with `forward_numpy` on 200 of 200 samples of the q5 three-hidden-layer model. Exhaustive small-network checks are in `code/tests/test_ettfs_affine.py`.

Reproduce with `python -m snnverify.experiments.audits.ettfs_time_shift --model ettfs_mnist_mlp_q5_h200x200 --output ../results/ettfs_time_shift_20261216/q5_h200x200` from `code/`. Artifacts: `results/ettfs_time_shift_20261216/<model>/rows.json` and `summary.json`.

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

The paper draft and final test-split reruns are the sources for the historical benchmark rows. The synthetic CROWN audit links its own machine-readable reports in its reproduction section above.

- Main IF tables: `paper/main.tex`, Tables `scaling`, `ablation`, `main-results`, `cleb`, `every`, and `per-sample`
- Reviewer report: `reports/openreview_experiment_report.md`
- Final incidence: `results/bench/reviewer_incidence_exact_test_20260727.json`
- CLEB scaling: `results/bench/cleb_scaling_20260724.json`
- Budget pilot: `results/bench/reviewer_delta_scaling_test_20260724.json`
- Filter audit: `reports/filter_soundness_rerun_results.md`
