# Current Results

This document is the paper-facing result ledger as of 2026-09-06 21:47 UTC. Every LIF verification result remains provisional pending the analytical and numerical soundness audit.

## Interpretation

Training demonstrates viable LIF accuracy, but the current LIF BC-IBP abstraction has produced no pruning and therefore does not yet support the paper's intended efficiency claim.

The strongest completed primary accuracy is 97.76% on MNIST and 95.33% on
N-MNIST. CIFAR-10, DVS Gesture, and CIFAR10-DVS remain weak without a suitable
convolutional verifier. Across completed verification summaries, false-robust,
verdict-disagreement, hash-mismatch, numerical-unknown, and error counts are
zero, but only the $\Delta=1$ width jobs have a completed exhaustive oracle.

## Evidence map

Results are separated by model semantics and evidential status so the reported IF claims are not silently transferred to LIF.

| Result family | Status | Canonical record |
|---|---|---|
| Published-draft IF benchmarks | Reported and empirically audited; filter theorem caveat remains | [[results-if]] |
| IF reviewer-response reruns | Final where the test-split protocol is identified | [[results-if#Reviewer-response experiments]] |
| Continuous-time LIF training | Completed except the listed running job | This document |
| Continuous-time LIF verification | Provisional pending soundness audit | This document |
| Smoke, failed-depth, and superseded pilots | Diagnostic only | Exclusion sections in both ledgers |

The IF tables remain the baseline to reproduce, not evidence about the current
LIF verifier. The experiment correspondence and intentional SMT/MILP omission
are defined in [[experiments#IF-to-LIF correspondence]].

## Selected primary checkpoints

Six representative checkpoints currently satisfy the validation-only selection rule in [[experiments#Checkpoint selection]].

| Dataset | Architecture | $Q$ | Best epoch | Validation | Test | Output all-silent | SHA-256 prefix |
|---|---:|---:|---:|---:|---:|---:|---|
| MNIST | h200 | 5 | 142 | 97.60% | 97.76% | 0 | `a30bfc9c754c` |
| FMNIST | h512 | 256 | 16 | 83.35% | 81.81% | 0 | `fad0e61e85df` |
| CIFAR-10 | h512 | 5 | 116 | 41.02% | 40.45% | 0 | `c89a4dc0a116` |
| N-MNIST | h100 | 5 | 149 | 95.50% | 95.33% | 0 | `f98891322f9e` |
| DVS Gesture | h100 | 5 | 139 | 68.64% | 52.78% | 0 | `4de5ce1edba5` |
| CIFAR10-DVS | h100 | 5 | 148 | 32.63% | 29.55% | 0 | `06f5d844f43d` |

Selection used validation accuracy, then output silence, then validation loss;
test accuracy was report-only. Full hashes and source paths are recorded in
`results/lif_paper_provisional_h200/checkpoint_map_selection.json`.

## Screening results

Each representative dataset completed twelve 30-epoch screening configurations; the table reports the validation-ranked best screen rather than treating all screening runs as paper models.

| Dataset | Completed screens | Best validation | Report-only test | Best screen setting |
|---|---:|---:|---:|---|
| MNIST | 12 | 96.78% | 96.81% | lr .005, $\xi$ .1, noise 1 bin |
| FMNIST | 12 | 83.35% | 81.81% | lr .005, $\xi$ .1, noise .5 bin |
| CIFAR-10 | 12 | 39.10% | 40.06% | lr .0025, $\xi$ .2, noise .5 bin |
| N-MNIST | 12 | 94.82% | 94.96% | lr .005, $\xi$ .1, noise .5 bin |
| DVS Gesture | 12 | 65.25% | 52.78% | lr .005, $\xi$ .1, noise 1 bin |
| CIFAR10-DVS | 12 | 28.38% | 26.00% | lr .0025, $\xi$ .1, noise .5 bin |

The individual screening artifacts remain under `models/lif/lif_screen_*`; they
are not eligible for the primary verification tables.

## Extended training candidates

The completed 150-epoch candidate table preserves both finalists so checkpoint selection can be audited without consulting training logs.

| Dataset | Setting | Best epoch | Validation | Test | Selected |
|---|---|---:|---:|---:|---|
| MNIST h200 | lr .005, $\xi$ .1, noise .5 | 135 | 97.25% | 96.99% | No |
| MNIST h200 | lr .005, $\xi$ .1, noise 1 | 142 | 97.60% | 97.76% | Yes |
| FMNIST h512 | lr .005, $\xi$ .1, noise 0 | 20 | 83.23% | 81.88% | No |
| FMNIST h512 | lr .005, $\xi$ .1, noise .5 | 16 | 83.35% | 81.81% | Yes |
| CIFAR-10 h512 | lr .0025, $\xi$ .2, noise .5 | 54 | 40.92% | 40.38% | No |
| CIFAR-10 h512 | lr .005, $\xi$ .2, noise .5 | 116 | 41.02% | 40.45% | Yes |
| N-MNIST h100 | lr .0025, $\xi$ .1, noise .5 | 99 | 95.13% | 95.47% | No |
| N-MNIST h100 | lr .005, $\xi$ .1, noise .5 | 149 | 95.50% | 95.33% | Yes |
| DVS Gesture h100 | lr .0025, $\xi$ .1, noise 1 | 138 | 68.64% | 55.90% | No |
| DVS Gesture h100 | lr .005, $\xi$ .1, noise 1 | 139 | 68.64% | 52.78% | Yes |
| CIFAR10-DVS h100 | lr .0025, $\xi$ .1, noise .5 | 138 | 31.88% | 30.20% | No |
| CIFAR10-DVS h100 | lr .0025, $\xi$ .1, noise 1 | 148 | 32.63% | 29.55% | Yes |

The DVS Gesture validation accuracies tie; the lower validation loss selects
the lower-test-accuracy model. This is expected under a test-blind protocol.
All twelve candidates have zero all-output-silent test rate.

## Architecture follow-up

The auxiliary deep and convolutional experiments assess trainability and reviewer-facing architecture breadth; they are not part of the current verification matrix.

| Dataset and model | $Q$ | Best epoch | Validation | Test | Verification status |
|---|---:|---:|---:|---:|---|
| MNIST dense h200x200 | 16 | 140 | 96.32% | 96.43% | Not in primary manifest |
| MNIST dense h200x200x200 | 16 | 95 | 96.35% | 96.42% | Not in primary manifest |
| MNIST dense, width 200 x 5 hidden layers | 16 | 82 | 96.42% | 96.26% | Not in primary manifest |
| MNIST conv16, no dense hidden | 16 | 149 | 96.87% | 96.84% | Conv BC-IBP absent |
| MNIST conv16 + h200x200 | 16 | 88 | 97.20% | 97.25% | Conv BC-IBP absent |
| CIFAR-10 conv16 + h512x256 | 16 | Running | best 36.44% | Pending | Conv BC-IBP absent |

The running CIFAR-10 job was at epoch 58/150 with current validation 36.24%
at this snapshot. Its training accuracy was 77.58%, indicating substantial
overfitting. Completed LIF architecture models have zero all-output-silent
test rate.

## Excluded IF diagnostics and smoke models

These completed artifacts are retained for diagnosis but are excluded from the LIF result matrix and no further IF training is queued.

| Artifact | Validation | Test | Reason excluded |
|---|---:|---:|---|
| IF MNIST h200x200, $Q=16$ | 23.08% | 23.08% | S4NN-style depth extension collapsed |
| IF MNIST h200x200x200, $Q=16$ | 11.15% | 11.22% | Near chance accuracy |
| IF MNIST, width 200 x 5 hidden layers, $Q=16$ | 19.18% | 18.90% | 79.53% all-terminal output |
| LIF MNIST h350 smoke | — | 97.51% | Inputs were not reused IF bins |
| LIF MNIST h100 smoke | — | 82.40% | Preliminary training only |
| LIF MNIST h32 smoke | — | 19.14% | Preliminary training only |

## Verification results

The current NumPy CPU summaries contain 562 rows over six selected checkpoints, but missing architectures prevent several planned suites from running.

| Suite | Rows | Completed result |
|---|---:|---|
| Width | 60 | MNIST h200, $\Delta=1$: all 10 samples robust under all 6 methods |
| Budget | 180 | MNIST h200, $\Delta=2,3,4$: each method records 2 timeouts then 8 skips |
| Ablation | 60 | MNIST h200, $\Delta=2$: each method records 2 timeouts then 8 skips |
| Cross-dataset | 182 | N-MNIST $\Delta=1$ robust; CIFAR adversaries found; other rows mostly timeout/skip |
| Sparsity | 80 | Repeated N-MNIST and DVS subset; no MNIST h500 checkpoint |
| $\kappa$ | 0 | Blocked by missing MNIST h500 checkpoint |
| Per-sample | 0 | Blocked by missing MNIST h500 checkpoint |
| LIF-CLEB | 0 | Blocked by missing multi-hidden checkpoints |

### Verification audit

Observed audit counters contain no disagreement or false-robust event, but the theorem and numerical audit remain open as described in [[verification#Soundness obligations]].

| Counter | Observed value |
|---|---:|
| False robust | 0 |
| Verdict disagreement | 0 |
| Checkpoint hash mismatch | 0 |
| Numerical unknown | 0 |
| Error | 0 |
| Root proofs | 0 |
| Bound prunes | 0 |

Only the width suite currently contains exhaustive oracle groups: 10 samples,
all with matching robust verdicts. A zero `numerical_unknown` count means no
case was flagged by the current policy; it does not prove the numerical policy
is sufficient.

### Width timing

The $\Delta=1$ width result shows that every bound-enabled method is slower than exhaustive because no subtree is pruned.

| Method | Verdict | Mean s | Median s | IQR s | Nodes | Bound calls | Prunes |
|---|---|---:|---:|---:|---:|---:|---:|
| Exhaustive | 10 robust | 39.255 | 39.372 | 1.538 | 8,502 | 0 | 0 |
| BnB no bound | 10 robust | 38.756 | 38.969 | 1.260 | 8,502 | 0 | 0 |
| BnB ordered | 10 robust | 38.898 | 39.014 | 1.267 | 8,502 | 0 | 0 |
| BnB uncoupled | 10 robust | 40.615 | 40.593 | 1.199 | 8,502 | 10 | 0 |
| BnB coupled | 10 robust | 40.830 | 40.742 | .806 | 8,502 | 10 | 0 |
| BnB coupled + cache | 10 robust | 40.883 | 40.673 | .958 | 8,502 | 10 | 0 |

### Budget timing

All MNIST h200 budget methods failed to solve the first two samples within the nominal limit and triggered the consecutive-timeout skip rule.

| $\Delta$ | Method | Verdict | Median s | Bound calls | Prunes | Cache hits |
|---:|---|---|---:|---:|---:|---:|
| 2 | Exhaustive | 2 timeout, 8 skip | 304.772 | 0 | 0 | 0 |
| 2 | BnB no bound | 2 timeout, 8 skip | 306.153 | 0 | 0 | 0 |
| 2 | BnB ordered | 2 timeout, 8 skip | 305.932 | 0 | 0 | 0 |
| 2 | BnB uncoupled | 2 timeout, 8 skip | 300.557 | 119 | 0 | 0 |
| 2 | BnB coupled | 2 timeout, 8 skip | 300.430 | 110 | 0 | 0 |
| 2 | BnB coupled + cache | 2 timeout, 8 skip | 301.187 | 111 | 0 | 28,082 |
| 3 | Exhaustive | 2 timeout, 8 skip | 304.193 | 0 | 0 | 0 |
| 3 | BnB no bound | 2 timeout, 8 skip | 305.154 | 0 | 0 | 0 |
| 3 | BnB ordered | 2 timeout, 8 skip | 305.817 | 0 | 0 | 0 |
| 3 | BnB uncoupled | 2 timeout, 8 skip | 300.466 | 154 | 0 | 0 |
| 3 | BnB coupled | 2 timeout, 8 skip | 300.297 | 140 | 0 | 0 |
| 3 | BnB coupled + cache | 2 timeout, 8 skip | 300.712 | 140 | 0 | 25,668 |
| 4 | Exhaustive | 2 timeout, 8 skip | 305.123 | 0 | 0 | 0 |
| 4 | BnB no bound | 2 timeout, 8 skip | 304.531 | 0 | 0 | 0 |
| 4 | BnB ordered | 2 timeout, 8 skip | 304.725 | 0 | 0 | 0 |
| 4 | BnB uncoupled | 2 timeout, 8 skip | 300.701 | 133 | 0 | 0 |
| 4 | BnB coupled | 2 timeout, 8 skip | 300.346 | 125 | 0 | 0 |
| 4 | BnB coupled + cache | 2 timeout, 8 skip | 300.388 | 123 | 0 | 26,703 |

### Ablation timing

The separate $\Delta=2$ ablation run reproduces the budget-suite failure and again records no bound prune.

| Method | Verdict | Median s | Bound calls | Prunes | Cache hits |
|---|---|---:|---:|---:|---:|
| Exhaustive | 2 timeout, 8 skip | 300.645 | 0 | 0 | 0 |
| BnB no bound | 2 timeout, 8 skip | 304.888 | 0 | 0 | 0 |
| BnB ordered | 2 timeout, 8 skip | 305.397 | 0 | 0 | 0 |
| BnB uncoupled | 2 timeout, 8 skip | 300.016 | 119 | 0 | 0 |
| BnB coupled | 2 timeout, 8 skip | 300.022 | 110 | 0 | 0 |
| BnB coupled + cache | 2 timeout, 8 skip | 300.920 | 110 | 0 | 27,982 |

### Cross-dataset results

The two reported methods agree on every decisive cross-dataset verdict; large DVS wall times expose coarse timeout enforcement and are not final timing measurements.

| Dataset | $\Delta$ | Verdict per method | Ordered median s | Coupled-cache median s |
|---|---:|---|---:|---:|
| MNIST h200 | 2 | 2 timeout, 8 skip | 301.735 | 300.166 |
| FMNIST h512 | 2 | 1 timeout | 327.183 | 301.850 |
| CIFAR-10 h512 | 1 | 5 not robust, 4 timeout, 1 skip | 116.266 | 164.550 |
| CIFAR-10 h512 | 2 | 2 not robust, 3 timeout, 5 skip | 339.595 | 300.219 |
| N-MNIST h100 | 1 | 10 robust | 141.429 | 146.483 |
| N-MNIST h100 | 2 | 2 timeout, 8 skip | 302.873 | 300.921 |
| DVS Gesture h100 | 1 | 2 timeout, 8 skip | 3,334.147 | 2,169.961 |
| DVS Gesture h100 | 2 | 2 timeout, 8 skip | 1,533.136 | 300.381 |
| CIFAR10-DVS h100 | 1 | 2 timeout, 8 skip | 1,694.877 | 1,324.982 |
| CIFAR10-DVS h100 | 2 | 2 timeout, 8 skip | 919.526 | 330.839 |

The sparsity suite independently repeats N-MNIST and DVS Gesture. Its verdicts
match the cross-dataset suite: N-MNIST $\Delta=1$ has 10 robust samples per
method; the remaining conditions have two timeouts and eight skips. No sparsity
scatter can be completed until MNIST h500 is available.

### Three-core repetitions

The width, budget, and ablation jobs were repeated on physical cores 120, 40, and 104 with no decisive-verdict or checkpoint conflict across 300 logical jobs.

| Width method, MNIST h200 $\Delta=1$ | Three-run median aggregated across samples, s | Median repeat CV |
|---|---:|---:|
| Exhaustive | 39.273 | .0354 |
| BnB no bound | 39.183 | .0415 |
| BnB ordered | 39.216 | .0474 |
| BnB uncoupled | 40.794 | .0476 |
| BnB coupled | 40.860 | .0465 |
| BnB coupled + cache | 40.866 | .0337 |

Budget and ablation repetitions retain the same two-timeout/eight-skip
outcome. Their timeout-dominated medians are not evidence of comparative
speed. The full aggregation is in
`results/lif_paper_provisional_h200/repeated_summary.json`.

## Coverage gaps

Seven of thirteen unique architecture keys required by the planned matrix lack eligible checkpoints.

| Missing checkpoint | Blocks |
|---|---|
| MNIST q5 h100 | Width |
| MNIST q5 h300 | Width |
| MNIST q5 h500 | Width, ablation, $\kappa$, per-sample, sparsity |
| FMNIST q256 h1024 | Cross-dataset |
| DVS Gesture q5 h500 | Cross-dataset |
| MNIST q5 h100x100 | LIF-CLEB multi-hidden |
| MNIST q5 h200x200 | LIF-CLEB multi-hidden |

Available coverage is MNIST h200, FMNIST h512, CIFAR-10 h512, N-MNIST h100,
DVS Gesture h100, and CIFAR10-DVS h100. Missing jobs are omitted from JSONL
and recorded explicitly in `coverage_manifest.json`.

## Result conclusion

Current evidence supports model trainability and finite-domain oracle consistency, but not useful LIF BC-IBP pruning or completed formal soundness.

The next algorithmic requirement is a downstream class-margin bound that
preserves shared input-perturbation correlations. Merely increasing the number
of BnB calls or refining time cells cannot address the observed interval
collapse described in [[verification#Current tightness limitation]].

## Source artifacts

The ledger is derived from immutable or append-only artifacts; detailed per-sample records remain in their machine-readable sources.

At this snapshot, all 95 completed `models/lif/*/result.json` files are accounted
for: 72 screens, 12 extended finalists, eight completed depth/convolution
follow-ups, and three LIF smoke models. The running CIFAR convolutional job has
no `result.json` yet. The verification ledger accounts for all 562 summary rows.

- Checkpoint selection: `results/lif_paper_provisional_h200/checkpoint_map_selection.json`
- Coverage: `results/lif_paper_provisional_h200/coverage_manifest.json`
- Verification summaries: `results/lif_paper_provisional_h200/*_summary.json`
- Per-sample verification: `results/lif_paper_provisional_h200/*.jsonl`
- Three-core aggregate: `results/lif_paper_provisional_h200/repeated_summary.json`
- Training results: `models/lif/*/result.json`
- Deep/conv queue history: `results/deep_conv_training/status.jsonl`
