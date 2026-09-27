# Experiment Protocol

The LIF study replicates non-SMT IF experiments under matched data, architectures, perturbation budgets, sample counts, and timeout policy.

## Checkpoint selection

Model selection uses a deterministic validation split and never uses test accuracy to choose hyperparameters or epochs.

The original training split is divided 90/10 with stratified seed 42. Models
are ordered by validation accuracy, output silence, then validation loss. Test
accuracy is evaluated only after selection. Checkpoints record dataset, split,
architecture, dynamics, $Q$, deadline, and hashes.

Each representative architecture receives a 30-epoch screen over
$\mathrm{lr}\in\{0.0025,0.005\}$, $\xi\in\{0.1,0.2\}$, and input-noise
standard deviation $\{0,0.5,1\}$ bins. The top two settings are extended to
150 epochs.

## IF-to-LIF correspondence

The primary matrix copies all IF experiments except exact SMT/MILP encodings that do not preserve continuous-time threshold crossings.

| Experiment | LIF condition |
|---|---|
| Width | MNIST h100/200/300/500, $\Delta=1$, 10 samples |
| Budget | MNIST h200, $\Delta=2,3,4$, 10 samples |
| Ablation | MNIST h200/h500, $\Delta=2$, six methods |
| $\kappa$ | MNIST h500, sample 9144, $\Delta=2$, $\kappa=10\ldots1000$ |
| Per-sample | MNIST h500, fixed ten IF IDs, $\Delta=2$ |
| Multi-hidden | h100x100/h200x200, $\Delta=1,2$, BC-IBP versus LIF-CLEB |
| Cross-dataset | MNIST, FMNIST, CIFAR-10, N-MNIST, DVS Gesture, CIFAR10-DVS |
| Sparsity | MNIST h500, N-MNIST h100, DVS Gesture h100 |

SMT/MILP and their small solver appendix are excluded because a grid-only
encoding verifies a different discretized model, while exact alpha-PSP
crossings require nonlinear transcendental constraints outside scope.

## Sample and timing protocol

Primary samples are correctly classified unique winners selected from a seed-42 test permutation; paired rows use the IF/LIF-correct intersection.

Every sample/method has a nominal 300-second timeout, with explicit `skip`
after two consecutive timeouts. The CPU table uses NumPy, one BLAS thread, and
three time-separated physical-core repetitions; the per-job median is
aggregated across samples. GPU results are supplementary.

Current DVS timeout wall times exceed 300 seconds because long kernels are not
preempted promptly. Those measurements remain provisional.

## Depth and convolution follow-up

Auxiliary LIF models address the reviewer concern that the primary fully connected networks are shallow.

The follow-up trains MNIST dense depths 2, 3, and 5 at width 200 and $Q=16$,
a one-convolution-layer MNIST control, and deep convolutional MNIST and
CIFAR-10 models. Cumulative-IF follow-up training was stopped after collapse.

Deep accuracy is evidence of trainability, not verification. Convolutional
verification additionally requires a sound sparse receptive-field treatment
of shared weights. Current convolution checkpoints remain unverified; see
[[results#Architecture follow-up]].

## Completion criteria

The LIF replication is complete only when model coverage, soundness, numerical policy, and result provenance all satisfy the paper protocol.

Completion requires all selected checkpoint hashes to match, no test-driven
selection, no false-robust oracle mismatch, an artifact or explicit skip for
every included IF result, and closure of [[verification#Soundness obligations]].
