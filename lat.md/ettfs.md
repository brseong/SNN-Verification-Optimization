# ETTFS implementation and experiments

The `ettfs` branch replaces the default IF training/verification path with Efficiently Training Time-to-First-Spike Spiking Neural Networks from Scratch (ETTFS).

The reference is [CheKaiWei/ETTFS](https://github.com/CheKaiWei/ETTFS), pinned as `external/ETTFS` at `3bf5f2c167c734f81eb2a25459e58a3075f60ba1`. The [paper](https://arxiv.org/html/2410.23619v4) and released code differ in inference terminal firing and initialization distribution; this implementation reproduces the code and exposes the paper's inference option explicitly.

## Forward differences

| Behavior | Historical S4NN implementation | ETTFS implementation |
| --- | --- | --- |
| Threshold | Strict `voltage > 100` | `voltage >= threshold`; 1 for the transferred MLPs, 3 for SCNN6 |
| Layer timing | First crossing plus one bin at every layer | Same-bin transmission to the next layer |
| Terminal time | Silent neurons forced into the last bin and propagated | Explicit forced training firing; reference/paper inference modes below |
| One-spike restriction | Construct a spike from the first crossing | Accumulating one-spike mask; exact upstream surrogate gradient and hard-reset gradient |
| Optimization | Hand-written temporal backpropagation | Backpropagation through time with the upstream ATan surrogate |
| Synapses | Weight tensors only | Per-output weight normalization and learned scale/bias, fused for inference |
| Prediction | Minimum stored output time | Temporal weighting decoder (TWD), then maximum score and lowest-index ties |
| Convolution | One shared convolution in the historical extension | SCNN6: four 3x3 convolutions, two average pooling layers, two dense layers |

The linear decoder's last-bin weight is zero. Last-bin firing and silence
therefore have identical output scores; an all-zero output predicts class 0.
The exponential decoder instead distinguishes last-bin firing from silence.

`reference` reproduces the released `use_last_fire=1` evaluation setting.
`paper` disables forced terminal firing at inference and uses earliest actual
output spikes (paper Eq. 21); silent neurons have time T. Thus last-bin actual
firing differs from silence. The repository's lowest-index all-silent tie rule
is retained. Silent hidden neurons contribute nothing downstream. Training always uses
forced terminal firing. The released code initializes weights with a normal
distribution, while paper Eq. 16 uses a uniform distribution; the variance and
reference-code normalization are preserved here.

## BatchNorm fusion and BC-IBP

BatchNorm uses fixed evaluation running statistics. Its scale and offset are composed with the preceding normalized convolution's scale and bias.

Exported operations contain only fused weights and biases, spikes, average pooling and flattening; no BatchNorm remains in the verification execution path. Every bias is added at every timestep, so the pre-first-spike voltage includes `(t + 1) * bias`, rather than one bias per input spike.

Reference evaluation temporarily disables TF32 for convolution and matrix
multiplication, restoring the caller's settings afterward. A full-size trained
SCNN6 snapshot exposed a class difference between default TF32 and the fused
float64 graph. Disabling TF32 removed the class difference; evaluating the
unfused graph in float64 also removed output-score differences. Small arithmetic
differences can change an entire spike bin, so score differences are recorded
even when predictions agree. Verification targets the fixed fused float64
graph and replays witnesses in the unfused IEEE float32 reference.

Budget-Coupled IBP (BC-IBP) maintains one shared L1 budget across positive and
negative time shifts. TTFS first-layer contributions are binary and retain
0/1 knapsack. Direct inputs repeat each pixel current after its onset, so
multiple possible onset shifts of the same pixel require multiple-choice
knapsack; they cannot be treated as independent items. Convolution solves
these problems per receptive field with the same total budget. Subsequent
layers propagate signed cumulative-signal intervals and average pooling.
First-spike extraction uses same-bin `>=` crossings and explicit silence.
Decoder certificates honor the lowest-index tie rule.

Branch-and-bound enumerates canonical clipped integer shifts in increasing
pixel order, using the cheapest shift to each distinct input time. A failed
bound remains unknown; only a certificate or complete enumeration reports
robustness. Class-changing inputs are replayed in the original unfused model.
An already verified counterexample at a smaller budget is replayed before a
larger-budget search. Its pixel indices, actual time-shift costs and total
budget are checked again in the fused and unfused models; a saved timeout can
therefore be replaced by a new, directly replayed non-robust verdict.
The floating-point certificates use conservative error margins but remain
provisional pending a formal rounding proof, as in the existing LIF work.

## Training and verification scope

The model matrix keeps the old S4NN MLP dimensions and adds the larger ETTFS configurations listed here.

The old S4NN MLP dimensions are preserved: MNIST widths 100/200/300/500,
two hidden layers of width 100 or 200, and width-200 depths three and five;
Fashion-MNIST widths 512/1024; CIFAR-10 width 512; N-MNIST width 100;
DVS Gesture widths 100/500; CIFAR10-DVS width 100. These use integer TTFS
input bins. Fashion-MNIST uses eight bins for the ETTFS retraining rather
than the historical 256-bin configuration; the other initial transferred
models use five bins. Additional controls preserve the original time levels:
Fashion-MNIST 512/1024 and CIFAR-10 512 at 256 bins, and width-200 MNIST
depths two/three/five at 16 bins. Both shorter-horizon and matched-horizon
models are trained and verified. Each MLP trains for 100 epochs from scratch
with Adam, initial learning rate 0.001, batch size 128 and one-hot MSE loss.

CIFAR-10 SCNN6 uses the reference's direct image input, eight timesteps,
256 convolution channels, dense widths 4096 and 10, threshold 3, linear TWD,
weight normalization, affine transforms, SGD with momentum 0.9, initial
learning rate 0.1, five warmup epochs and 200 total epochs. The reference's
TrivialAugmentWide with bilinear interpolation, horizontal flip, random erase, Mixup and Cutmix settings
are retained. A deterministic 90/10 stratified training/validation split
(seed 42) selects the checkpoint; test accuracy is evaluated afterward.
This differs from the release's use of test accuracy for checkpoint selection.
An early nearest-interpolation SCNN6 pilot was stopped and preserved separately;
a separate mixed-precision pilot was also stopped after checking affine order.
The final bilinear, FP32-membrane run starts from scratch and is the suite target.

MLP verification moves first-spike input times under a shared L1 budget.
SCNN6 direct encoding has no input first-spike time. Its experiment instead
delays the start of each pixel's repeated current under the same time budget;
it preserves the paper architecture and unperturbed input. This is explicitly
recorded as `direct_input_onset_time_l1`, and is not a pixel-brightness attack.

The suite verifies ten correctly classified held-out examples per checkpoint,
with seed-42 sample ordering, budgets 1 and 2, and both reference/paper modes.
The current run uses a 60-second timeout for each MLP verification job and
120 seconds for SCNN6 (its remaining timeouts were later rerun without a
deadline; see the results below). A full-size SCNN6 preflight processes about 38 exact
inputs per second, so its 3,072 budget-one pixel delays need roughly 80 seconds
if enumeration is necessary. Timeout
is reported separately and never interpreted as robustness. Each model's
`verification/` contains fixed fused weights/biases, per-sample JSONL verdicts,
witnesses, prune counts and a summary. New rows include the source checkpoint
SHA-256, exact input hashes and the inference-contract version. Earlier pilot
rows are preserved but cannot be reused as final verification results.
The suite coverage audit also requires at least 100 original/fused output-score
comparisons in each inference mode. It records score and prediction disagreement
counts and the maximum score difference separately from robustness verdicts.

## Checks and results

Training applies affine transforms after autocast convolution/FC, matching the upstream FP32 membrane input. Fusion occurs only in inference exports.

Separate autocast regression checks compare synaptic currents, dtypes and weight gradients with the original NormLinear and NormConv2d. The optional compiled-neuron execution calls the same dynamics function, with no eager fallback on compiler errors. Its temporal gradients are compared with the uncompiled implementation; training checkpoints record that execution option. SCNN6 resumes from epoch 118 with IEEE float32 validation arithmetic. Resume re-evaluates both the retained best and last checkpoints on validation data, retains the better one, and restores resumed parameters and random states. AMP training continues with the saved optimizer, scheduler and scaler state. After another workload occupied GPU 7, the run moves to GPU 0 from epoch 158. CUDA RNG restoration maps the old active device's stream to the new training device; a two-GPU integration check verifies identical subsequent random draws.

Regression checks compare the actual pinned upstream neuron output and
input gradients, both TWD variants, SCNN6 forward with signed BatchNorm
scales, and unfused/fused NumPy/Torch predictions. Independent exhaustive
oracles check signed MLP weights, biases, terminal silence, both inference
modes and TTFS/direct inputs. A separate first-convolution audit checks
multiple-choice knapsack with signed direct pixels and BatchNorm bias.
A historical S4NN comparison demonstrates differing predictions at an exact
threshold because of strictness and synaptic delay.

All 22 target recipes completed: 21 MLPs trained for 100 epochs each and
SCNN6 trained for 200 epochs. Each model was checked on ten correctly
classified held-out examples per inference mode, at L1 budgets 1 and 2.
The 880 current, distinct verification rows contain 577 robust verdicts,
151 replayed counterexamples and 152 timeouts. A timeout is inconclusive.
Numerical bound certificates remain provisional as described above.

SCNN6 has no remaining timeouts. Its 14 budget-two cases that exceeded the
120-second limit (and a later 600-second retry) were rerun without a deadline
in `results/ettfs_scnn6_unlimited/` on GPUs 0-3 (2026-10-15 to 2026-10-19).
Twelve completed as robust after exhaustive search (35-38 hours each, zero
prunes). Sample 9215 is not robust in both modes: the two-pixel onset delay
`{pixel 122 -> t=1, pixel 1103 -> t=1}` changes class 5 to 3 after about 2.7
hours. Both witnesses were replayed on 2026-11-04 in the raw checkpoint and
the saved fused Torch and NumPy models, which all predict 3; these two are
not yet included in `ettfs_checkpoint_replay_audit.json`, which still counts 12.

All 4,400 unfused/fused output-score comparisons agree exactly in the
saved audits. Full held-out test accuracies and verdict counts follow;
R/NR/TO aggregate the two modes and two budgets (40 rows per model).

| Dataset / architecture | Bins | Reference test % | Paper test % | R | NR | TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST MLP 200 | 5 | 96.34 | 96.48 | 29 | 6 | 5 |
| MNIST MLP 100 | 5 | 95.73 | 95.79 | 30 | 4 | 6 |
| MNIST MLP 300 | 5 | 96.84 | 96.86 | 32 | 2 | 6 |
| MNIST MLP 500 | 5 | 97.15 | 97.16 | 33 | 2 | 5 |
| MNIST MLP 100-100 | 5 | 96.17 | 96.19 | 21 | 10 | 9 |
| MNIST MLP 200-200 | 5 | 96.90 | 96.93 | 20 | 6 | 14 |
| MNIST MLP 200-200-200 | 5 | 96.73 | 96.75 | 16 | 8 | 16 |
| MNIST MLP 200-200-200-200-200 | 5 | 96.84 | 96.84 | 20 | 0 | 20 |
| Fashion-MNIST MLP 512 | 8 | 82.99 | 83.05 | 14 | 14 | 12 |
| Fashion-MNIST MLP 1024 | 8 | 83.19 | 83.20 | 18 | 8 | 14 |
| CIFAR-10 MLP 512 | 5 | 40.72 | 40.77 | 18 | 13 | 9 |
| N-MNIST MLP 100 | 5 | 94.89 | 94.89 | 40 | 0 | 0 |
| DVS Gesture MLP 100 | 5 | 56.60 | 57.99 | 40 | 0 | 0 |
| DVS Gesture MLP 500 | 5 | 59.38 | 59.38 | 38 | 0 | 2 |
| CIFAR10-DVS MLP 100 | 5 | 25.10 | 26.10 | 36 | 4 | 0 |
| MNIST MLP 200-200 | 16 | 95.50 | 95.50 | 36 | 4 | 0 |
| MNIST MLP 200-200-200 | 16 | 95.47 | 95.49 | 38 | 2 | 0 |
| MNIST MLP 200-200-200-200-200 | 16 | 94.99 | 95.00 | 30 | 10 | 0 |
| Fashion-MNIST MLP 512 | 256 | 62.91 | 62.90 | 18 | 6 | 16 |
| Fashion-MNIST MLP 1024 | 256 | 68.20 | 68.33 | 14 | 14 | 12 |
| CIFAR-10 MLP 512 | 256 | 20.60 | 20.60 | 10 | 24 | 6 |
| CIFAR-10 SCNN6 | 8 | 88.83 | 88.84 | 26 | 14 | 0 |

The 256-bin controls perform substantially worse under these fixed training
recipes; the table does not imply accuracy equivalence to the published
ETTFS experiments. SCNN6 test accuracy is 88.83% (reference) / 88.84%
(paper), using validation-only selection from 45,000 training examples.

Machine-readable results are `results/ettfs_all_summary.json` and its CSV
companion. Each model contains a raw training checkpoint and separate
`verification/fused_reference.pt` / `verification/fused_paper.pt` artifacts
with only fixed weights, biases and inference operations. SHA-256 and input
hash checks exclude obsolete proof rows. The parallel SCNN6 snapshot matched
the final selected checkpoint byte-for-byte before results were reused.

`results/ettfs_checkpoint_replay_audit.json` records the independent check
of actual checkpoint epochs, architecture tensors, input hashes and
counterexamples replayed in both the raw and saved fused models.

## Commands and compatibility

Commands for installing the reference dependencies, training, and verification, with compatibility notes.

```bash
# Install reference-comparison dependencies and fetch pinned code
git submodule update --init external/ETTFS
python -m pip install -e '.[ettfs,ettfs-reference]'

snnverify train-ettfs --dataset mnist --hidden 200 --steps 5 --epochs 100
snnverify if --checkpoint models/ettfs/ettfs_mnist_mlp_q5_h200/best.pt --deltas 1 2
snnverify ettfs-suite --group mlp --device cuda:6 --samples 10 --timeout 60
snnverify ettfs-suite --group scnn6 --device cuda:0 --samples 10 --timeout 120
snnverify ettfs-suite --group matched --device cuda:5 --samples 10 --timeout 60
# Independent recipes may also run on separate GPUs; each lane keeps its device.
snnverify ettfs-suite --group matched --devices cuda:5 cuda:6 cuda:4 --samples 10 --timeout 60
snnverify ettfs-suite --group all --report-only
```

Default `if` and `verify-ettfs` use the same ETTFS implementation. Historical
S4NN checkpoints are rejected by the ETTFS loader. Historical comparisons
remain explicitly available as `legacy-if`, `legacy-if-cross` and
`legacy-if-paper` and `legacy-if-filter`; their old dynamics and bound implementations are retained
for comparing the earlier results. Dataset-specific S4NN training recipes
and their original license are archived under `archive/s4nn/recipes`.
The historical ReLU-to-S4NN conversion is archived as
`archive/conversion/relu_to_s4nn.py`.
The older one-convolution training option is explicitly `s4nn-legacy`.
Continuous-time LIF training and verification continue to use their existing
implementation.

## Validation scope

The default regression suite passes 92 tests (plus 19 subtests); the ETTFS checkpoint serialization and CUDA compiled-neuron audits are separate integration checks. The project type-checker passes its 14 configured source files.

A wider check of the older LIF convolution module still reports its pre-existing `ConvLIFNetwork.forward` tuple/list override mismatch; the pre-task snapshot has the same error. It is outside the new ETTFS implementation.

## SCNN6 root bound statistics (2026-11-04)

`code/snnverify/experiments/ettfs_bound_stats.py` replays `output_bounds` at the BnB root, layer by layer, on the 10 verified samples per mode (`results/ettfs_bound_stats/{reference,paper}.jsonl`).

Empirical spike-time ranges are exhaustive at delta=1 (3,072 delays) and an inner estimate from 2,048 random budget-exhausting perturbations at delta=2. All bounds contained the empirical ranges. Means over 20 sample/mode pairs, coupled bounds, delta=1:

| Layer | Bound fixes time % | Bound width | Full 0..7 span % | Empirically moved % | Empirical width | Slack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| conv1 | 32.7 | 2.73 | 19.5 | 67.3 | 2.73 | 0.00 |
| conv2 | 0.07 | 7.44 | 98.2 | 49.3 | 3.25 | 4.18 |
| conv3 | 0 | 7.50 | 100 | 53.2 | 2.63 | 4.87 |
| conv4 | 0 | 7.50 | 100 | 24.3 | 1.70 | 5.80 |
| fc4096 | 0 | 7.50 | 100 | 17.4 | 0.54 | 6.96 |
| output | 0 | 7.50 | 100 | 18.5 | 0.51 | 7.00 |

The coupled first-layer knapsack is exact at delta=1 (zero slack); uncoupled
bounds already lose 3.2 steps there. From conv2 on, almost every interval
spans the whole horizon, so the output margin bound is -5.5 on average
(range -8 to -3) while the true worst margin is +2.4 at delta=1 (+2.1 for the
delta=2 inner estimate). Delta=2 is the same pattern (conv1 slack <= 1.16).
The loss is correlation, not first-layer looseness: one single-pixel delay
changes on average only ~646 conv1 spike times (of 262,144, all inside a 3x3
neighborhood), but interval propagation lets every conv1 neuron take its
extreme time at once. Pruning SCNN6 needs bounds that keep the locality of the
budget beyond the first convolution (e.g. a coupled bound over conv1+conv2
receptive fields, or linear relaxations).
