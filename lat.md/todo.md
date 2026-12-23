# Paper Improvement TODO

This document tracks changes required before the IF paper and continuous-time LIF extension can support publication-facing claims.

## P0: Mathematical correctness

The robustness condition, decoder tie rule, and soundness statements must use one consistent definition throughout the main text, appendix, algorithms, and implementation.

- [x] Replace the BC-IBP condition
  \(\max_{o\ne\hat y}(s_o^{\min}-s_{\hat y}^{\max})\ge0\) with a condition
  quantified over every competitor, equivalently a minimum with index-aware
  strictness.
- [x] Apply the lowest-index tie rule consistently in the IF manuscript:
  \(s_o^{\min}>s_{\hat y}^{\max}\) for \(o<\hat y\), and
  \(s_o^{\min}\ge s_{\hat y}^{\max}\) for \(o>\hat y\).
- [x] Correct the CLEB appendix, which reversed these strict and
  non-strict cases relative to the BC-IBP proof.
- [ ] Align the LIF decoder certificate with the theorem. Its strict comparison
  in both index directions is sound but incomplete for higher-index ties.
- [ ] Audit the remaining perturbation notation in the CLEB proof: the IF
  manuscript defines $\varepsilon(\mathbf{s}_0,\Delta)$ as a set of
  perturbed input vectors but later writes $\delta\in\varepsilon$ as if it
  were a set of shift vectors.
- [ ] Audit the decision-problem name and complexity class: the proof names
  a non-robustness decision problem $\mathrm{ROB}_{\mathrm{TTFS}}$ and gives
  NP membership, while the title theorem calls robustness NP-complete.
  Re-derive the reduction's layer timing: the aggregator is said to fire at
  both $t=2$ and $t=1$ to produce an output tie at $t=2$.

## P0: Soundness claims

No global soundness claim should depend on a filter that has only empirical support or a known multi-pixel counterexample.

- [x] Remove the efficient single-pixel voltage-margin filter from sound
  pruning paths for \(\Delta\ge2\), or replace it with a proved shared-budget
  condition. Removed from the IF verifier (2026-11-05); every pixel is searched.
- [x] Treat the legacy temporal cutoff as an optional heuristic unless a
  general proof is supplied; the 60-sample FashionMNIST agreement is not a
  theorem. Removed together with the efficient filter; drivers renamed
  `bnb_legacy*` methods to `bnb`, `bnb_ibp`, `bnb_bcibp`.
- [ ] Revise the abstract, contributions, method, algorithm caption,
  conclusion, and limitations wherever they claim every filter component is
  sound and complete.
- [ ] State the exact filter configuration behind every preserved IF timing
  and witness; see [[results-if#Soundness status]].
- [ ] Complete every continuous-time LIF obligation in
  [[verification#Soundness obligations]] before promoting LIF results from
  provisional status.
- [ ] Establish numerical enclosures for alpha-PSP evaluation, Lambert-\(W\),
  sums, and threshold comparisons. An unresolved boundary must return
  numerical_unknown, never robust.

## P1: Distribution of spike-time bounds

The first LIF diagnosis should locate where the output spike-time enclosure becomes too loose to certify class separation.

- [ ] Retain the paper notation \(s_o^{\min}\), \(s_o^{\max}\), and \(\hat y\).
  Do not use \(g_{\mathrm{bound}}\) or \(g_{\mathrm{exact}}\) without defining
  new analysis notation explicitly.
- [ ] Begin with the ten MNIST h200, \(\Delta=1\) samples that have a completed
  exhaustive oracle.
- [ ] For every \(o\ne\hat y\), record
  \(s_o^{\min}-s_{\hat y}^{\max}\) and the corresponding exact worst-case
  spike-time difference over the finite perturbation set.
- [ ] Plot the bounded difference against the exact difference and report the
  fraction of robust samples certifiable at the root.
- [ ] Record layerwise spike-time interval widths and fractions of neurons that
  always spike, may remain silent, or never spike.
- [ ] Compare uncoupled and budget-coupled first-layer bounds to isolate the
  effect of the shared input budget.
- [ ] Compare first-hidden and output-layer widths to test whether independent
  downstream propagation is the dominant loss of tightness.
- [ ] Repeat the measurements by BnB depth and remaining budget on
  representative samples to distinguish loose bounds from an ineffective call
  schedule.
- [ ] Add tables and figures to [[results]] with checkpoint hash, sample IDs,
  time-cell resolution, and numerical policy.

## P1: Algorithm decision after diagnosis

The next verifier change should follow the measured source of looseness rather than assume finer time cells or more frequent calls will help.

- [ ] If first-layer bounds are loose, refine the continuous alpha-PSP cell
  enclosure or shared-budget dynamic program and recheck soundness.
- [ ] If first-layer bounds are tight but output bounds collapse, develop a
  downstream class-separation bound preserving correlations induced by the
  same input perturbation.
- [ ] If bounds become useful only after assignments, revise branch ordering or
  BC-IBP call frequency and report prune probability by depth.
- [ ] If exact worst-case separation is itself small, report a model robustness
  limitation instead of attributing failure to the verifier.
- [ ] Require nonzero held-out root proofs or subtree prunes before making an
  LIF efficiency claim. Otherwise present the experiment as a negative result.

## P1: Experimental completion

The LIF comparison should reproduce the paper-facing IF matrix only where eligible checkpoints and valid timing measurements exist.

- [ ] Train or explicitly mark unavailable the seven architecture keys listed
  in [[lat.md/results#Coverage gaps (historical matrix)]].
- [ ] Run LIF-CLEB on eligible multi-hidden checkpoints and compare it with
  interval BC-IBP and an exhaustive oracle for \(\Delta\le2\).
- [ ] Replace coarse DVS measurements whose wall time substantially exceeded
  300 s before using them in a timing table.
- [ ] Preserve validation-only selection, immutable checkpoint hashes,
  test-set isolation, and deterministic sample IDs for every reported row.
- [ ] Separate CPU primary timing from GPU auxiliary timing and report repeats,
  median, IQR, timeout, skip, and numerical-unknown counts.
- [ ] Do not present low-accuracy CIFAR-10, DVS Gesture, or CIFAR10-DVS
  checkpoints as practically strong classifiers; state their fixture role or
  replace them.
- [ ] Treat deep and convolutional training as architecture evidence only until
  the corresponding verifier semantics are implemented and proved.

## P2: Paper presentation

The revision should make the boundary between reported IF evidence and provisional LIF evidence impossible to miss.

- [ ] Use \(Q\) for input time levels and \(T_{\mathrm{end}}\) for the
  continuous inference deadline.
- [ ] State reset-free, feed-forward, first-spike LIF and
  \(\tau_m=\tau_s\) wherever the analytical LIF formula is invoked.
- [ ] Explain that hidden terminal sentinels do not propagate, while the output
  decoder applies the lowest-index class rule.
- [ ] Keep IF and LIF results in separate tables or clearly separated panels;
  never transfer IF speedup or soundness evidence to LIF.
- [ ] Mark SMT/MILP outside the LIF replication scope because the current
  encodings do not preserve continuous-time crossings between sampled points.
- [ ] Update the abstract and conclusion only after the soundness audit and
  final result matrix determine which claims survive.

## Completion gate

The paper is ready for a final claim audit only when every correctness, proof, provenance, and result-status inconsistency is resolved or stated as a limitation.

- [ ] All duplicated decoder and robustness equations agree.
- [ ] Every sound pruning component has a proof covering its threat model and
  numerical implementation.
- [ ] Exact-oracle comparisons contain zero false-robust results.
- [ ] Every table row resolves to a dataset split, sample ID, checkpoint hash,
  configuration, timeout, and machine-readable artifact.
- [ ] The final text distinguishes theorem-backed guarantees, empirical
  validation, provisional measurements, negative results, and excluded pilots.
