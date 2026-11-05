# Continuous-time LIF Verification

The verifier combines sound continuous-time voltage enclosures with complete enumeration of a finite spike-time perturbation set.

## Threat model

Each input spike may move by integer time bins under one shared $L^1$ budget.

$$
\mathcal P_\Delta(s)=\left\{s':
s_i'=\operatorname{clip}(s_i+\eta d_i,0.15,2.0),\quad
d_i\in\{-\Delta,\ldots,\Delta\},\quad
\sum_i|d_i|\le\Delta\right\}.
$$

Canonicalization keeps the cheapest displacement for each distinct clipped
time and therefore preserves the set of perturbed inputs. See
[[model#Input times and deadline]].

## Alpha-PSP enclosure

Every continuous time cell is bounded using the exact extrema of the alpha kernel over its induced age interval.

For age interval $[a^-,a^+]$, the minimum comes from an endpoint or zero in
the noncausal region. The maximum comes from an endpoint or the unique peak
$1/e$ when $\tau_s\in[a^-,a^+]$. Signed weights reverse endpoints when
negative. The implementation is [[code/snnverify/verification/lif_bounds.py#alpha_psp_interval]].

## Budget-coupled first layer

The first-layer voltage bound uses multiple-choice knapsack dynamic programming so all input choices share the same perturbation budget.

For canonical option $o\in\mathcal O_i$ with cost $c(o)$ and contribution
interval $[\underline c_i(o),\overline c_i(o)]$,

$$
D_i^-(b)=\min_o\left(D_{i-1}^-(b-c(o))+\underline c_i(o)\right),
$$

with the analogous maximum recurrence for $D_i^+(b)$ and final optimization
over $b\le\Delta$. This encloses every admissible first-layer voltage while
preserving the shared budget.

## Spike-time extraction and layer propagation

Voltage cells determine possible and guaranteed first-spike times, after which downstream layers propagate spike-time and silence intervals.

A cell with upper voltage below threshold has no crossing. The first cell
whose upper bound reaches threshold gives a lower spike-time bound. A
pointwise lower voltage strictly above threshold proves every execution has
crossed and gives an upper bound. Possible silence remains explicit.

Later layers sum signed alpha-PSP intervals induced by presynaptic spike-time
intervals. This is a sound enclosure, but independent propagation discards
cross-neuron correlations created by the same input perturbation.

## Complete BnB

BnB prunes only with a sound decoder certificate; otherwise it continues until a class-changing exact leaf is found or the canonical finite set is exhausted.

A failed interval certificate means only that the subtree is unknown. A
replayed class change proves `not_robust`; exhaustive completion proves
`robust` even if the bound never prunes. The driver is
[[code/snnverify/verification/lif_bnb.py#verify_lif_ttfs]].

For $\Delta\le2$, LIF-CLEB batch-enumerates the baseline, all single moves,
all cost-two moves, and all pairs of distinct cost-one moves. It is an exact
finite-domain oracle for the supported threat model.

## Soundness obligations

Publication-ready soundness requires a theorem for every abstraction and decision step, not only exhaustive regression tests.

The proof must establish:

1. exact real alpha-PSP extrema on every time cell;
2. shared-budget MCKP enclosure of first-layer voltages;
3. sound extraction of first-spike and silence intervals;
4. layerwise voltage enclosure and hidden-sentinel non-propagation;
5. index-aware terminal decoder separation;
6. canonical-set completeness and safe BnB pruning; and
7. LIF-CLEB completeness for $\Delta\le2$.

The theorem draft is maintained separately in `paper/lif_soundness_draft.tex`.

## Numerical soundness

Floating-point decisions remain provisional because analytical formulas alone do not establish numerical enclosure.

The current forward approximates $W_0$ with twelve Halley iterations and
clamps arguments near the branch boundary. Interval code applies one-ULP
`nextafter` expansion, but cumulative product and sum error still needs a
directed-rounding or explicit $\gamma_n$ bound. Near-boundary disagreement
must yield `numerical_unknown`, never `robust`.

Required tests include NumPy--Torch forward agreement, high-precision Lambert
checks, all-silent and genuine ties, deadline boundary crossings, canonical
completeness, and exhaustive small-network comparison. These tests support but
do not replace the proof.

## Current tightness limitation

The present downstream interval abstraction is sound in intent but empirically vacuous because it forgets shared-input correlations after the first layer.

On a robust MNIST h200 sample with exact target-to-competitor gap about 1.80,
the root output intervals still became $[0.15,10]$ for every class. The bound
therefore pruned nothing and BnB fell back to enumeration. Current aggregate
root-proof and prune counts are both zero; see [[results#Verification results]].

A paper efficiency claim requires a correlation-preserving downstream margin
bound and nonzero pruning on held-out jobs.
