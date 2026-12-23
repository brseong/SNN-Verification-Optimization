# Post-submission Terminology and Notation Review

This preflight covers the post-submission working revision, its first-party
documentation, and the continuous-time LIF extension. It records reviewed
wording and unresolved meaning; it is not a new notation authority.

The earlier local PDF was removed from the tree in commit 9177748 and remains
in Git history under `submissions/neurips-2026/`. The current
TeX is not the submitted source.

## Authority and scope

The active IF manuscript is `paper/main.tex`. Its explicit definitions control IF terminology and symbols; [[model]] controls the separately scoped LIF dynamics and input-time conversion.

The NeurIPS 2026 submission record and reviews are preserved in
`reports/OpenReview.pdf` (submission 21350). The PDF contains one Area Chair
meta-review and four official reviews (uMiw, uDTS, Y6hZ, 5EVH). Their
project-local issue map is `reports/openreview_rebuttal_checklist.md`;
`reports/rebuttal_*_draft.md` contains draft responses. These are evidence
about reviewer concerns, not an authority for adopting new notation.

This pass covered `paper/main.tex`, `paper/checklist.tex`, the two active
READMEs, first-party `code/*.py` text, the rebuttal drafts, `paper/lif_soundness_draft.tex`,
and the LAT model, verification, experiment, and result documents. Historical
conference versions, vendored libraries, raw datasets, saved logs, and the
original review PDF were inspected for context but were not rewritten.

## Canonical forms

The table records forms already defined in the manuscript or the explicit LIF model. Identical-looking quantities with different domains retain separate definitions.

| Concept | Form and scope | Source |
|---|---|---|
| IF input time horizon | $T$ in discrete timesteps | `paper/main.tex`, Preliminaries |
| IF perturbation budget | $\Delta$ in input time-bin units | `paper/main.tex`, Perturbation model |
| IF perturbed input set | $\varepsilon(\mathbf{s}_0,\Delta)$, a set of input vectors | `paper/main.tex`, Perturbation model |
| IF shift coordinate | $\delta_p$, defined locally in the proof | `paper/main.tex`, CLEB proof |
| IF first-spike time | $s_{l,n}$; output class $\hat y=\arg\min_n s_{L,n}$ | `paper/main.tex`, Preliminaries |
| Firing threshold | $\theta$ | `paper/main.tex`, Preliminaries; [[model]] |
| LIF input levels | $Q$, distinct from the inference deadline | [[model#Input times and deadline]] |
| LIF inference deadline | $T_{\mathrm{end}}$ in continuous-time units | [[model#Input times and deadline]] |
| LIF time-bin step | $\eta=1.85/(Q-1)$ | [[model#Input times and deadline]] |
| IF bound primitives | Budget-Coupled IBP (BC-IBP), Cross-Layer Exact Bound (CLEB) | `paper/main.tex`, method sections |

The LIF admissible set is explicitly defined in [[verification#Threat model]]
by integer bin-shift cost followed by clipping. The IF paper's
$\varepsilon(\mathbf{s}_0,\Delta)$ is defined by an $L^1$ distance in
discrete input times. Reusing the same symbol without restating that domain
change would obscure the threat model, so the LIF set remains separately
named within the extension.

## Applied corrections

These source edits address conflicts whose meaning was fixed by the existing definitions and NeurIPS review map.

- `paper/main.tex`: the title now identifies the TTFS model without the
  broad “at scale” claim; the output separation check quantifies over every
  competitor; the CLEB appendix uses the same index-aware tie rule as the
  BC-IBP proof.
- `paper/main.tex`: claims that the voltage-margin filter itself is a sound
  pruning component were narrowed. The historical timing data remain
  measurements, while filter-free DFS plus proved bounds is the formal
  correctness path.
- `paper/main.tex`: the displayed step-activation envelope is described as a
  local example, with gap exactly $1$ at $V=\theta$; the blanket claim that
  $\alpha$-CROWN cannot tighten any SNN verification problem was removed.
- `paper/README.md`: perturbation budget uses $\Delta$, hidden width uses
  $n_h$, the h200 median speedup is 1047× as in the paper table, and the
  benchmark directory is identified correctly.
- `code/README.md`: the filter flags are described by their actual
  soundness status; the LIF verifier status is provisional; the decoder
  link points to [[model]]; input levels $Q$ and deadline
  $T_{\mathrm{end}}$ are distinguished.
- [[model]] and `paper/lif_soundness_draft.tex`: the firing threshold is $\theta$,
  the decoder uses $s_{L,k}$, and the deadline consistently uses
  $T_{\mathrm{end}}$.
- `paper/checklist.tex`: the Claims and Theory answers are marked ``No'' in
  this working revision rather than certifying the unresolved complexity
  statement and proof.

The reusable pattern list is
[`lat.md/terminology_lexicon.json`](terminology_lexicon.json). It checks known rejected
forms and reports candidate acronyms for manual review; it does not define
new scientific terms.

The lexicon flags the exact historical title when scanning the archive README.
That occurrence is a deliberate provenance quote, not a proposed title for
the working revision.

## Remaining revision checks

The following issues require mathematical or experimental decisions before a
future revised manuscript can make the corresponding claims.

| Issue | Evidence and required decision |
|---|---|
| Filter soundness | `reports/filter_soundness_rerun_results.md` gives multi-pixel counterexamples. Both active-set filters (efficient and legacy cutoff) and their `SNN_BNB_EFFICIENT` / `SNN_BNB_LEGACY_ACTIVE_SET` flags are removed from the IF verifier; it now always searches every pixel. Paper timings measured with the legacy cutoff are historical and must be rerun filter-free before a revised submission. |
| Complexity claim | The manuscript calls the robustness problem NP-complete, while its proof defines a *non-robustness* decision problem and gives NP membership. The reduction also inconsistently places the aggregator spike at $t=2$ and $t=1$ when explaining how the attack output ties at $t=2$; threshold-crossing timing must be rederived. Check the language, construction, and appropriate complexity class before changing the theorem. |
| Shift-vector type | In the CLEB proof, $\varepsilon(\mathbf{s}_0,\Delta)$ is first defined as a set of perturbed inputs but later contains $\delta$ shift vectors. Choose one typed domain and propagate it through the theorem and proof. |
| Linear-envelope claim | The blanket $\alpha$-CROWN conclusion and erroneous figure gap have been narrowed in the active prose. Recheck the exact displayed affine bounds against the implementation and verify any wider comparative claim empirically before a future submission. |
| Checklist | The Claims and Theory answers now honestly read ``No'' for the working revision. Revisit all answers against the final theorem, filter-free measurements, and code release before any future submission. |
| LIF extension | [[verification#Numerical soundness]] and the verification audit in [[results]] leave floating-point soundness and useful pruning provisional. Do not import LIF results into a future formal claim before these conditions close. |

The remaining actions are tracked in [[todo]]. The archived local PDF and
rebuttal drafts document the historical context; the edited source represents
a later working revision and is not the historical submission snapshot.

## Recheck

Run the skill checker over the active manuscript and first-party surfaces, then inspect all new equations and claims in context. A zero pattern count is only a terminology preflight result, not a soundness theorem.

```bash
python3 /root/.codex/skills/terminology-preflight/scripts/check_terms.py \
  --lexicon lat.md/terminology_lexicon.json \
  --surface manuscript \
  paper/main.tex paper/checklist.tex paper/README.md code/README.md \
  paper/lif_soundness_draft.tex lat.md/model.md lat.md/verification.md \
  lat.md/experiments.md lat.md/results.md lat.md/results-if.md \
  reports/rebuttal_*_draft.md code/*.py
```

`paper/` (except `paper/lif_soundness_draft.tex`) and `reports/` are currently ignored by Git, so those working-source
edits require explicit inclusion if this revision is later committed. The
archived PDF is outside those ignored directories and can be tracked normally.
