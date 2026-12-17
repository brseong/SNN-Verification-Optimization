The `if_lp_s*_iteration*.npz` files are actual first-layer IF master LPs from
MNIST samples 576 and 1731, with an L-infinity input-time radius of three,
five time bins and checkpoint `5_784_100_100_10`.

They contain `objective`, `rows` and `targets`, with all LP variables free.
They reproduce HiGHS 1.12.0 dual-simplex UNKNOWN despite a strictly feasible
constant lower plane. The interior-point method solves both with midpoint
optimum 1.5. Regression tests use these fixed arrays, not regenerated cuts.

Capture, native logs and identical-matrix solver comparisons are recorded in
`results/if_affine_lp_diagnosis_20261130/`. The pre-fix observed source has SHA256
`35a825cb64c4a0f99a2e7d53cc80d85611bf7f8d288af180aaced5dda355c92a`.
These tests check master LP recovery; exhaustive small-graph tests check the
subsequent separation and complete neuron bounds.
