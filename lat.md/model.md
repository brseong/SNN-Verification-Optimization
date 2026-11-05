# Continuous-time LIF-TTFS Model

The verified model is a reset-free feed-forward first-spike network with equal membrane and synaptic time constants and a finite inference deadline.

## Scope

Only the neuronal dynamics are changed from the cumulative IF model; the finite-horizon spike-time decoder and perturbation semantics remain aligned with the IF experiments.

The fixed dynamics are

$$
\tau_m=\tau_s=1,\qquad g_{\mathrm{leak}}=1,\qquad \theta=1.
$$

The model is Göltz-style because it uses the equal-time-constant analytical
LIF crossing. It does not reproduce the original Fast&Deep readout.

## Voltage and first spike

Each active presynaptic first spike contributes an alpha-shaped PSP; hidden neurons that miss the deadline contribute nothing downstream.

For postsynaptic neuron $j$,

$$
V_j(t)=\frac1{g_{\mathrm{leak}}}\sum_iw_{ji}\alpha(t-s_i),
\qquad
\alpha(a)=\frac a{\tau_s}e^{-a/\tau_s}\mathbf1[a\ge0].
$$

The kernel peaks at $1/e$ and is not unit-peak normalized. It is the
$\tau_m=\tau_s$ alpha limit, not the unequal-time-constant double exponential.

For a causal prefix $C_m$ of sorted active spikes, define

$$
A_m=\sum_{i\in C_m}w_{ji}e^{s_i/\tau_s},\qquad
B_m=\sum_{i\in C_m}w_{ji}\frac{s_i}{\tau_s}e^{s_i/\tau_s},\qquad
r_m=\frac{B_m}{A_m}.
$$

The rising crossing candidate is

$$
z_m=-\frac{g_{\mathrm{leak}}\theta}{A_m}e^{r_m},
\qquad
t_m=\tau_s\bigl(r_m-W_0(z_m)\bigr).
$$

It is valid only when $A_m>0$, $z_m\in[-1/e,0)$, and
$s_{(m)}<t_m\le s_{(m+1)}$. The principal branch $W_0$ gives the first rising
crossing; $W_{-1}$ gives the later falling crossing. The neuron emits the
earliest valid candidate strictly before the deadline.

The training and NumPy reference implementations are
[[code/snnverify/models/lif_torch.py#GoeltzLIFLayer#forward]] and
[[code/snnverify/models/lif_numpy.py#lif_first_spike_layer]].

## Input times and deadline

The number of input levels $Q$ and the inference deadline $T_{\mathrm{end}}$ are distinct and must not be conflated.

An existing IF bin $b\in\{0,\ldots,Q-1\}$ is mapped without re-quantization:

$$
t(b)=0.15+\eta b,\qquad \eta=\frac{1.85}{Q-1}.
$$

All current experiments use $T_{\mathrm{end}}=10$. An event dataset's
no-event bin remains an active last-bin input, matching the IF encoding. A
crossing at or after the deadline is stored as the terminal time 10 with a
false activity flag and is not propagated from a hidden layer.

## Decoder and ties

Classification uses only output first-spike times and preserves the original lowest-index tie rule.

$$
\hat y=\operatorname*{arg\,min}_{k\in\{0,\ldots,K-1\}}s_{L,k}.
$$

All-silent output therefore predicts class 0. For sound output intervals
$[\ell_k,u_k]$, sufficient separation of baseline class $y$ is

$$
u_y<\ell_k\ (k<y),\qquad u_y\le\ell_k\ (k>y).
$$

The current code conservatively requires a positive gap for both cases; this
can lose certificates but cannot create a false robust result.

## Single-neuron example

This example shows why the principal Lambert branch is the implemented first-spike solution.

For one spike at $s=0.15$ with weight $w=4$ and unit dynamics,

$$
V(t)=4(t-0.15)e^{-(t-0.15)},\qquad
t^*=0.15-W_0(-1/4)\approx0.507403.
$$

Substitution gives $V(t^*)=1$. The $W_{-1}$ root occurs later on the falling
side of the PSP and is not the first threshold crossing.
