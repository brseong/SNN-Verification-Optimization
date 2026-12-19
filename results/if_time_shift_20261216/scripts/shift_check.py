from fractions import Fraction
from itertools import product
import numpy as np, time
from snnverify.experiments.audits.if_affine import Fixture, admissible_inputs, reference_config
from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import (IFAffineRelaxation, IFTimeDomain, IFTimeNorm, fit_if_neuron_affine,
                                               verify_if_affine)
R = IFAffineRelaxation
def ev(form, point):
    return Fraction.from_float(float(form.intercept)) + sum(
        (Fraction.from_float(float(a)) * x for a, x in zip(form.coefficients, point)), Fraction(0))
rng = np.random.default_rng(5)
# single neurons, exhaustive
gap = {R.TIME_SHIFT: [0, 0], R.TIME_GRID: [0, 0]}; cases = 0
for trial in range(400):
    n = int(rng.integers(1, 5)); terminal = int(rng.integers(2, 6))
    weights = tuple(float(x) for x in (rng.integers(-6, 9, n) * 25. if trial % 2 else rng.uniform(-250, 250, n)))
    lo = tuple(int(x) for x in rng.integers(0, terminal + 1, n)); hi = tuple(int(min(terminal, l + rng.integers(0, 4))) for l in lo)
    fixture = Fixture("s", (np.asarray([weights]),), lo, 0, steps=terminal + 1)
    cfg, matrices = reference_config(fixture)
    pts = list(product(*[range(a, b + 1) for a, b in zip(lo, hi)]))
    T = []
    for point in pts:
        times = []; forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=times); T.append(int(times[0][0]))
    for rel in gap:
        b = fit_if_neuron_affine(weights, lo, hi, terminal=terminal, relaxation=rel)
        for point, t in zip(pts, T):
            l, u = ev(b.lower, point), ev(b.upper, point)
            assert l <= t <= u, (rel, weights, lo, hi, terminal, point, t, float(l), float(u))
            gap[rel][0] += float(t - l); gap[rel][1] += float(u - t)
    cases += len(pts)
print("single neurons ok; mean slack lower/upper:", {k.value: (v[0] / cases, v[1] / cases) for k, v in gap.items()})
# networks, exhaustive
stat = {R.TIME_SHIFT: [0, 0.], R.TIME_GRID: [0, 0.]}; nets = 0
for trial in range(150):
    d = int(rng.integers(2, 5)); eps = int(rng.integers(1, 3))
    weights = (rng.integers(-3, 5, size=(4, d)) * 50., rng.integers(-3, 5, size=(3, 4)) * 50., rng.integers(-3, 5, size=(3, 3)) * 50.)
    center = tuple(int(x) for x in rng.integers(0, 5, d))
    fixture = Fixture("n", weights, center, eps, steps=5)
    cfg, matrices = reference_config(fixture)
    domain = IFTimeDomain(center, eps, 4, norm=IFTimeNorm.LINF)
    prediction = forward(cfg, matrices, np.asarray(center).reshape(1, d))
    outs = []
    for point in admissible_inputs(domain):
        times = []; label = forward(cfg, matrices, np.asarray(point).reshape(1, d), layers_firing_time_return=times)
        outs.append((point, label, times))
    robust = all(label == prediction for _, label, _ in outs); nets += 1
    for rel in stat:
        cert = verify_if_affine(weights, domain, prediction, relaxation=rel)
        assert not cert.proved or robust, (rel, trial)
        for point, _, times in outs:
            for layer, actual in zip(cert.layers, times):
                assert np.all(np.asarray(layer.minimum_time) <= actual) and np.all(actual <= np.asarray(layer.maximum_time)), (rel, trial)
            for i, plane in enumerate(cert.competitor_lower_forms):
                assert ev(plane, point) <= int(times[-1][i]) - int(times[-1][prediction]), (rel, trial, i)
        stat[rel][0] += cert.proved
        stat[rel][1] += sum(float(v) for i, v in enumerate(cert.competitor_lower_differences) if i != prediction)
print("networks ok:", nets, {k.value: (v[0], round(v[1] / nets, 3)) for k, v in stat.items()})
