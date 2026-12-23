"""Probe: root BC-IBP intervals + incremental CROWN on the full MNIST IF network."""
import sys, time, json
from pathlib import Path
import numpy as np
from snnverify.experiments.audits.if_affine import Fixture, reference_config
from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import IFTimeDomain, IFLayerTimeInterval
from snnverify.verification.if_bounds import ibp_prove_robust_multilayer, if_voltage_roundoff_bounds
from snnverify.verification.if_incremental import IFIncrementalVerifier
root = Path('/root/.codex/worktrees/9322/SNN-Verification-Optimization')
W = [np.load(root / f'models/if/5_784_100_100_10/weights_{i}.npy') for i in range(3)]
D = (W[0].reshape(100, 784), W[1].reshape(100, 100), W[2].reshape(10, 100))
samples = [int(s) for s in sys.argv[1].split(',')]; budgets = [int(s) for s in sys.argv[2].split(',')]
rounds = [int(s) for s in sys.argv[3].split(',')]; timeout = float(sys.argv[4])
f = open('/data/SNN-Verification-Optimization/data/mnist/MNIST/raw/t10k-images-idx3-ubyte', 'rb')
errors = if_voltage_roundoff_bounds(D, 5)
for sample in samples:
    f.seek(16 + sample * 784)
    center = tuple(int(v) for v in (255 - np.frombuffer(f.read(784), dtype=np.uint8).astype(int)) * 4 // 255)
    for budget in budgets:
        cfg, matrices = reference_config(Fixture('mnist', D, center, budget, steps=5))
        prediction = int(forward(cfg, matrices, np.asarray(center).reshape(cfg.layer_shapes[0])))
        image = np.asarray(center).reshape(cfg.layer_shapes[0])
        remaining = np.asarray([np.unravel_index(i, cfg.layer_shapes[0]) for i in range(784)], dtype=int).reshape(-1, 2)
        started = time.perf_counter(); lo = hi = None; bc = True
        for negative in range(budget + 1):
            trace = []
            bc &= bool(ibp_prove_robust_multilayer(image, remaining, negative, budget - negative, matrices, 5, 100, prediction, 10,
                                                   layer_bounds_return=trace, voltage_errors=errors))
            lo = [a for a, _ in trace] if lo is None else [np.minimum(o, a) for o, (a, _) in zip(lo, trace)]
            hi = [b for _, b in trace] if hi is None else [np.maximum(o, b) for o, (_, b) in zip(hi, trace)]
        intervals = tuple(IFLayerTimeInterval(tuple(int(v) for v in np.ravel(a)), tuple(int(v) for v in np.ravel(b))) for a, b in zip(lo, hi))
        print(json.dumps({'sample': sample, 'budget': budget, 'prediction': prediction, 'bc_ibp_root_proved': bc,
                          'bc_seconds': round(time.perf_counter() - started, 2),
                          'unstable': [int(np.sum(np.ravel(a) != np.ravel(b))) for a, b in zip(lo, hi)],
                          'out_lo': [int(v) for v in np.ravel(lo[-1])], 'out_hi': [int(v) for v in np.ravel(hi[-1])]}), flush=True)
        verifier = IFIncrementalVerifier(D, IFTimeDomain(center, budget, 4), prediction, layer_intervals=intervals)
        try:
            for r in rounds:
                started = time.perf_counter()
                result = verifier.refine(r, timeout=timeout); c = result.certificate
                print(json.dumps({'sample': sample, 'budget': budget, 'rounds': r, 'proved': c.proved,
                                  'margins': [round(v, 3) for v in c.competitor_lower_differences],
                                  'seconds': round(time.perf_counter() - started, 2), 'expired': result.expired, 'error': result.error,
                                  'lp_solves': result.statistics.lp_solves, 'cuts': result.statistics.added_constraints,
                                  'models': result.size.models, 'trials': result.plane_selection_trials,
                                  'improvements': result.plane_selection_improvements}), flush=True)
        finally:
            verifier.close()
