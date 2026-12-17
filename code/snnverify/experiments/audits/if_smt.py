"""Compare SMT-only and LP-SMT local bounds in isolated worker processes.

Example: python -m snnverify.experiments.audits.if_smt --fan-ins 2 3 4 6 8 --timeout 5
The small canonical-forward enumeration is an observation after fitting; it
does not supply constraints, witnesses, or warm starts to either optimizer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import asdict
from fractions import Fraction
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from snnverify.experiments.audits.if_affine import Fixture, reference_config
from snnverify.models.if_numpy import forward
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import (
    AffineForm, FloatAffineForm, IFAffineRelaxation, IFAffineSolverError,
    IFAffineTimeout, IFDirectLPOptimizer, IFNeuronAffineBounds,
)
from snnverify.verification.if_smt import IFSMTOptimizer


def _exact(form: AffineForm | FloatAffineForm) -> AffineForm:
    if isinstance(form, AffineForm):
        return form
    return AffineForm(tuple(Fraction.from_float(a) for a in form.coefficients),
                      Fraction.from_float(form.intercept))


def _worker(weights: tuple[float, ...], method: IFAffineRelaxation, timeout: float) -> dict[str, object]:
    started = time.perf_counter()
    deadline = started + timeout
    n = len(weights)
    optimizer = IFSMTOptimizer(deadline=deadline) if method is IFAffineRelaxation.DIRECT_SMT else IFDirectLPOptimizer(deadline=deadline)
    result: dict[str, object] = {"fan_in": n, "weights": weights, "method": method.value}
    bounds: IFNeuronAffineBounds | None = None
    try:
        if isinstance(optimizer, IFSMTOptimizer):
            certificate = optimizer.fit_certificate(weights, (0,) * n, (4,) * n, threshold=100., terminal=4)
            bounds = certificate.bounds
            result["proof_methods"] = [certificate.lower.proof_kind.value, certificate.upper.proof_kind.value]
            result["midpoint_witnesses"] = [certificate.lower.midpoint_witness, certificate.upper.midpoint_witness]
        else:
            bounds = optimizer.fit(weights, (0,) * n, (4,) * n, threshold=100., terminal=4)
        result["status"] = "certified"
    except IFAffineTimeout as error:
        result.update(status="timeout", error=str(error))
    except IFAffineSolverError as error:
        result.update(status="error", error=str(error))
    result["fit_seconds"] = time.perf_counter() - started
    result["statistics"] = asdict(optimizer.statistics)
    # Isolated process high-water RSS, including the common import baseline.
    result["process_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.
    if bounds is not None:
        lo, hi = _exact(bounds.lower), _exact(bounds.upper)
        center = (2,) * n
        result.update(lower_midpoint=str(lo.evaluate(center)), upper_midpoint=str(hi.evaluate(center)),
                      lower_midpoint_float=float(lo.evaluate(center)), upper_midpoint_float=float(hi.evaluate(center)),
                      lower_coefficients=[str(a) for a in lo.coefficients], lower_intercept=str(lo.intercept),
                      upper_coefficients=[str(a) for a in hi.coefficients], upper_intercept=str(hi.intercept))
        if n <= 4:
            fixture = Fixture("smt_benchmark", (np.asarray([weights]),), center, 0, steps=5)
            config, matrices = reference_config(fixture)
            checked = 0
            for point in product(range(5), repeat=n):
                layers: list[np.ndarray] = []
                forward(config, matrices, np.asarray(point).reshape(1, n), layers_firing_time_return=layers)
                assert lo.evaluate(point) <= int(layers[0][0]) <= hi.evaluate(point)
                checked += 1
            result["canonical_points_checked"] = checked
    return result


def _weights(n: int) -> tuple[float, ...]:
    if n == 2:
        return (200., -200.)
    if n == 3:
        return (150., 150., -150.)
    values = (200., -150., 100., -50., 150., -100., 50., -200.)
    return tuple(values[i % len(values)] for i in range(n))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/if_smt_20261209")
    parser.add_argument("--fan-ins", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--timeout", type=float, default=5.)
    parser.add_argument("--worker", choices=[IFAffineRelaxation.DIRECT_SMT.value, IFAffineRelaxation.DIRECT_LP.value])
    args = parser.parse_args()
    if not np.isfinite(args.timeout) or args.timeout <= 0 or any(n < 1 for n in args.fan_ins):
        parser.error("positive finite timeout and fan-ins are required")
    if args.worker is not None:
        if len(args.fan_ins) != 1:
            parser.error("worker requires one fan-in")
        print(json.dumps(_worker(_weights(args.fan_ins[0]), IFAffineRelaxation(args.worker), args.timeout)))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = (Path(__file__).resolve(), PROJECT_ROOT / "code/snnverify/verification/if_smt.py",
                    PROJECT_ROOT / "code/snnverify/verification/if_affine.py",
                    PROJECT_ROOT / "code/snnverify/verification/if_bnb.py",
                    PROJECT_ROOT / "code/snnverify/verification/if_bounds.py",
                    PROJECT_ROOT / "code/snnverify/models/if_numpy.py")
    source_hashes: dict[str, str] = {}
    for source_path in source_paths:
        data = source_path.read_bytes()
        relative = source_path.relative_to(PROJECT_ROOT)
        source_hashes[str(relative)] = hashlib.sha256(data).hexdigest()
        target = args.output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    rows: list[dict[str, object]] = []
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for n in args.fan_ins:
        for method in (IFAffineRelaxation.DIRECT_SMT, IFAffineRelaxation.DIRECT_LP):
            if any(hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[str(path.relative_to(PROJECT_ROOT))]
                   for path in source_paths):
                raise RuntimeError("benchmark source changed during the run")
            command = [sys.executable, "-m", "snnverify.experiments.audits.if_smt", "--worker", method.value,
                       "--fan-ins", str(n), "--timeout", str(args.timeout)]
            try:
                process = subprocess.run(command, env=environment, cwd=PROJECT_ROOT,
                                         text=True, capture_output=True, timeout=args.timeout + 30)
                (args.output / f"n{n}_{method.value}.stderr.txt").write_text(process.stderr)
                if process.returncode:
                    raise RuntimeError(f"worker failed ({process.returncode}): {process.stderr[-2000:]}")
                payload: object = json.loads(process.stdout)
                if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
                    raise ValueError("worker must return a JSON object")
                row: dict[str, object] = dict(payload)
            except subprocess.TimeoutExpired:
                row = {"fan_in": n, "method": method.value, "status": "worker_timeout"}
            rows.append(row)
            (args.output / f"n{n}_{method.value}.json").write_text(json.dumps(row, indent=2) + "\n")
            print(f"n={n} {method.value}: {row['status']}, {row.get('fit_seconds')} s, "
                  f"midpoint [{row.get('lower_midpoint_float')}, {row.get('upper_midpoint_float')}]", flush=True)
    summary = {"config": {"domain": "integer box [0,4]^n", "threshold": 100, "delay": 1, "terminal": 4,
                           "objective": "local box midpoint; all slopes and intercepts free", "timeout_seconds": args.timeout,
                           "isolated_workers": True, "enumeration_after_fit_only": True,
                           "quantifier_elimination": "Z3 qe2",
                           "constant_optimum_certificate": True,
                           "source_sha256": source_hashes,
                           "memory": "isolated process peak RSS including imports; not solver-only memory",
                           "versions": {name: version(name) for name in ("z3-solver", "scipy", "numpy")}}, "rows": rows}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = ("fan_in", "method", "status", "fit_seconds", "lower_midpoint_float", "upper_midpoint_float",
              "process_peak_rss_mb", "canonical_points_checked")
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
