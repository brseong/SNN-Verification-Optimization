"""Compare TIME_SHIFT with the other IF relaxations on deep synthetic networks.

Uses the deep fixture families of the earlier CROWN audit under L-infinity
boxes. Inputs are few, so every box is enumerated: robustness and the exact
minimum output difference are known, and every certificate and margin plane
is checked against them. Root domains only.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import time

import numpy as np

from snnverify.experiments.audits.if_affine import admissible_inputs, deep_fixtures, reference_config
from snnverify.models.if_numpy import forward
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import (
    AffineForm, FloatAffineForm, IFAffineRelaxation, IFAffineSolverError, IFAffineTimeout, IFLayerTimeInterval,
    IFTimeDomain, IFTimeNorm, verify_if_affine,
)
from snnverify.verification.if_bounds import ibp_prove_robust_box, if_voltage_roundoff_bounds


def exact(form: AffineForm | FloatAffineForm, point: tuple[int, ...]) -> Fraction:
    if isinstance(form, AffineForm):
        return form.evaluate(point)
    return Fraction.from_float(float(form.intercept)) + sum(
        (Fraction.from_float(float(a)) * value for a, value in zip(form.coefficients, point)), Fraction(0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/if_time_shift_deep_20261216")
    parser.add_argument("--hidden-depths", type=int, nargs="+", default=[1, 3, 7, 15])
    parser.add_argument("--models-per-depth", type=int, default=16)
    parser.add_argument("--radii", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--widths", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slow-timeout", type=float, default=60.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plans = [(IFAffineRelaxation.TIME_GRID, False), (IFAffineRelaxation.TIME_SHIFT, False),
             (IFAffineRelaxation.TIME_GRID, True), (IFAffineRelaxation.TIME_SHIFT, True),
             (IFAffineRelaxation.ORDER_CELLS, False), (IFAffineRelaxation.DIRECT_LP, True)]
    rows: list[dict[str, object]] = []
    for width in args.widths:
        for fixture in deep_fixtures(tuple(args.hidden_depths), args.models_per_depth, tuple(args.radii), width, args.seed):
            config, matrices = reference_config(fixture)
            terminal = fixture.steps - 1
            domain = IFTimeDomain(fixture.center, fixture.budget, terminal, norm=IFTimeNorm.LINF)
            prediction = forward(config, matrices, np.asarray(fixture.center).reshape(1, width))
            points = admissible_inputs(domain)
            outputs = []
            for point in points:
                times: list[np.ndarray] = []
                label = forward(config, matrices, np.asarray(point).reshape(1, width), layers_firing_time_return=times)
                outputs.append((label, tuple(int(value) for value in times[-1])))
            robust = all(label == prediction for label, _ in outputs)
            competitor = 1 - prediction
            exact_margin = min(times[competitor] - times[prediction] for _, times in outputs)
            base = {"case": fixture.name, "width": width, "family": fixture.family.value,
                    "hidden_layers": len(fixture.weights) - 1, "radius": fixture.budget, "inputs": len(points),
                    "robust": robust, "exact_margin": exact_margin}
            trace: list[tuple[np.ndarray, np.ndarray]] = []
            start = time.perf_counter()
            proved = ibp_prove_robust_box(np.asarray(domain.lower, dtype=int), np.asarray(domain.upper, dtype=int),
                                          matrices, fixture.steps, 100., prediction, layer_bounds_return=trace,
                                          voltage_errors=if_voltage_roundoff_bounds(fixture.weights, fixture.steps))
            seconds = time.perf_counter() - start
            if proved and not robust:
                raise AssertionError(f"box IBP certified the non-robust case {fixture.name}")
            intervals = tuple(IFLayerTimeInterval(tuple(map(int, lo.reshape(-1))), tuple(map(int, hi.reshape(-1))))
                              for lo, hi in trace)
            ibp_margin = int(trace[-1][0].reshape(-1)[competitor]) - int(trace[-1][1].reshape(-1)[prediction])
            rows.append({**base, "method": "box_ibp", "proved": bool(proved), "seconds": seconds, "margin": ibp_margin})
            for relaxation, supplied in plans:
                name = relaxation.value + ("+ibp" if supplied else "")
                start = time.perf_counter()
                slow = relaxation in (IFAffineRelaxation.ORDER_CELLS, IFAffineRelaxation.DIRECT_LP)
                try:
                    certificate = verify_if_affine(fixture.weights, domain, prediction, relaxation=relaxation,
                                                   layer_intervals=intervals if supplied else None,
                                                   deadline=start + args.slow_timeout if slow else None)
                except (IFAffineTimeout, IFAffineSolverError) as failure:
                    rows.append({**base, "method": name, "proved": False, "seconds": time.perf_counter() - start,
                                 "margin": None, "error": type(failure).__name__})
                    continue
                seconds = time.perf_counter() - start
                if certificate.proved and not robust:
                    raise AssertionError(f"{name} certified the non-robust case {fixture.name}")
                plane = certificate.competitor_lower_forms[competitor]
                for point, (_, times) in zip(points, outputs):
                    if exact(plane, point) > times[competitor] - times[prediction]:
                        raise AssertionError(f"{name} margin plane exceeds the exact difference in {fixture.name}")
                rows.append({**base, "method": name, "proved": bool(certificate.proved), "seconds": seconds,
                             "margin": float(certificate.competitor_lower_differences[competitor])})
        print(f"width {width} done", flush=True)
        (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    methods = list(dict.fromkeys(str(row["method"]) for row in rows))
    summary = []
    groups = [("all", lambda row: True)] + [(f"h{depth}", lambda row, depth=depth: row["hidden_layers"] == depth)
                                           for depth in args.hidden_depths]
    for label, keep in groups:
        for method in methods:
            chosen = [row for row in rows if row["method"] == method and keep(row)]
            gaps = [float(row["exact_margin"]) - float(row["margin"]) for row in chosen if row["margin"] is not None]
            summary.append({"group": label, "method": method, "cases": len(chosen),
                            "robust": sum(bool(row["robust"]) for row in chosen),
                            "proved": sum(bool(row["proved"]) for row in chosen),
                            "errors": sum("error" in row for row in chosen),
                            "mean_margin_gap": round(float(np.mean(gaps)), 3) if gaps else None,
                            "mean_seconds": round(float(np.mean([float(row["seconds"]) for row in chosen])), 4)})
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
