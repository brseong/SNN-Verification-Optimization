"""Compare the TIME_SHIFT IF relaxation with TIME_GRID, DIRECT_LP and box IBP.

Root-node L-infinity certificates only, on an MNIST IF checkpoint: the historical
784-100-100-10 network by default, or a deeper one named with --model.
The full radius-one box is never robust (a uniform one-bin delay silences every
output), so each case frees a random subset of pixels by the radius and fixes
the rest. Every method sees the same spike-time box; no branching is performed.
Random points of the box are replayed to catch a false certificate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from snnverify.datasets.loaders import load_fmnist, load_mnist
from snnverify.models.if_numpy import forward
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import (
    IFAffineRelaxation, IFAffineSolverError, IFAffineTimeout, IFLayerTimeInterval, IFTimeDomain, IFTimeNorm,
    verify_if_affine,
)
from snnverify.verification.if_bounds import ibp_prove_robust_box, if_voltage_roundoff_bounds
from snnverify.verification.if_config import CFG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/if_time_shift_20261216")
    parser.add_argument("--model", default="5_784_100_100_10", help="directory name under models/if")
    parser.add_argument("--dataset", choices=("mnist", "fmnist"), default="mnist")
    parser.add_argument("--steps", type=int, default=None, help="time bins; read from the model when omitted")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--radii", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--free", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--direct-lp-samples", type=int, default=0)
    parser.add_argument("--direct-lp-timeout", type=float, default=300.)
    args = parser.parse_args()
    directory = PROJECT_ROOT / "models/if" / args.model
    weights = [np.load(directory / f"weights_{index}.npy") for index in range(len(list(directory.glob("weights_*.npy"))))]
    if (directory / "threshold.txt").exists() and float((directory / "threshold.txt").read_text()) != 100.:
        raise ValueError("IF threshold differs from the verifier")
    settings = directory / "config.json"
    leading = [part for part in args.model.split("_") if part.isdigit()]
    steps = (args.steps if args.steps is not None else
             int(json.loads(settings.read_text())["num_time_levels"]) if settings.exists() else int(leading[0]))
    loader = load_fmnist if args.dataset == "fmnist" else load_mnist
    sizes = (784,) + tuple(len(matrix) for matrix in weights)
    flat = [np.asarray(matrix, dtype=np.float64).reshape(len(matrix), -1) for matrix in weights]
    config = CFG(log_name="if_time_shift", subtype=args.dataset, load_data_func=loader,
                 n_layer_neurons=sizes,
                 layer_shapes=((28, 28),) + tuple((size, 1) for size in sizes[1:]), num_steps=steps)
    _, _, images, labels = loader(config)
    errors = if_voltage_roundoff_bounds(flat, steps)
    args.output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    used = 0
    for sample in range(len(images)):
        if used == args.samples:
            break
        baseline: list[np.ndarray] = []
        prediction = forward(config, weights, images[sample], layers_firing_time_return=baseline)
        # Skip misclassified inputs and silent outputs, where the decoder only breaks a tie.
        if prediction != int(labels[sample]) or np.all(baseline[-1] >= steps - 1):
            continue
        used += 1
        image = np.asarray(images[sample])
        original = image.reshape(-1)
        for free, radius in ((free, radius) for free in args.free for radius in args.radii):
            random = np.random.default_rng((sample, free))
            chosen = np.sort(random.choice(len(original), size=free, replace=False))
            order = np.concatenate([np.setdiff1d(np.arange(len(original)), chosen), chosen])
            center = tuple(int(value) for value in original[order])
            permuted = [flat[0][:, order], *flat[1:]]
            domain = IFTimeDomain(center, radius, steps - 1, fixed_prefix=center[:len(center) - free], norm=IFTimeNorm.LINF)
            low, high = np.asarray(domain.lower, dtype=int), np.asarray(domain.upper, dtype=int)
            witness = False
            for _ in range(args.replays):
                point = np.empty(len(original), dtype=image.dtype)
                point[order] = random.integers(low, high + 1)
                witness = witness or forward(config, weights, point.reshape(image.shape)) != prediction
            trace: list[tuple[np.ndarray, np.ndarray]] = []
            start = time.perf_counter()
            proved = ibp_prove_robust_box(low, high, permuted, steps, 100., prediction, layer_bounds_return=trace,
                                          voltage_errors=errors)
            seconds = time.perf_counter() - start
            intervals = tuple(IFLayerTimeInterval(tuple(map(int, lo.reshape(-1))), tuple(map(int, hi.reshape(-1))))
                              for lo, hi in trace)
            unstable = [int(np.sum(np.asarray(i.minimum_time) < np.asarray(i.maximum_time))) for i in intervals]
            base = {"sample": sample, "free": free, "radius": radius, "prediction": prediction, "witness": bool(witness)}
            rows.append({**base, "method": "box_ibp", "proved": bool(proved), "seconds": seconds,
                         "unstable": unstable, "minimum_margin": None})
            plans = [(IFAffineRelaxation.TIME_GRID, False), (IFAffineRelaxation.TIME_SHIFT, False),
                     (IFAffineRelaxation.TIME_GRID, True), (IFAffineRelaxation.TIME_SHIFT, True)]
            if used <= args.direct_lp_samples:
                plans.append((IFAffineRelaxation.DIRECT_LP, True))
            for relaxation, supplied in plans:
                name = relaxation.value + ("+ibp" if supplied else "")
                start = time.perf_counter()
                deadline = start + args.direct_lp_timeout if relaxation is IFAffineRelaxation.DIRECT_LP else None
                try:
                    certificate = verify_if_affine(permuted, domain, prediction, relaxation=relaxation,
                                                   layer_intervals=intervals if supplied else None, deadline=deadline)
                except (IFAffineTimeout, IFAffineSolverError) as failure:
                    rows.append({**base, "method": name, "proved": False, "seconds": time.perf_counter() - start,
                                 "unstable": None, "minimum_margin": None, "error": type(failure).__name__})
                    continue
                seconds = time.perf_counter() - start
                margins = [float(value) for index, value in enumerate(certificate.competitor_lower_differences)
                           if index != prediction]
                rows.append({**base, "method": name, "proved": bool(certificate.proved), "seconds": seconds,
                             "unstable": [int(np.sum(np.asarray(layer.minimum_time) < np.asarray(layer.maximum_time)))
                                          for layer in certificate.layers],
                             "minimum_margin": min(margins), "mean_margin": float(np.mean(margins))})
        if used % 10 == 0:
            print(f"{used} samples", flush=True)
            (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    if any(row["proved"] and row["witness"] for row in rows):
        raise AssertionError("a certified case has a replayed counterexample")
    summary = []
    for free, radius in ((free, radius) for free in args.free for radius in args.radii):
        for method in dict.fromkeys(str(row["method"]) for row in rows):
            chosen = [row for row in rows if row["free"] == free and row["radius"] == radius and row["method"] == method]
            margins = [row["minimum_margin"] for row in chosen if row.get("minimum_margin") is not None]
            unstable = [row["unstable"] for row in chosen if row.get("unstable") is not None]
            summary.append({
                "free": free, "radius": radius, "method": method, "cases": len(chosen),
                "witnessed": sum(bool(row["witness"]) for row in chosen),
                "proved": sum(bool(row["proved"]) for row in chosen),
                "errors": sum("error" in row for row in chosen),
                "mean_minimum_margin": round(float(np.mean(margins)), 4) if margins else None,
                "mean_unstable_per_layer": np.mean(np.asarray(unstable), axis=0).round(2).tolist() if unstable else None,
                "mean_seconds": round(float(np.mean([row["seconds"] for row in chosen])), 4),
            })
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
