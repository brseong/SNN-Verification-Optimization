"""Box propagation versus TIME_SHIFT CROWN on trained ETTFS MNIST perceptrons.

Root-node L-infinity certificates in paper inference mode. Each case frees a
random subset of pixels by the radius and fixes the rest. Random points of the
box are replayed through the fused ETTFS model to catch a false certificate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from snnverify.models.ettfs import forward_numpy, load_fused
from snnverify.paths import PROJECT_ROOT
from snnverify.training.ettfs import DatasetName, load_training_data
from snnverify.verification.ettfs_affine import dense_layers, firing_times, verify_ettfs_time_shift
from snnverify.verification.if_affine import IFTimeDomain, IFTimeNorm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="directory name under models/ettfs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mnist", "fmnist"), default="mnist")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--radii", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--free", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320, 784])
    parser.add_argument("--replays", type=int, default=30)
    args = parser.parse_args()
    inference = load_fused(PROJECT_ROOT / "models/ettfs" / args.model / "verification/fused_paper.pt", torch.device("cpu"))
    export, config = inference.export, inference.export.config
    layers = dense_layers(export)
    steps, threshold = config.steps, float(config.threshold)
    _, _, test, _ = load_training_data(DatasetName(args.dataset), config)
    args.output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    used = 0
    for sample in range(len(test)):
        if used == args.samples:
            break
        values, label = test[sample]
        original = np.asarray(values).reshape(-1).astype(np.int64)
        scores, _ = forward_numpy(export, original[None].astype(np.asarray(values).dtype))
        prediction = int(np.argmax(scores[0]))
        baseline = firing_times(layers, original, threshold, steps)
        if prediction != int(label) or int(np.argmin(baseline[-1])) != prediction:
            continue
        used += 1
        for free, radius in ((free, radius) for free in args.free for radius in args.radii):
            random = np.random.default_rng((sample, free))
            chosen = np.sort(random.choice(len(original), size=free, replace=False))
            order = np.concatenate([np.setdiff1d(np.arange(len(original)), chosen), chosen])
            center = tuple(int(value) for value in original[order])
            permuted = ((layers[0][0][:, order], layers[0][1]),) + tuple(layers[1:])
            domain = IFTimeDomain(center, radius, steps - 1, fixed_prefix=center[:len(center) - free], norm=IFTimeNorm.LINF)
            low, high = np.asarray(domain.lower, dtype=np.int64), np.asarray(domain.upper, dtype=np.int64)
            points = np.empty((args.replays, len(original)), dtype=np.asarray(values).dtype)
            points[:, order] = random.integers(low, high + 1, size=(args.replays, len(original)))
            replayed, _ = forward_numpy(export, points)
            witness = bool(np.any(np.argmax(replayed, axis=1) != prediction))
            start = time.perf_counter()
            certificate = verify_ettfs_time_shift(permuted, domain, prediction, threshold=threshold, steps=steps)
            seconds = time.perf_counter() - start
            others = [index for index in range(len(certificate.box_margins)) if index != prediction]
            rows.append({
                "sample": sample, "free": free, "radius": radius, "prediction": prediction, "witness": witness,
                "box_proved": certificate.box_proved, "crown_proved": certificate.crown_proved,
                "box_margin": min(certificate.box_margins[index] for index in others),
                "crown_margin": min(certificate.crown_margins[index] for index in others),
                "box_unstable": [int(np.sum(lo < hi)) for lo, hi in certificate.box_intervals],
                "crown_unstable": [int(np.sum(lo < hi)) for lo, hi in certificate.crown_intervals],
                "seconds": seconds,
            })
        if used % 10 == 0:
            print(f"{used} samples", flush=True)
            (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    if any((row["box_proved"] or row["crown_proved"]) and row["witness"] for row in rows):
        raise AssertionError("a certified case has a replayed counterexample")
    summary = []
    for free, radius in ((free, radius) for free in args.free for radius in args.radii):
        chosen = [row for row in rows if row["free"] == free and row["radius"] == radius]
        summary.append({
            "free": free, "radius": radius, "cases": len(chosen),
            "witnessed": sum(bool(row["witness"]) for row in chosen),
            "box_proved": sum(bool(row["box_proved"]) for row in chosen),
            "crown_proved": sum(bool(row["crown_proved"]) for row in chosen),
            "crown_only": sum(bool(row["crown_proved"]) and not row["box_proved"] for row in chosen),
            "box_only": sum(bool(row["box_proved"]) and not row["crown_proved"] for row in chosen),
            "mean_box_margin": round(float(np.mean([row["box_margin"] for row in chosen])), 3),
            "mean_crown_margin": round(float(np.mean([row["crown_margin"] for row in chosen])), 3),
            "mean_box_unstable": np.mean([row["box_unstable"] for row in chosen], axis=0).round(1).tolist(),
            "mean_crown_unstable": np.mean([row["crown_unstable"] for row in chosen], axis=0).round(1).tolist(),
            "mean_seconds": round(float(np.mean([row["seconds"] for row in chosen])), 3),
        })
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
