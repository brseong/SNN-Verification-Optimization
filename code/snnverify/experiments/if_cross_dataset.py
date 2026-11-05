"""Shared runner for the four historical IF event-dataset benchmark rows.

Preserves each row's seed, candidate-pool size, sample acceptance criterion,
method configuration, log fields, and output filename. These are historical
voltage-filter experiments; their soundness limitations remain in lat.md.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import TypedDict

import numpy as np

from snnverify.datasets.loaders import load_cifar10_dvs, load_dvs_gesture, load_nmnist
from snnverify.models.if_numpy import forward, prepare_weights
from snnverify.paths import BENCHMARK_ROOT, LOG_ROOT, PROJECT_ROOT
from snnverify.verification.if_config import CFG
from snnverify.verification.if_types import TImageBatch, TLabelBatch


class EventBenchmark(StrEnum):
    NMNIST = "nmnist"
    DVS_GESTURE = "dvs_gesture"
    DVS_GESTURE_500 = "dvs_gesture500"
    CIFAR10_DVS = "cifar10_dvs"


class IFMethod(StrEnum):
    MARGIN = "bnb_legacy"
    MARGIN_BCIBP = "bnb_legacy_ibp_coupled"


class IFVerdict(StrEnum):
    UNKNOWN = "unknown"
    ROBUST = "robust"
    NOT_ROBUST = "not_robust"
    TIMEOUT = "timeout"
    SKIPPED = "skipped_early"


Loader = Callable[[CFG], tuple[TImageBatch, TLabelBatch, TImageBatch, TLabelBatch]]


@dataclass(frozen=True)
class EventSpec:
    dataset: str
    loader: Loader
    hidden: int
    input_shape: tuple[int, int]
    classes: int
    pool_multiplier: int
    output_prefix: str
    log_prefix: str
    probe_name: str
    record_state_cache: bool = False


SPECS: dict[EventBenchmark, EventSpec] = {
    EventBenchmark.NMNIST: EventSpec(
        "nmnist", load_nmnist, 100, (64, 32), 10, 3,
        "nmnist", "nmnist", "probe_nmnist", True,
    ),
    EventBenchmark.DVS_GESTURE: EventSpec(
        "dvs_gesture", load_dvs_gesture, 100, (256, 128), 11, 5,
        "dvsgesture", "dvs", "probe_dvsgesture",
    ),
    EventBenchmark.DVS_GESTURE_500: EventSpec(
        "dvs_gesture", load_dvs_gesture, 500, (256, 128), 11, 5,
        "dvsgesture500", "dvs", "probe_dvsgesture",
    ),
    EventBenchmark.CIFAR10_DVS: EventSpec(
        "cifar10_dvs", load_cifar10_dvs, 100, (256, 128), 10, 5,
        "cifar10dvs", "dvs", "probe_cifar10dvs",
    ),
}
SEED = 42
NUM_STEPS = 5
NUM_SAMPLES = 10
TIMEOUT = 300
SUBPROCESS_BUFFER = 30
LABELS = {
    IFMethod.MARGIN: "BnB (voltage-margin filter)",
    IFMethod.MARGIN_BCIBP: "BnB + BC-IBP coupled",
}


class LogResult(TypedDict):
    verdict: IFVerdict
    solver_time: float | None
    state_checks: int | None
    state_hits: int | None
    pixels_before: int | None
    pixels_after: int | None
    ibp_calls: int | None
    ibp_prunes: int | None


def select_samples(spec: EventSpec) -> list[int]:
    input_size = spec.input_shape[0] * spec.input_shape[1]
    cfg = CFG(
        log_name=spec.probe_name, subtype=spec.dataset,
        load_data_func=spec.loader, seed=SEED, num_samples=NUM_SAMPLES,
        deltas=(1,), n_layer_neurons=(input_size, spec.hidden, spec.classes),
        layer_shapes=(spec.input_shape, (spec.hidden, 1), (spec.classes, 1)),
        num_steps=NUM_STEPS,
    )
    weights = prepare_weights(cfg=cfg, subtype=spec.dataset, load_data_func=spec.loader)
    images, _, *_ = spec.loader(cfg)
    random.seed(SEED)
    np.random.seed(SEED)
    pool_size = NUM_SAMPLES * spec.pool_multiplier
    if spec.pool_multiplier == 5:
        pool_size = min(len(images), pool_size)
    pool = random.sample(list(range(len(images))), k=pool_size)
    chosen: list[int] = []
    for index in pool:
        firing_times: list[np.ndarray] = []
        forward(cfg, weights, images[index], firing_times)
        # Preserve the original IF row's criterion for historical reproduction.
        if len(np.argwhere(firing_times[-1] == np.min(firing_times[-1]))[0]) != 1:
            continue
        chosen.append(int(index))
        if len(chosen) >= NUM_SAMPLES:
            break
    return chosen


def method_environment(method: IFMethod) -> dict[str, str]:
    env = {
        "SNN_BNB_EFFICIENT": "0", "SNN_BNB_LEGACY_ACTIVE_SET": "1",
        "SNN_BNB_PSM": "0",
    }
    if method is IFMethod.MARGIN_BCIBP:
        env.update({"SNN_BNB_IBP": "1", "SNN_BNB_IBP_COUPLED": "1", "SNN_BNB_IBP_EVERY": "100"})
    return env


def parse_log(path: Path) -> LogResult:
    result: LogResult = {
        "verdict": IFVerdict.UNKNOWN, "solver_time": None,
        "state_checks": None, "state_hits": None,
        "pixels_before": None, "pixels_after": None,
        "ibp_calls": None, "ibp_prunes": None,
    }
    if not path.exists():
        return result
    text = path.read_text(errors="ignore")
    for pattern, verdict in (
        (r"Not robust for sample .* and delta", IFVerdict.NOT_ROBUST),
        (r"\bRobust for sample .* and delta", IFVerdict.ROBUST),
    ):
        if re.search(pattern, text):
            result["verdict"] = verdict
            break
    match = re.search(r"Checking done in time (\d+\.?\d*)", text)
    if match:
        result["solver_time"] = float(match[1])
    match = re.search(r"State cache:\s*(\d+)\s*checks,\s*(\d+)\s*hits", text)
    if match:
        result["state_checks"], result["state_hits"] = int(match[1]), int(match[2])
    match = re.search(r"Filtered pixels:\s*(\d+)\s*->\s*(\d+)", text)
    if match:
        result["pixels_before"], result["pixels_after"] = int(match[1]), int(match[2])
    match = re.search(r"IBP:\s*(\d+)\s*calls,\s*(\d+)\s*prunes", text)
    if match:
        result["ibp_calls"], result["ibp_prunes"] = int(match[1]), int(match[2])
    return result


def verification_command(spec: EventSpec, prefix: str, delta: int, sample: int) -> list[str]:
    return [
        sys.executable, "-m", "snnverify.experiments.if_verify",
        "-p", prefix, "--test-type", spec.dataset, "--num-samples", "1",
        "--manual-indices", str(sample), "--n-hidden-neurons", str(spec.hidden),
        "--num-steps", str(NUM_STEPS), "--delta-max", str(delta),
        "--seed", str(SEED), "--np",
    ]


def run_one(spec: EventSpec, method: IFMethod, delta: int, sample: int, run_id: str) -> dict[str, object]:
    prefix = f"{spec.log_prefix}_{run_id}_{method.value}_d{delta}_s{sample}"
    env = os.environ.copy()
    env.update(method_environment(method))
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    start = time.time()
    timed_out = False
    try:
        process = subprocess.run(
            verification_command(spec, prefix, delta, sample), env=env, cwd=PROJECT_ROOT,
            timeout=TIMEOUT + SUBPROCESS_BUFFER, capture_output=True, text=True,
        )
        returncode, stderr = process.returncode, process.stderr[-400:]
    except subprocess.TimeoutExpired:
        returncode, stderr, timed_out = -1, "TIMEOUT", True
    wall = time.time() - start
    logs = sorted(LOG_ROOT.glob(f"*_{prefix}_*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    info = parse_log(logs[0]) if logs else parse_log(LOG_ROOT / prefix)
    row: dict[str, object] = {
        "method": method, "delta": delta, "sample_no": sample,
        "wall_time": wall, "solver_time": info["solver_time"],
        "verdict": IFVerdict.TIMEOUT if timed_out else info["verdict"],
        "timed_out": timed_out, "returncode": returncode,
        "stderr_tail": stderr, "log_file": logs[0].name if logs else None,
        "pixels_before": info["pixels_before"], "pixels_after": info["pixels_after"],
        "ibp_calls": info["ibp_calls"], "ibp_prunes": info["ibp_prunes"],
    }
    if spec.record_state_cache:
        row.update({"state_checks": info["state_checks"], "state_hits": info["state_hits"]})
    return row


def save_results(path: Path, spec: EventSpec, run_id: str, rows: list[dict[str, object]]) -> None:
    path.write_text(json.dumps({
        "config": {
            "subtype": spec.dataset, "num_steps": NUM_STEPS, "n_hidden": spec.hidden,
            "deltas": [1, 2], "samples": NUM_SAMPLES,
            "per_sample_timeout_s": TIMEOUT, "seed": SEED, "run_id": run_id,
            "methods": [{"key": method, "label": LABELS[method]} for method in IFMethod],
        }, "results": rows,
    }, indent=2))


def run(spec: EventSpec) -> None:
    run_id = time.strftime("%m%d%H%M%S")
    samples = select_samples(spec)
    BENCHMARK_ROOT.mkdir(parents=True, exist_ok=True)
    output = BENCHMARK_ROOT / f"{spec.output_prefix}_bench_{run_id}.json"
    rows: list[dict[str, object]] = []
    for delta in (1, 2):
        for method in IFMethod:
            consecutive_timeouts = 0
            for sample in samples:
                if consecutive_timeouts >= 2:
                    rows.append({
                        "method": method, "label": LABELS[method], "delta": delta,
                        "sample_no": sample, "wall_time": None, "solver_time": None,
                        "verdict": IFVerdict.SKIPPED, "timed_out": False,
                    })
                else:
                    row = run_one(spec, method, delta, sample, run_id)
                    row["label"] = LABELS[method]
                    rows.append(row)
                    consecutive_timeouts = consecutive_timeouts + 1 if row["timed_out"] else 0
                    print(f"{spec.dataset} h={spec.hidden} delta={delta} sample={sample}: {row['verdict']}", flush=True)
                save_results(output, spec, run_id, rows)
    print(f"Saved: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=EventBenchmark, choices=list(EventBenchmark), required=True)
    parser.add_argument("--dry-run", action="store_true", help="Show configuration without loading data or running jobs.")
    args = parser.parse_args()
    spec = SPECS[args.dataset]
    if args.dry_run:
        print(json.dumps({
            "dataset": spec.dataset, "hidden": spec.hidden, "num_steps": NUM_STEPS,
            "samples": NUM_SAMPLES, "seed": SEED, "timeout_s": TIMEOUT,
            "command": verification_command(spec, "dry_run", 1, 0),
            "methods": {method.value: method_environment(method) for method in IFMethod},
        }, indent=2))
    else:
        run(spec)


if __name__ == "__main__":
    main()
