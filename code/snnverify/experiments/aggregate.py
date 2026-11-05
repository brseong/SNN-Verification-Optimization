"""Aggregate repeated LIF verification runs without inflating sample counts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from snnverify.verification.protocol import LIFBackend, LIFVerdict, Suite, parse_result_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(parse_result_row(json.loads(line)))
    return rows


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def repeat_directories(root: Path, cores: list[int]) -> list[tuple[int, Path]]:
    if not cores:
        raise ValueError("repeat manifest must contain at least one physical core")
    return [(cores[0], root)] + [
        (core, root / "repeats" / f"core{core}") for core in cores[1:]
    ]


def _finite_elapsed(row: dict[str, Any]) -> float | None:
    if row["result"]["verdict"] is LIFVerdict.SKIP:
        return None
    value = float(row["result"].get("elapsed_s", math.nan))
    return value if math.isfinite(value) else None


def aggregate(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    cores = [int(value) for value in manifest["physical_cores"]]
    suites = [Suite(value) for value in manifest["suites"]]
    backend = LIFBackend(manifest["backend"])
    repeats = repeat_directories(root, cores)
    by_job: dict[tuple[Suite, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    rows_per_repeat: dict[str, dict[str, int]] = {}
    for core, directory in repeats:
        rows_per_repeat[str(core)] = {}
        for suite in suites:
            rows = read_jsonl(directory / f"{suite.value}_{backend.value}_lif.jsonl")
            rows_per_repeat[str(core)][suite.value] = len(rows)
            for row in rows:
                by_job[(suite, str(row["job_id"]))][core] = row

    jobs: list[dict[str, Any]] = []
    decisive_conflicts = 0
    checkpoint_conflicts = 0
    for (suite, job_id), repeated in sorted(by_job.items()):
        example = next(iter(repeated.values()))
        verdicts = {core: row["result"]["verdict"] for core, row in repeated.items()}
        decisive = {value for value in verdicts.values()
                    if value in {LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST}}
        decisive_conflict = len(decisive) > 1
        decisive_conflicts += int(decisive_conflict)
        hashes = {str(row["checkpoint_sha256"]) for row in repeated.values()}
        checkpoint_conflict = len(hashes) > 1
        checkpoint_conflicts += int(checkpoint_conflict)
        elapsed = [value for row in repeated.values()
                   if (value := _finite_elapsed(row)) is not None]
        solved_elapsed = [
            float(row["result"]["elapsed_s"]) for row in repeated.values()
            if row["result"]["verdict"] in {LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST}
            and math.isfinite(float(row["result"].get("elapsed_s", math.nan)))
        ]
        mean = float(np.mean(solved_elapsed)) if solved_elapsed else None
        cv = (float(np.std(solved_elapsed, ddof=1) / mean)
              if mean and len(solved_elapsed) >= 2 else None)
        verdict_counter = Counter(verdicts.values())
        consensus = (next(iter(verdict_counter)) if len(verdict_counter) == 1
                     else "mixed")
        jobs.append({
            "suite": suite,
            "job_id": job_id,
            "dataset": example["dataset"],
            "architecture": example["architecture"],
            "delta": example["delta"],
            "method": example["method"],
            "split": example["split"],
            "sample_id": example["sample_id"],
            "repetitions": len(repeated),
            "complete": len(repeated) == len(cores),
            "cores": sorted(repeated),
            "verdicts": dict(verdict_counter),
            "consensus_verdict": consensus,
            "decisive_conflict": decisive_conflict,
            "checkpoint_conflict": checkpoint_conflict,
            "runtime_median_s": float(np.median(elapsed)) if elapsed else None,
            "runtime_repeat_iqr_s": (float(np.percentile(elapsed, 75)
                                                   - np.percentile(elapsed, 25))
                                      if elapsed else None),
            "solved_runtime_cv": cv,
        })

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in jobs:
        key = (f"{row['suite']}:{row['dataset']}:"
               f"h{'x'.join(map(str, row['architecture']))}:"
               f"d{row['delta']}:{row['method']}")
        grouped[key].append(row)
    groups: dict[str, Any] = {}
    for key, values in grouped.items():
        complete = [row for row in values if row["complete"]]
        timings = np.asarray([row["runtime_median_s"] for row in complete
                              if row["runtime_median_s"] is not None], dtype=float)
        cvs = np.asarray([row["solved_runtime_cv"] for row in complete
                          if row["solved_runtime_cv"] is not None], dtype=float)
        verdicts = Counter(row["consensus_verdict"] for row in complete)
        groups[key] = {
            "jobs": len(values),
            "complete_jobs": len(complete),
            "verdicts": dict(verdicts),
            "runtime_mean_s": float(np.mean(timings)) if timings.size else None,
            "runtime_median_s": float(np.median(timings)) if timings.size else None,
            "runtime_iqr_s": (float(np.percentile(timings, 75)
                                           - np.percentile(timings, 25))
                              if timings.size else None),
            "repeat_cv_median": float(np.median(cvs)) if cvs.size else None,
        }
    return {
        "status": manifest["status"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "physical_cores": cores,
        "rows_per_repeat": rows_per_repeat,
        "audit": {
            "jobs_seen": len(jobs),
            "complete_jobs": sum(row["complete"] for row in jobs),
            "decisive_verdict_conflicts": decisive_conflicts,
            "checkpoint_conflicts": checkpoint_conflicts,
        },
        "groups": groups,
        "jobs": jobs,
    }


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest or args.root / "repeat_manifest.json"
    output_path = args.output or args.root / "repeated_summary.json"
    payload = aggregate(args.root, json.loads(manifest_path.read_text()))
    atomic_json(output_path, payload)
    print(output_path)


if __name__ == "__main__":
    main()
