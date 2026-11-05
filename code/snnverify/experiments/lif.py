#!/usr/bin/env python3
"""Manifest-driven continuous-time LIF replication of the IF experiments."""
from __future__ import annotations

from snnverify.paths import PROJECT_ROOT, BENCHMARK_ROOT, LIF_MANIFEST, LIF_MODEL_ROOT

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import time
from typing import Any, Iterable

# The CPU table is defined as one NumPy process with one BLAS thread.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

from snnverify.verification.lif_bnb import (
    LIFThreatSpec,
    LIFVerifyConfig,
    load_lif_model_spec,
    verify_lif_ttfs,
)
from snnverify.verification.lif_bounds import lif_bcibp_bound_node
from snnverify.verification.lif_cleb import lif_cleb
from snnverify.datasets.lif import DATASETS, LIFDatasetBundle, load_lif_dataset
from snnverify.verification.protocol import (
    VERIFY_METHOD_ORDER, LIFBackend, LIFMethod, LIFVerdict, SampleProtocol,
    Suite, parse_result_row,
)
from snnverify.models.lif_numpy import LIFLayerForwardResult, lif_ttfs_forward_batch


class ExperimentArgs(argparse.Namespace):
    suite: Suite
    manifest: Path
    checkpoint_root: Path
    checkpoint_map: Path | None
    results_dir: Path
    backend: LIFBackend
    device: str
    timeout: float | None
    time_step: float
    min_time_step: float
    exact_batch_size: int
    numerical_tolerance: float
    cpu_affinity: list[int] | None
    sample_protocol: SampleProtocol
    paired_samples_json: Path | None
    force: bool


class RootProofTimeout(Exception):
    pass


def parse_args() -> ExperimentArgs:
    root = PROJECT_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Suite, choices=list(Suite), default=Suite.MANIFEST)
    parser.add_argument("--manifest", type=Path,
                        default=LIF_MANIFEST)
    parser.add_argument("--checkpoint-root", type=Path, default=LIF_MODEL_ROOT)
    parser.add_argument("--checkpoint-map", type=Path)
    parser.add_argument("--results-dir", type=Path,
                        default=BENCHMARK_ROOT / "lif")
    parser.add_argument("--backend", type=LIFBackend, choices=list(LIFBackend),
                        default=LIFBackend.NUMPY)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--time-step", type=float, default=0.05)
    parser.add_argument("--min-time-step", type=float, default=0.05)
    parser.add_argument("--exact-batch-size", type=int, default=256)
    parser.add_argument("--numerical-tolerance", type=float, default=1e-9)
    parser.add_argument("--cpu-affinity", type=int, nargs="+")
    parser.add_argument("--sample-protocol", type=SampleProtocol,
                        choices=list(SampleProtocol), default=SampleProtocol.LIF)
    parser.add_argument("--paired-samples-json", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(namespace=ExperimentArgs())


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported LIF paper manifest schema")
    payload["suites"] = {
        Suite(name): block for name, block in payload["suites"].items()
    }
    return payload


def architecture_key(dataset: str, q: int, hidden: Iterable[int]) -> str:
    return f"{dataset}:q{q}:h{'x'.join(map(str, hidden))}"


def checkpoint_path(
    root: Path,
    mapping: dict[str, str],
    dataset: str,
    q: int,
    hidden: list[int],
    seed: int,
) -> Path:
    key = architecture_key(dataset, q, hidden)
    if key in mapping:
        return Path(mapping[key]).expanduser().resolve()
    name = f"lif_goltz_ct_{dataset}_q{q}_h{'x'.join(map(str, hidden))}_seed{seed}"
    return (root / name / "best.pt").resolve()


def freeze_checkpoint(source: Path, results_dir: Path) -> tuple[Path, Any]:
    model = load_lif_model_spec(source)
    target_dir = results_dir / "checkpoints"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{model.checkpoint_hash}.pt"
    if not target.exists():
        temporary = target.with_suffix(f".tmp.{os.getpid()}")
        shutil.copy2(source, temporary)
        copied_hash = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if copied_hash != model.checkpoint_hash:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("checkpoint changed during immutable snapshot")
        os.replace(temporary, target)
    frozen = load_lif_model_spec(target)
    if frozen.checkpoint_hash != model.checkpoint_hash:
        raise RuntimeError("frozen checkpoint hash mismatch")
    return target, frozen


def _original_train_sample(
    bundle: LIFDatasetBundle, index: int
) -> tuple[np.ndarray, int]:
    train_match = np.flatnonzero(bundle.train_indices == index)
    if train_match.size:
        position = int(train_match[0])
        return bundle.train_times[position], int(bundle.train_labels[position])
    validation_match = np.flatnonzero(bundle.validation_indices == index)
    if validation_match.size:
        position = int(validation_match[0])
        return bundle.validation_times[position], int(bundle.validation_labels[position])
    raise IndexError(f"original train sample {index} is unavailable")


def select_correct_unique(
    model: Any,
    times: np.ndarray,
    labels: np.ndarray,
    count: int,
    seed: int,
) -> list[dict[str, int]]:
    selected: list[dict[str, int]] = []
    order = np.random.default_rng(seed).permutation(len(times))
    for start in range(0, len(order), 128):
        indices = order[start:start + 128]
        results: list[LIFLayerForwardResult] = []
        predictions = np.asarray(lif_ttfs_forward_batch(
            model.weights, times[indices].astype(np.float64), tau_syn=model.tau,
            threshold=model.threshold, no_spike_time=model.no_spike_time,
            layer_results_return=results,
        ))
        outputs = np.sort(np.asarray(results[-1].times), axis=1)
        unique = outputs[:, 1] - outputs[:, 0] > 1e-9
        for index, prediction, is_unique in zip(indices, predictions, unique):
            if bool(is_unique) and int(prediction) == int(labels[index]):
                selected.append({
                    "sample_id": int(index), "label": int(labels[index]),
                    "prediction": int(prediction),
                })
                if len(selected) == count:
                    return selected
    raise RuntimeError(f"found only {len(selected)} correctly classified unique winners")


def temporal_concentration(times: np.ndarray) -> float:
    _, counts = np.unique(np.asarray(times), return_counts=True)
    return float(counts.max() / np.asarray(times).size)


def _methods_for_suite(suite: Suite) -> list[LIFMethod]:
    if suite in {Suite.WIDTH, Suite.BUDGET, Suite.ABLATION}:
        return list(VERIFY_METHOD_ORDER)
    if suite is Suite.KAPPA:
        return [LIFMethod.BNB_COUPLED]
    if suite is Suite.PER_SAMPLE:
        return [LIFMethod.BNB_COUPLED_CACHE]
    if suite in {Suite.CROSS_DATASET, Suite.SPARSITY}:
        return [LIFMethod.BNB_ORDERED, LIFMethod.BNB_COUPLED_CACHE]
    if suite is Suite.CLEB:
        return [LIFMethod.BCIBP_ROOT, LIFMethod.LIF_CLEB]
    return [LIFMethod.BNB_COUPLED_CACHE]


def _suite_rows(manifest: dict[str, Any], suite: Suite) -> list[dict[str, Any]]:
    suites = manifest["suites"]
    if suite in {Suite.WIDTH, Suite.BUDGET, Suite.ABLATION, Suite.KAPPA,
                 Suite.PER_SAMPLE, Suite.CLEB}:
        block = suites[suite]
        return [
            {"dataset": block["dataset"], "architecture": architecture,
             "delta": delta, "samples": manifest["global"]["samples"]}
            for architecture in block["architectures"] for delta in block["deltas"]
        ]
    if suite is Suite.CROSS_DATASET:
        return list(suites[Suite.CROSS_DATASET])
    if suite is Suite.SPARSITY:
        wanted = {("mnist", (500,), 2), ("nmnist", (100,), 1),
                  ("nmnist", (100,), 2), ("dvs_gesture", (100,), 1),
                  ("dvs_gesture", (100,), 2)}
        return [row for row in suites[Suite.CROSS_DATASET] if (
            row["dataset"], tuple(row["architecture"]), row["delta"]
        ) in wanted]
    if suite is Suite.SMOKE:
        return [{"dataset": "mnist", "architecture": [100], "delta": 1, "samples": 1}]
    raise ValueError(f"cannot construct suite {suite}")


def _paired_ids(path: Path | None, key: str) -> list[int]:
    if path is None:
        raise ValueError("paired protocol requires --paired-samples-json")
    payload = json.loads(path.read_text())
    if key not in payload:
        raise KeyError(f"paired sample file has no {key}")
    return [int(value) for value in payload[key]]


def _fixed_sample_ids(manifest: dict[str, Any], suite: Suite) -> list[int] | None:
    """Return fixed IDs only for suites represented by a mapping block."""
    suite_block = manifest["suites"].get(suite, {})
    if not isinstance(suite_block, dict):
        return None
    values = suite_block.get("sample_ids")
    return [int(value) for value in values] if values is not None else None


def _suite_values(manifest: dict[str, Any], suite: Suite, default: list[Any]) -> list[Any]:
    """Return a suite's sweep values when its manifest block is a mapping."""
    suite_block = manifest["suites"].get(suite, {})
    if not isinstance(suite_block, dict):
        return default
    return list(suite_block.get("values", default))


def build_jobs(
    manifest: dict[str, Any], suite: Suite, checkpoint_root: Path,
    checkpoint_map: dict[str, str], results_dir: Path,
    sample_protocol: SampleProtocol, paired_path: Path | None,
    timeout_override: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    global_cfg = manifest["global"]
    jobs: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    bundle_cache: dict[tuple[str, int], LIFDatasetBundle] = {}
    model_cache: dict[str, tuple[Path, Any]] = {}
    fixed = _fixed_sample_ids(manifest, suite)
    for spec in _suite_rows(manifest, suite):
        dataset = spec["dataset"]
        hidden = list(spec["architecture"])
        delta = int(spec["delta"])
        q = int(manifest["datasets"][dataset]["num_time_levels"])
        key = architecture_key(dataset, q, hidden)
        source = checkpoint_path(
            checkpoint_root, checkpoint_map, dataset, q, hidden,
            int(global_cfg["training_seed"]),
        )
        if not source.exists():
            coverage.append({"key": key, "status": "missing_checkpoint", "path": str(source)})
            continue
        if key not in model_cache:
            frozen, model = freeze_checkpoint(source, results_dir)
            if model.dataset not in {None, dataset} or model.num_time_levels not in {None, q}:
                raise RuntimeError(f"checkpoint metadata mismatch for {key}")
            expected_dims = (DATASETS[dataset].input_dim, *hidden,
                             DATASETS[dataset].num_classes)
            if model.dims != expected_dims:
                raise RuntimeError(
                    f"checkpoint architecture mismatch for {key}: "
                    f"expected {expected_dims}, got {model.dims}"
                )
            model_cache[key] = (frozen, model)
        frozen, model = model_cache[key]
        bundle_key = (dataset, q)
        if bundle_key not in bundle_cache:
            bundle_cache[bundle_key] = load_lif_dataset(
                dataset, num_time_levels=q, early=float(global_cfg["early"]),
                late=float(global_cfg["late"]),
                validation_fraction=float(manifest["training"]["validation_fraction"]),
                split_seed=int(manifest["training"]["split_seed"]),
            )
        bundle = bundle_cache[bundle_key]
        if model.dataset_hash is not None and model.dataset_hash != bundle.dataset_sha256:
            raise RuntimeError(f"dataset hash mismatch for {key}")
        if (suite is not Suite.SMOKE and model.split_hash is not None
                and model.split_hash != bundle.split_sha256):
            raise RuntimeError(f"train/validation/test split hash mismatch for {key}")
        if fixed:
            samples = []
            for index in fixed:
                values, label = _original_train_sample(bundle, int(index))
                samples.append(("train", int(index), label, values))
        else:
            count = int(spec.get("samples", global_cfg["samples"]))
            if sample_protocol is SampleProtocol.PAIRED:
                ids = _paired_ids(paired_path, key)[:count]
                samples = [("test", index, int(bundle.test_labels[index]),
                            bundle.test_times[index]) for index in ids]
            else:
                selected = select_correct_unique(
                    model, bundle.test_times, bundle.test_labels, count,
                    int(global_cfg["seed"]),
                )
                samples = [("test", row["sample_id"], row["label"],
                            bundle.test_times[row["sample_id"]]) for row in selected]
        kappas = _suite_values(manifest, suite, [global_cfg["kappa"]])
        for split, sample_id, label, values in samples:
            for method in _methods_for_suite(suite):
                for kappa in kappas:
                    job_id = (
                        f"{suite}:{key}:d{delta}:{split}:{sample_id}:{method}:k{kappa}:"
                        f"{sample_protocol}:{model.checkpoint_hash[:12]}"
                    )
                    jobs.append({
                        "job_id": job_id, "suite": suite, "dataset": dataset,
                        "split": split, "sample_id": sample_id, "label": label,
                        "architecture": hidden, "delta": delta, "method": method,
                        "kappa": int(kappa), "checkpoint": str(frozen),
                        "checkpoint_source": str(source),
                        "checkpoint_sha256": model.checkpoint_hash,
                        "checkpoint_epoch": model.checkpoint_epoch,
                        "checkpoint_test_accuracy": model.checkpoint_accuracy,
                        "dataset_sha256": bundle.dataset_sha256,
                        "split_sha256": bundle.split_sha256,
                        "checkpoint_dataset_sha256": model.dataset_hash,
                        "checkpoint_split_sha256": model.split_hash,
                        "dataset_hash_matches": model.dataset_hash in {
                            None, bundle.dataset_sha256
                        },
                        "split_hash_matches": model.split_hash in {
                            None, bundle.split_sha256
                        },
                        "num_time_levels": q, "deadline": model.no_spike_time,
                        "eta": (float(global_cfg["late"]) - float(global_cfg["early"])) / (q - 1),
                        "timeout_s": float(
                            timeout_override or global_cfg["timeout_s"]
                        ),
                        "sample_protocol": sample_protocol,
                        "temporal_concentration": temporal_concentration(values),
                        "input_times": np.asarray(values, dtype=np.float64),
                        "status": manifest["status"],
                    })
        coverage.append({"key": key, "status": "ready", "checkpoint": str(frozen),
                         "sha256": model.checkpoint_hash})
    return jobs, coverage


def run_job(job: dict[str, Any], args: ExperimentArgs) -> dict[str, Any]:
    model = load_lif_model_spec(job["checkpoint"])
    if model.checkpoint_hash != job["checkpoint_sha256"]:
        raise RuntimeError("immutable checkpoint hash changed")
    threat = LIFThreatSpec(
        int(job["delta"]), float(job["eta"]), model.input_min, model.input_max
    )
    method: LIFMethod = job["method"]
    if not isinstance(method, LIFMethod):
        raise TypeError("job method must be converted to LIFMethod")
    started = time.perf_counter()
    if method is LIFMethod.LIF_CLEB:
        cleb_result = lif_cleb(
            model, job["input_times"], threat, backend=args.backend,
            device=args.device, batch_size=args.exact_batch_size,
            numerical_tolerance=args.numerical_tolerance,
            timeout_s=job["timeout_s"],
        )
        result = cleb_result.to_dict()
        result["verdict"] = cleb_result.verdict
        result["root_proof"] = cleb_result.verdict is LIFVerdict.ROBUST
    elif method is LIFMethod.BCIBP_ROOT:
        layers: list[LIFLayerForwardResult] = []
        prediction = int(lif_ttfs_forward_batch(
            model.weights, job["input_times"], tau_syn=model.tau,
            threshold=model.threshold, no_spike_time=model.no_spike_time,
            layer_results_return=layers,
        ))
        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, lambda _signum, _frame: (
            _ for _ in ()
        ).throw(RootProofTimeout()))
        signal.setitimer(signal.ITIMER_REAL, float(job["timeout_s"]))
        try:
            certificate = lif_bcibp_bound_node(
                job["input_times"], model.weights, budget=threat.budget,
                shift_step=threat.shift_step, input_min=threat.input_min,
                input_max=threat.input_max, tau=model.tau,
                threshold=model.threshold, no_spike_time=model.no_spike_time,
                time_step=args.time_step, min_time_step=args.min_time_step,
                prediction=prediction, backend=args.backend, device=args.device,
                numerical_tolerance=args.numerical_tolerance,
            )
            result = {
                "verdict": LIFVerdict.ROBUST if certificate.robust else LIFVerdict.UNKNOWN,
                "baseline_prediction": prediction, "root_proof": certificate.robust,
                "elapsed_s": time.perf_counter() - started, "reason": certificate.reason,
            }
        except RootProofTimeout:
            result = {"verdict": LIFVerdict.TIMEOUT, "baseline_prediction": prediction,
                      "root_proof": False,
                      "elapsed_s": time.perf_counter() - started,
                      "reason": "per-sample root-proof timeout"}
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
    else:
        verified = verify_lif_ttfs(
            model, job["input_times"], threat,
            LIFVerifyConfig(
                method=method, bound_every=int(job["kappa"]),
                timeout_s=float(job["timeout_s"]), backend=args.backend,
                device=args.device, time_step=args.time_step,
                min_time_step=args.min_time_step,
                numerical_tolerance=args.numerical_tolerance,
                exact_batch_size=args.exact_batch_size,
            ),
        )
        result = verified.to_dict()
        result["verdict"] = verified.verdict
        result["root_proof"] = (
            verified.verdict is LIFVerdict.ROBUST and verified.stats.maximum_depth == 0
            and verified.stats.bound_prunes > 0
        )
    row = {key: value for key, value in job.items() if key != "input_times"}
    row["backend"] = args.backend
    row["device"] = args.device if args.backend is LIFBackend.TORCH else "cpu"
    row["result"] = result
    return row


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    payload = (json.dumps(row, separators=(",", ":"), default=str) + "\n").encode()
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(parse_result_row(json.loads(line)))
    return rows


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    os.replace(temporary, path)


def execution_environment(args: ExperimentArgs) -> dict[str, Any]:
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu_model = platform.processor() or "unknown"
    thread_variables = {
        name: os.environ.get(name)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    gpu = None
    if args.backend is LIFBackend.TORCH and args.device.startswith("cuda"):
        gpu = torch.cuda.get_device_name(torch.device(args.device))
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "thread_environment": thread_variables,
        "gpu": gpu,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = f"{row['dataset']}:h{'x'.join(map(str, row['architecture']))}:d{row['delta']}:{row['method']}"
        groups[key].append(row)
    output: dict[str, Any] = {}
    for key, values in groups.items():
        completed = [row for row in values if row["result"]["verdict"] is not LIFVerdict.SKIP]
        timings = np.asarray([
            float(row["result"].get("elapsed_s", np.nan)) for row in completed
        ])
        timings = timings[np.isfinite(timings)]
        verdicts = Counter(row["result"]["verdict"] for row in values)
        robust_times = [float(row["result"].get("elapsed_s", np.nan)) for row in completed
                        if row["result"]["verdict"] is LIFVerdict.ROBUST]
        nonrobust_times = [float(row["result"].get("elapsed_s", np.nan)) for row in completed
                           if row["result"]["verdict"] is LIFVerdict.NOT_ROBUST]
        output[key] = {
            "count": len(values), "verdicts": dict(verdicts),
            "solved_fraction": sum(verdicts[v] for v in (
                LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST)) / len(values),
            "runtime_mean": float(timings.mean()) if timings.size else None,
            "runtime_median": float(np.median(timings)) if timings.size else None,
            "runtime_iqr": (float(np.percentile(timings, 75) - np.percentile(timings, 25))
                            if timings.size else None),
            "robust_runtime_mean": float(np.nanmean(robust_times)) if robust_times else None,
            "nonrobust_runtime_mean": float(np.nanmean(nonrobust_times)) if nonrobust_times else None,
            "root_proof_rate": (sum(bool(row["result"].get("root_proof")) for row in completed)
                                / len(completed) if completed else None),
            "nodes": sum(int(row["result"].get("stats", {}).get("nodes", 0)) for row in completed),
            "bound_calls": sum(int(row["result"].get("stats", {}).get("bound_calls", 0)) for row in completed),
            "bound_prunes": sum(int(row["result"].get("stats", {}).get("bound_prunes", 0)) for row in completed),
            "cache_hits": sum(int(row["result"].get("stats", {}).get("bound_cache_hits", 0)) +
                              int(row["result"].get("stats", {}).get("state_cache_hits", 0))
                              for row in completed),
        }
    return output


def audit_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Check decisive method verdicts against any completed exact oracle."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["dataset"], tuple(row["architecture"]), row["delta"],
            row["split"], row["sample_id"], row.get("sample_protocol", SampleProtocol.LIF),
        )
        grouped[key].append(row)
    oracle_groups = 0
    oracle_conflicts = 0
    verdict_disagreements = 0
    false_robust = 0
    for values in grouped.values():
        oracle_verdicts = {
            row["result"]["verdict"]
            for row in values
            if row["method"] in {LIFMethod.EXHAUSTIVE, LIFMethod.LIF_CLEB}
            and row["result"]["verdict"] in {LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST}
            and row["result"].get("enumeration_complete", True)
        }
        if not oracle_verdicts:
            continue
        oracle_groups += 1
        if len(oracle_verdicts) != 1:
            oracle_conflicts += 1
            continue
        oracle = next(iter(oracle_verdicts))
        for row in values:
            verdict = row["result"]["verdict"]
            if verdict not in {LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST}:
                continue
            if verdict != oracle:
                verdict_disagreements += 1
            if verdict is LIFVerdict.ROBUST and oracle is LIFVerdict.NOT_ROBUST:
                false_robust += 1
    return {
        "rows": len(rows),
        "oracle_groups": oracle_groups,
        "oracle_conflicts": oracle_conflicts,
        "verdict_disagreements": verdict_disagreements,
        "false_robust": false_robust,
        "checkpoint_hash_mismatches": sum(
            not bool(row.get("dataset_hash_matches", False))
            or not bool(row.get("split_hash_matches", False))
            for row in rows
        ),
        "numerical_unknown": sum(
            row["result"]["verdict"] is LIFVerdict.NUMERICAL_UNKNOWN for row in rows
        ),
        "errors": sum(row["result"]["verdict"] is LIFVerdict.ERROR for row in rows),
    }


def execute(jobs: list[dict[str, Any]], rows: list[dict[str, Any]], path: Path,
            args: ExperimentArgs) -> None:
    complete = {row["job_id"] for row in rows}
    timeout_streak: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        group = (row["dataset"], tuple(row["architecture"]), row["delta"], row["method"])
        if row["result"]["verdict"] is LIFVerdict.TIMEOUT:
            timeout_streak[group] += 1
        elif row["result"]["verdict"] is not LIFVerdict.SKIP:
            timeout_streak[group] = 0
    for ordinal, job in enumerate(jobs, 1):
        if job["job_id"] in complete:
            continue
        group = (job["dataset"], tuple(job["architecture"]), job["delta"], job["method"])
        if timeout_streak[group] >= 2:
            row = {key: value for key, value in job.items() if key != "input_times"}
            row["backend"] = args.backend
            row["result"] = {"verdict": LIFVerdict.SKIP, "elapsed_s": 0.0,
                             "reason": "two consecutive per-sample timeouts"}
        else:
            try:
                row = run_job(job, args)
            except Exception as error:
                row = {key: value for key, value in job.items() if key != "input_times"}
                row["backend"] = args.backend
                row["result"] = {"verdict": LIFVerdict.ERROR, "elapsed_s": 0.0,
                                 "reason": "runner exception",
                                 "error": f"{type(error).__name__}: {error}"}
            if row["result"]["verdict"] is LIFVerdict.TIMEOUT:
                timeout_streak[group] += 1
            else:
                timeout_streak[group] = 0
        append_jsonl(path, row)
        rows.append(row)
        print(f"[{ordinal}/{len(jobs)}] {job['job_id']} {row['result']['verdict']}", flush=True)


def main() -> None:
    args = parse_args()
    if args.cpu_affinity:
        os.sched_setaffinity(0, set(args.cpu_affinity))
    elif args.backend is LIFBackend.NUMPY:
        allowed = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {min(allowed)})
    manifest = load_manifest(args.manifest)
    checkpoint_map = (
        json.loads(args.checkpoint_map.read_text()) if args.checkpoint_map else {}
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    suites = ([Suite.WIDTH, Suite.BUDGET, Suite.ABLATION, Suite.KAPPA,
               Suite.PER_SAMPLE, Suite.CROSS_DATASET, Suite.CLEB, Suite.SPARSITY]
              if args.suite is Suite.ALL
              else [args.suite])
    coverage: list[dict[str, Any]] = []
    if args.suite is Suite.MANIFEST:
        for dataset, value in manifest["datasets"].items():
            q = int(value["num_time_levels"])
            for hidden in value["architectures"]:
                path = checkpoint_path(args.checkpoint_root, checkpoint_map, dataset, q,
                                       hidden, int(manifest["global"]["training_seed"]))
                coverage.append({"key": architecture_key(dataset, q, hidden),
                                 "status": "ready" if path.exists() else "missing_checkpoint",
                                 "path": str(path)})
        atomic_json(args.results_dir / "coverage_manifest.json", {
            "status": manifest["status"], "excluded": manifest["excluded"],
            "coverage": coverage,
        })
        print(args.results_dir / "coverage_manifest.json")
        return
    for suite in suites:
        jobs, suite_coverage = build_jobs(
            manifest, suite, args.checkpoint_root, checkpoint_map, args.results_dir,
            args.sample_protocol, args.paired_samples_json, args.timeout,
        )
        coverage.extend(suite_coverage)
        path = args.results_dir / f"{suite}_{args.backend}_{args.sample_protocol}.jsonl"
        if args.force and path.exists():
            path.unlink()
        rows = read_rows(path)
        execute(jobs, rows, path, args)
        atomic_json(args.results_dir / f"{suite}_{args.backend}_{args.sample_protocol}_summary.json", {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": manifest["status"], "suite": suite,
            "backend": args.backend, "sample_protocol": args.sample_protocol,
            "environment": execution_environment(args),
            "groups": summarize(rows), "audit": audit_results(rows),
            "rows": len(rows),
        })
    atomic_json(args.results_dir / "coverage_manifest.json", {
        "status": manifest["status"], "excluded": manifest["excluded"],
        "coverage": coverage,
    })


if __name__ == "__main__":
    main()
