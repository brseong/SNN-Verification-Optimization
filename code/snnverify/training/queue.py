#!/usr/bin/env python3
"""Resume-safe GPU 4--7 queue for the deep and convolution TTFS study.

Order is intentional: all MNIST depth-scaling jobs finish before either
CIFAR-10 convolution job starts.  This lets the deep-IF failure mode (if any)
be inspected independently and honors the experiment ordering in lat.md.
"""
from __future__ import annotations

from snnverify.paths import LIF_MODEL_ROOT, PROJECT_ROOT
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = PROJECT_ROOT
SAVE_ROOT = LIF_MODEL_ROOT
RESULT_ROOT = ROOT / "results" / "deep_conv_training"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", nargs="+", default=["cuda:4", "cuda:5", "cuda:6", "cuda:7"])
    parser.add_argument("--wait-pids", type=int, nargs="*", default=[])
    parser.add_argument(
        "--device-blocker", action="append", default=[], metavar="DEVICE=PID",
        help="Keep one device idle until the existing owner PID exits; repeatable",
    )
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    payload = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_for_existing(pids: list[int], seconds: float, status: Path) -> None:
    announced = False
    while True:
        alive = [pid for pid in pids if pid_alive(pid)]
        if not alive:
            return
        if not announced:
            append_jsonl(status, {"event": "waiting_for_existing_training",
                                  "pids": alive, "at": time.time()})
            announced = True
        time.sleep(seconds)


def parse_device_blockers(values: list[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        try:
            device, raw_pid = value.split("=", 1)
            result[device] = int(raw_pid)
        except (ValueError, TypeError) as error:
            raise ValueError(f"invalid --device-blocker {value!r}") from error
    return result


def result_path(run_name: str) -> Path:
    return SAVE_ROOT / run_name / "result.json"


def with_resume(command: list[str], run_name: str) -> list[str]:
    last = SAVE_ROOT / run_name / "last.pt"
    if last.exists() and not result_path(run_name).exists():
        return [*command, "--resume", str(last)]
    return command


def deep_jobs(python: str) -> list[tuple[str, list[str]]]:
    jobs: list[tuple[str, list[str]]] = []
    architectures = ([200, 200], [200, 200, 200], [200, 200, 200, 200, 200])
    for hidden in architectures:
        suffix = "x".join(map(str, hidden))
        lif_name = f"lif_deep_mnist_q16_h{suffix}_lr0p005_xi0p1_noise0p5"
        lif_command = [
            python, "-m", "snnverify.training.lif", "--dataset", "mnist",
            "--hidden", *map(str, hidden), "--epochs", "150", "--batch", "80",
            "--num-time-levels", "16", "--lr", "0.005", "--xi", "0.1",
            "--input-noise-bins", "0.5", "--split-seed", "42",
            "--validation-fraction", "0.1", "--deadline", "10.0",
            "--early", "0.15", "--late", "2.0", "--tau-syn", "1.0",
            "--threshold", "1.0", "--save-root", str(SAVE_ROOT),
            "--run-name", lif_name, "--device", "DEVICE",
        ]
        jobs.append((lif_name, with_resume(lif_command, lif_name)))
    return jobs


def conv_jobs(python: str) -> list[tuple[str, list[str]]]:
    jobs: list[tuple[str, list[str]]] = []
    # Dataset, dense hidden stack, and batch.  An empty stack is the MNIST
    # convolution-only control; the other two are the deep+conv conditions.
    settings = [
        ("mnist", [], 32),
        ("mnist", [200, 200], 24),
        ("cifar10", [512, 256], 12),
    ]
    for dataset, dense_hidden, batch in settings:
        dense_suffix = ("_d" + "x".join(map(str, dense_hidden))
                        if dense_hidden else "")
        stem = f"conv_{dataset}_q16_c16_k5s2{dense_suffix}"
        common = [
            "--dataset", dataset, "--out-channels", "16", "--kernel-size", "5",
            "--stride", "2", "--dense-hidden", *map(str, dense_hidden),
            "--num-time-levels", "16", "--split-seed", "42",
            "--validation-fraction", "0.1", "--save-root", str(SAVE_ROOT),
        ]
        lif_name = f"lif_{stem}"
        lif_command = [
            python, "-m", "snnverify.training.convolution", "--neuron", "lif", *common,
            "--epochs", "150", "--batch", str(batch), "--lr", "0.005",
            "--lr-output", "0.005", "--threshold", "1", "--xi", "0.2",
            "--input-noise-bins", "0.5", "--run-name", lif_name,
            "--device", "DEVICE",
        ]
        jobs.append((lif_name, with_resume(lif_command, lif_name)))
    return jobs


def run_stage(stage: str, jobs: list[tuple[str, list[str]]], devices: list[str],
              status: Path, dry_run: bool,
              blockers: dict[str, int] | None = None) -> None:
    pending = [(name, command) for name, command in jobs if not result_path(name).exists()]
    if dry_run:
        for name, command in pending:
            print(name, " ".join(command))
        return
    append_jsonl(status, {"event": "stage_start", "stage": stage,
                          "pending": [name for name, _ in pending], "at": time.time()})

    running: list[tuple[subprocess.Popen[Any], str, str, Any, float]] = []
    blockers = blockers or {}
    reported_blockers: set[tuple[str, int]] = set()
    while pending or running:
        busy = {device for _, _, device, _, _ in running}
        for device in devices:
            if not pending or device in busy:
                continue
            blocker = blockers.get(device)
            if blocker is not None and pid_alive(blocker):
                key = (device, blocker)
                if key not in reported_blockers:
                    append_jsonl(status, {"event": "device_wait",
                                          "stage": stage, "device": device,
                                          "blocker_pid": blocker,
                                          "at": time.time()})
                    reported_blockers.add(key)
                continue
            name, template = pending.pop(0)
            command = [device if value == "DEVICE" else value for value in template]
            log_path = RESULT_ROOT / "logs" / f"{name}.log"
            log_handle = log_path.open("ab", buffering=0)
            env = os.environ.copy()
            env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
            process = subprocess.Popen(command, cwd=ROOT, env=env,
                                       stdout=log_handle, stderr=subprocess.STDOUT)
            started = time.time()
            running.append((process, name, device, log_handle, started))
            append_jsonl(status, {"event": "job_start", "stage": stage,
                                  "name": name, "device": device,
                                  "pid": process.pid, "command": command,
                                  "at": started})
        time.sleep(5.0)
        survivors = []
        for process, name, device, log_handle, started in running:
            returncode = process.poll()
            if returncode is None:
                survivors.append((process, name, device, log_handle, started))
                continue
            log_handle.close()
            append_jsonl(status, {"event": "job_finish", "stage": stage,
                                  "name": name, "device": device,
                                  "returncode": returncode,
                                  "elapsed_s": time.time() - started,
                                  "result_exists": result_path(name).exists(),
                                  "at": time.time()})
        running = survivors
    append_jsonl(status, {"event": "stage_finish", "stage": stage,
                          "at": time.time()})


def main() -> None:
    args = parse_args()
    if any(device not in {"cuda:4", "cuda:5", "cuda:6", "cuda:7"}
           for device in args.devices):
        raise ValueError("this queue is restricted to cuda:4..cuda:7")
    status = RESULT_ROOT / "status.jsonl"
    blockers = parse_device_blockers(args.device_blocker)
    if any(device not in args.devices for device in blockers):
        raise ValueError("every --device-blocker device must be listed in --devices")
    if args.dry_run:
        run_stage("deep", deep_jobs(sys.executable), args.devices, status, True, blockers)
        run_stage("conv", conv_jobs(sys.executable), args.devices, status, True, blockers)
        return
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    lock_handle = (RESULT_ROOT / "queue.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise SystemExit("another deep/conv training queue is already running") from error
    append_jsonl(status, {"event": "queue_start", "pid": os.getpid(),
                          "wait_pids": args.wait_pids, "devices": args.devices,
                          "device_blockers": blockers,
                          "at": time.time()})
    wait_for_existing(args.wait_pids, args.poll_seconds, status)
    python = sys.executable
    run_stage("deep", deep_jobs(python), args.devices, status, args.dry_run,
              blockers)
    if not args.dry_run:
        deep_failures = [name for name, _ in deep_jobs(python)
                         if not result_path(name).exists()]
        append_jsonl(status, {"event": "deep_gate", "failures": deep_failures,
                              "at": time.time()})
        # Training failure is itself a result for the S4NN extension; conv is
        # still allowed once every deep process has terminated.
    run_stage("conv", conv_jobs(python), args.devices, status, args.dry_run,
              blockers)
    append_jsonl(status, {"event": "queue_finish", "at": time.time()})


if __name__ == "__main__":
    main()
