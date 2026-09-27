#!/usr/bin/env python3
"""Launch and select the validation-only LIF paper training matrix."""
from __future__ import annotations

import argparse
from enum import StrEnum
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


class TrainingMode(StrEnum):
    PLAN = "plan"
    SCREEN = "screen"
    EXTEND = "extend"
    FALLBACK = "fallback"
    FALLBACK_EXTEND = "fallback_extend"
    FINAL = "final"
    PAPER = "paper"


TRAINING_STAGES = (
    TrainingMode.SCREEN, TrainingMode.EXTEND, TrainingMode.FALLBACK,
    TrainingMode.FALLBACK_EXTEND, TrainingMode.FINAL,
)


class TrainingArgs(argparse.Namespace):
    mode: TrainingMode
    manifest: Path
    save_root: Path
    datasets: list[str] | None
    devices: list[str]
    max_parallel: int
    if_accuracy_json: Path | None
    dry_run: bool


def parse_args() -> TrainingArgs:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=TrainingMode, choices=list(TrainingMode),
                        default=TrainingMode.PLAN)
    parser.add_argument("--manifest", type=Path, default=root / "lif_paper_manifest.json")
    parser.add_argument("--save-root", type=Path, default=root / "models")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--if-accuracy-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(namespace=TrainingArgs())


def hp_name(lr: float, xi: float, noise: float) -> str:
    return f"lr{lr:g}_xi{xi:g}_noise{noise:g}".replace(".", "p")


def run_name(stage: TrainingMode, dataset: str, q: int, hidden: list[int],
             lr: float, xi: float, noise: float) -> str:
    architecture = "x".join(map(str, hidden))
    return f"lif_{stage.value}_{dataset}_q{q}_h{architecture}_{hp_name(lr, xi, noise)}"


def command(
    trainer: Path, save_root: Path, stage: TrainingMode, dataset: str, q: int,
    hidden: list[int], epochs: int, lr: float, xi: float, noise: float,
    manifest: dict[str, Any], device: str,
) -> list[str]:
    global_cfg = manifest["global"]
    training = manifest["training"]
    return [
        sys.executable, str(trainer), "--dataset", dataset,
        "--hidden", *map(str, hidden), "--epochs", str(epochs),
        "--lr", str(lr), "--xi", str(xi),
        "--input-noise-bins", str(noise), "--seed", str(global_cfg["training_seed"]),
        "--split-seed", str(training["split_seed"]),
        "--validation-fraction", str(training["validation_fraction"]),
        "--num-time-levels", str(q), "--deadline", str(global_cfg["deadline"]),
        "--early", str(global_cfg["early"]), "--late", str(global_cfg["late"]),
        "--tau-syn", str(global_cfg["tau_syn"]),
        "--threshold", str(global_cfg["threshold"]),
        "--save-root", str(save_root),
        "--run-name", run_name(stage, dataset, q, hidden, lr, xi, noise),
        "--device", device,
    ]


def score_result(path: Path) -> tuple[float, float, float]:
    result = json.loads(path.read_text())
    validation = result["validation"]
    return (
        float(validation["accuracy"]),
        -float(validation["output_all_silent_rate"]),
        -float(validation["loss"]),
    )


def setting_from_result(path: Path) -> tuple[float, float, float]:
    config = json.loads(path.read_text())["config"]
    return float(config["lr"]), float(config["xi"]), float(config["input_noise_bins"])


def result_path(save_root: Path, name: str) -> Path:
    return save_root / name / "result.json"


def screening_settings(training: dict[str, Any], fallback: bool = False):
    learning_rates = (training["fallback_learning_rates"] if fallback
                      else training["learning_rates"])
    xi = training["fallback_xi"] if fallback else training["xi"]
    return list(product(learning_rates, xi, training["input_noise_bins"]))


def top_settings(save_root: Path, dataset: str, q: int, hidden: list[int],
                 settings: list[tuple[float, float, float]], count: int,
                 stage: TrainingMode) -> list[tuple[float, float, float]]:
    ranked = []
    for lr, xi, noise in settings:
        path = result_path(save_root, run_name(stage, dataset, q, hidden, lr, xi, noise))
        if path.exists():
            ranked.append((score_result(path), (lr, xi, noise)))
    ranked.sort(reverse=True)
    if len(ranked) < count:
        raise RuntimeError(f"{dataset}: only {len(ranked)} completed {stage} runs")
    return [setting for _, setting in ranked[:count]]


def append_status(path: Path, row: dict[str, Any]) -> None:
    payload = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def launch(commands: list[list[str]], devices: list[str], maximum: int,
           status_path: Path, dry_run: bool) -> None:
    if maximum < 1:
        raise ValueError("--max-parallel must be positive")
    if dry_run:
        for value in commands:
            print(" ".join(value))
        return
    pending = list(commands)
    running: list[tuple[subprocess.Popen[Any], list[str], float, str]] = []
    while pending or running:
        while pending and len(running) < min(maximum, len(devices)):
            value = pending.pop(0)
            busy = {item[3] for item in running}
            device = next(candidate for candidate in devices if candidate not in busy)
            value[value.index("--device") + 1] = device
            started = time.time()
            process = subprocess.Popen(value)
            running.append((process, value, started, device))
            append_status(status_path, {"event": "start", "command": value,
                                        "started_at": started})
        time.sleep(1.0)
        survivors = []
        for process, value, started, device in running:
            returncode = process.poll()
            if returncode is None:
                survivors.append((process, value, started, device))
            else:
                append_status(status_path, {
                    "event": "finish", "command": value, "returncode": returncode,
                    "elapsed_s": time.time() - started,
                })
        running = survivors


def stage_commands(args: TrainingArgs, manifest: dict[str, Any],
                   stage: TrainingMode) -> list[list[str]]:
    if stage not in TRAINING_STAGES:
        raise ValueError(f"not a training stage: {stage}")
    trainer = Path(__file__).resolve().parent / "train_goltz_lif_ttfs.py"
    training = manifest["training"]
    selected_datasets = args.datasets or list(manifest["datasets"])
    commands: list[list[str]] = []
    for dataset in selected_datasets:
        dataset_cfg = manifest["datasets"][dataset]
        q = int(dataset_cfg["num_time_levels"])
        representative = list(dataset_cfg["representative_architecture"])
        if stage is TrainingMode.SCREEN:
            settings = screening_settings(training)
            epochs = int(training["screen_epochs"])
            architectures = [representative]
        elif stage is TrainingMode.EXTEND:
            settings = top_settings(
                args.save_root, dataset, q, representative,
                screening_settings(training), 2, TrainingMode.SCREEN,
            )
            epochs = int(training["final_epochs"])
            architectures = [representative]
        elif stage is TrainingMode.FALLBACK:
            if args.if_accuracy_json is None:
                continue
            reference = json.loads(args.if_accuracy_json.read_text())
            if dataset not in reference:
                continue
            initial = top_settings(
                args.save_root, dataset, q, representative,
                screening_settings(training), 2, TrainingMode.EXTEND,
            )
            best_path = max(
                (result_path(args.save_root, run_name(
                    TrainingMode.EXTEND, dataset, q, representative, *setting
                )) for setting in initial),
                key=score_result,
            )
            # Deciding whether to widen the hyperparameter search is itself a
            # model-selection decision.  It must therefore use validation,
            # never the held-out test metrics written after checkpoint
            # selection.
            lif_accuracy = float(
                json.loads(best_path.read_text())["validation"]["accuracy"]
            )
            if_accuracy = float(reference[dataset])
            if if_accuracy > 1.0:
                if_accuracy /= 100.0
            if if_accuracy - lif_accuracy < (
                float(training["allowed_if_accuracy_gap_percentage_points"]) / 100.0
            ):
                continue
            settings = screening_settings(training, fallback=True)
            epochs = int(training["screen_epochs"])
            architectures = [representative]
        elif stage is TrainingMode.FALLBACK_EXTEND:
            fallback = screening_settings(training, fallback=True)
            available = [setting for setting in fallback if result_path(
                args.save_root, run_name(TrainingMode.FALLBACK, dataset, q,
                                         representative, *setting)
            ).exists()]
            if len(available) < 2:
                continue
            settings = top_settings(
                args.save_root, dataset, q, representative, available, 2,
                TrainingMode.FALLBACK,
            )
            epochs = int(training["final_epochs"])
            architectures = [representative]
        elif stage is TrainingMode.FINAL:
            extended = top_settings(
                args.save_root, dataset, q, representative,
                screening_settings(training), 2, TrainingMode.EXTEND,
            )
            candidates = [
                (score_result(result_path(args.save_root, run_name(
                    TrainingMode.EXTEND, dataset, q, representative, *setting
                ))), setting)
                for setting in extended
            ]
            fallback = screening_settings(training, fallback=True)
            for setting in fallback:
                path = result_path(args.save_root, run_name(
                    TrainingMode.FALLBACK_EXTEND, dataset, q,
                    representative, *setting
                ))
                if path.exists():
                    candidates.append((score_result(path), setting))
            settings = [max(candidates)[1]]
            epochs = int(training["final_epochs"])
            architectures = [list(value) for value in dataset_cfg["architectures"]]
        else:
            raise ValueError(stage)
        for hidden in architectures:
            for lr, xi, noise in settings:
                name = run_name(stage, dataset, q, hidden, lr, xi, noise)
                if result_path(args.save_root, name).exists():
                    continue
                value = command(
                    trainer, args.save_root, stage, dataset, q, hidden, epochs,
                    lr, xi, noise, manifest, args.devices[0],
                )
                last_checkpoint = args.save_root / name / "last.pt"
                if last_checkpoint.exists():
                    value.extend(("--resume", str(last_checkpoint)))
                commands.append(value)
    return commands


def write_checkpoint_map(args: TrainingArgs, manifest: dict[str, Any]) -> Path:
    mapping: dict[str, str] = {}
    training = manifest["training"]
    selected_datasets = args.datasets or list(manifest["datasets"])
    for dataset in selected_datasets:
        cfg = manifest["datasets"][dataset]
        q = int(cfg["num_time_levels"])
        representative = list(cfg["representative_architecture"])
        extended = top_settings(
            args.save_root, dataset, q, representative,
            screening_settings(training), 2, TrainingMode.EXTEND,
        )
        candidates = [(score_result(result_path(args.save_root, run_name(
            TrainingMode.EXTEND, dataset, q, representative, *setting))), setting)
            for setting in extended]
        for setting in screening_settings(training, fallback=True):
            path = result_path(args.save_root, run_name(
              TrainingMode.FALLBACK_EXTEND, dataset, q, representative, *setting
            ))
            if path.exists():
                candidates.append((score_result(path), setting))
        setting = max(candidates)[1]
        for hidden in cfg["architectures"]:
            name = run_name(TrainingMode.FINAL, dataset, q, list(hidden), *setting)
            checkpoint = args.save_root / name / "best.pt"
            if checkpoint.exists():
                key = f"{dataset}:q{q}:h{'x'.join(map(str, hidden))}"
                mapping[key] = str(checkpoint.resolve())
    path = args.save_root / "lif_paper_checkpoint_map.json"
    path.write_text(json.dumps(mapping, indent=2) + "\n")
    return path


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.save_root.mkdir(parents=True, exist_ok=True)
    status_path = args.save_root / "lif_training_matrix.jsonl"
    stages = (list(TRAINING_STAGES) if args.mode is TrainingMode.PAPER
              else ([] if args.mode is TrainingMode.PLAN else [args.mode]))
    if args.mode is TrainingMode.PLAN:
        for stage in (TrainingMode.SCREEN,):
            launch(stage_commands(args, manifest, stage), args.devices,
                   args.max_parallel, status_path, True)
        return
    for stage in stages:
        commands = stage_commands(args, manifest, stage)
        print(f"stage={stage} pending={len(commands)}", flush=True)
        launch(commands, args.devices, args.max_parallel, status_path, args.dry_run)
        if args.dry_run:
            break
    if not args.dry_run and args.mode in {TrainingMode.FINAL, TrainingMode.PAPER}:
        print(write_checkpoint_map(args, manifest))


if __name__ == "__main__":
    main()
