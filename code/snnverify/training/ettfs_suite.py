"""Train the existing paper architectures with ETTFS, then verify each model."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path
import subprocess
import sys

from snnverify.models.ettfs import Architecture
from snnverify.paths import ETTFS_MODEL_ROOT, LOG_ROOT
from snnverify.training.ettfs import DatasetName


class Group(StrEnum):
    MLP = "mlp"
    SCNN6 = "scnn6"
    CONVSMALL = "convsmall"
    MATCHED = "matched"
    ALL = "all"


@dataclass(frozen=True)
class Recipe:
    dataset: DatasetName
    hidden: tuple[int, ...]
    steps: int
    epochs: int = 100
    architecture: Architecture = Architecture.MLP
    channels: int = 16

    @property
    def name(self) -> str:
        suffix = f"_h{'x'.join(map(str, self.hidden))}" if self.architecture is not Architecture.SCNN6 else ""
        if self.architecture is Architecture.CONVSMALL:
            suffix = f"_c{self.channels}" + suffix
        return f"ettfs_{self.dataset.value}_{self.architecture.value}_q{self.steps}{suffix}"

    def training_command(self, device: str) -> list[str]:
        command = [sys.executable, "-m", "snnverify.training.ettfs", "--dataset", self.dataset.value,
                   "--architecture", self.architecture.value, "--steps", str(self.steps),
                   "--epochs", str(self.epochs), "--device", device, "--output", str(ETTFS_MODEL_ROOT / self.name)]
        if self.architecture is Architecture.SCNN6:
            command.extend(["--channels", "256", "--batch", "64", "--optimizer", "sgd", "--lr", "0.1", "--warmup", "5", "--loss", "ce", "--amp", "--compile-neurons", "--workers", "4"])
        else:
            command.extend(["--hidden", *map(str, self.hidden)])
            if self.architecture is Architecture.CONVSMALL:
                command.extend(["--channels", str(self.channels)])
            if self.steps >= 16:
                command.append("--compile-neurons")
        if (ETTFS_MODEL_ROOT / self.name / "last.pt").exists():
            command.append("--resume")
        return command


def recipes(group: Group) -> tuple[Recipe, ...]:
    mlp = tuple(Recipe(DatasetName.MNIST, hidden, 5) for hidden in ((200,), (100,), (300,), (500,), (100, 100), (200, 200), (200, 200, 200), (200, 200, 200, 200, 200))) + (
        Recipe(DatasetName.FMNIST, (512,), 8), Recipe(DatasetName.FMNIST, (1024,), 8),
        Recipe(DatasetName.CIFAR10, (512,), 5), Recipe(DatasetName.NMNIST, (100,), 5),
        Recipe(DatasetName.DVS_GESTURE, (100,), 5), Recipe(DatasetName.DVS_GESTURE, (500,), 5),
        Recipe(DatasetName.CIFAR10_DVS, (100,), 5),
    )
    scnn = (Recipe(DatasetName.CIFAR10, (), 8, 200, Architecture.SCNN6),)
    matched = tuple(Recipe(DatasetName.MNIST, hidden, 16) for hidden in (
        (200, 200), (200, 200, 200), (200, 200, 200, 200, 200))) + (
        Recipe(DatasetName.FMNIST, (512,), 256), Recipe(DatasetName.FMNIST, (1024,), 256),
        Recipe(DatasetName.CIFAR10, (512,), 256),
    )
    convsmall = (Recipe(DatasetName.MNIST, (100,), 5, architecture=Architecture.CONVSMALL),
                 Recipe(DatasetName.FMNIST, (100,), 8, architecture=Architecture.CONVSMALL))
    if group is Group.CONVSMALL:
        return convsmall
    if group is Group.MATCHED:
        return matched
    if group is Group.MLP:
        return mlp
    if group is Group.SCNN6:
        return scnn
    return (*mlp, *matched, *scnn, *convsmall)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", type=Group, choices=list(Group), default=Group.ALL)
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--devices", nargs="+", help="Distribute independent recipes across these devices")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--deltas", type=int, nargs="+", default=[1, 2])
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--parallel", type=int, default=1, help="Independent recipes per GPU; separate model/result directories")
    p.add_argument("--report-only", action="store_true", help="Audit saved suite coverage and write JSON/CSV without starting jobs")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.report_only:
        from snnverify.experiments.ettfs_results import write_report
        print(write_report(args.group), flush=True)
        return
    log_root = LOG_ROOT / "ettfs"
    if not args.dry_run:
        log_root.mkdir(parents=True, exist_ok=True)
    if args.parallel < 1:
        raise ValueError("parallel recipe count must be positive")

    devices: list[str] = args.devices or [args.device]
    if len(set(devices)) != len(devices):
        raise ValueError("devices must be unique")

    def execute_recipe(recipe: Recipe, device: str) -> str | None:
        directory = ETTFS_MODEL_ROOT / recipe.name
        train_cmd = recipe.training_command(device)
        verify_cmd = [sys.executable, "-m", "snnverify.experiments.ettfs", "--checkpoint", str(directory / "best.pt"),
                      "--samples", str(args.samples), "--deltas", *map(str, args.deltas),
                      "--timeout", str(args.timeout), "--device", device]
        if recipe.architecture is Architecture.SCNN6:
            verify_cmd.extend(["--batch", "16"])
        print(json.dumps({"recipe": recipe.name, "train": train_cmd, "verify": verify_cmd}), flush=True)
        if args.dry_run:
            return None
        if not args.verify_only and not (directory / "summary.json").exists():
            with (log_root / (recipe.name + "_train.log")).open("a") as log:
                process = subprocess.run(train_cmd, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                print(json.dumps({"recipe": recipe.name, "stage": "train", "exit_code": process.returncode}), flush=True)
                return recipe.name + ":train"
        if not (directory / "best.pt").exists():
            return recipe.name + ":missing_checkpoint"
        with (log_root / (recipe.name + "_verify.log")).open("a") as log:
            process = subprocess.run(verify_cmd, stdout=log, stderr=subprocess.STDOUT)
        print(json.dumps({"recipe": recipe.name, "stage": "verify", "exit_code": process.returncode}), flush=True)
        return recipe.name + ":verify" if process.returncode else None

    # Each lane keeps its assigned device for its entire sequential workload.
    # A faster lane cannot accidentally start a second recipe on another lane's GPU.
    lane_devices = [device for device in devices for _ in range(args.parallel)]
    lanes: list[list[Recipe]] = [[] for _ in lane_devices]
    for index, recipe in enumerate(recipes(args.group)):
        lanes[index % len(lanes)].append(recipe)

    def execute_lane(lane: list[Recipe], device: str) -> list[str]:
        failures: list[str] = []
        for recipe in lane:
            failure = execute_recipe(recipe, device)
            if failure is not None:
                failures.append(failure)
        return failures

    with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
        pending = [executor.submit(execute_lane, lane, device) for lane, device in zip(lanes, lane_devices)]
        failures = [failure for future in pending for failure in future.result()]
    if not args.dry_run:
        from snnverify.experiments.ettfs_results import write_report
        print(write_report(args.group), flush=True)
    if failures:
        raise RuntimeError(f"suite failed: {failures}")


if __name__ == "__main__":
    from snnverify.training.ettfs_suite import main as canonical_main
    canonical_main()
