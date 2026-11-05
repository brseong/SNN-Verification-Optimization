"""Exercise the public commands after source relocation, from an unrelated cwd."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from snnverify.__main__ import Command
from snnverify.experiments.if_cross_dataset import EventBenchmark, SPECS, IFVerdict, parse_log
from snnverify.paths import (DATA_ROOT, ETTFS_MODEL_ROOT, IF_MODEL_ROOT, LIF_MANIFEST,
                             LIF_MODEL_ROOT, MODEL_ROOT, PROJECT_ROOT, model_root_for)
from snnverify.training.queue import RESULT_ROOT, conv_jobs, deep_jobs


def run_command(directory: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(PROJECT_ROOT / "code"),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    })
    return subprocess.run(
        [sys.executable, "-m", "snnverify", *arguments], cwd=directory,
        env=env, capture_output=True, text=True, timeout=30,
    )


@pytest.mark.parametrize("command", list(Command))
def test_public_command_help_never_launches_a_job(tmp_path: Path, command: Command) -> None:
    result = run_command(tmp_path, command.value, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("benchmark", list(EventBenchmark))
def test_event_presets_route_to_same_verifier(tmp_path: Path, benchmark: EventBenchmark) -> None:
    result = run_command(tmp_path, "legacy-if-cross", "--dataset", benchmark.value, "--dry-run")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    spec = SPECS[benchmark]
    assert payload["dataset"] == spec.dataset
    assert payload["hidden"] == spec.hidden
    assert payload["seed"] == 42
    assert payload["timeout_s"] == 300
    assert payload["command"][1:3] == ["-m", "snnverify.experiments.if_verify"]
    assert not list(tmp_path.iterdir())


def test_training_queue_emits_importable_modules_without_starting_training(tmp_path: Path) -> None:
    ledger = RESULT_ROOT / "status.jsonl"
    before = ledger.read_bytes() if ledger.exists() else None
    result = run_command(tmp_path, "train-queue", "--dry-run")
    assert result.returncode == 0, result.stderr
    after = ledger.read_bytes() if ledger.exists() else None
    assert before == after
    commands = [command for _, command in [*deep_jobs(sys.executable), *conv_jobs(sys.executable)]]
    assert {command[2] for command in commands} == {
        "snnverify.training.lif", "snnverify.training.convolution",
    }
    assert all(command[1] == "-m" for command in commands)
    assert not list(tmp_path.iterdir())


def test_ettfs_suite_distributes_each_recipe_once_across_devices(tmp_path: Path) -> None:
    result = run_command(tmp_path, "ettfs-suite", "--group", "matched", "--dry-run",
                         "--devices", "cuda:5", "cuda:6", "cuda:4")
    assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(commands) == len({row["recipe"] for row in commands}) == 6
    counts = {device: 0 for device in ("cuda:5", "cuda:6", "cuda:4")}
    for row in commands:
        train, verify = row["train"], row["verify"]
        device = train[train.index("--device") + 1]
        assert verify[verify.index("--device") + 1] == device
        counts[device] += 1
    assert set(counts.values()) == {2}
    assert not list(tmp_path.iterdir())


def test_shared_log_parser_preserves_nonrobust_verdict_and_counters(tmp_path: Path) -> None:
    log = tmp_path / "sample.log"
    log.write_text(
        "Not robust for sample 5 and delta=2\nChecking done in time 1.25\n"
        "State cache: 20 checks, 4 hits\nFiltered pixels: 100 -> 90\nIBP: 6 calls, 2 prunes\n"
    )
    parsed = parse_log(log)
    assert parsed["verdict"] is IFVerdict.NOT_ROBUST
    assert parsed["solver_time"] == 1.25
    assert parsed["state_checks"] == 20
    assert parsed["state_hits"] == 4
    assert parsed["pixels_before"] == 100
    assert parsed["pixels_after"] == 90
    assert parsed["ibp_calls"] == 6
    assert parsed["ibp_prunes"] == 2


def test_repository_paths_do_not_follow_executable_location() -> None:
    assert DATA_ROOT == PROJECT_ROOT / "data"
    assert MODEL_ROOT == PROJECT_ROOT / "models"
    assert model_root_for("lif_conv_mnist_q16_c16_k5s2") == LIF_MODEL_ROOT
    assert model_root_for("pilot_ettfs_fmnist_q256_compile") == ETTFS_MODEL_ROOT
    assert model_root_for("5_784_10_10") == IF_MODEL_ROOT
    assert not (PROJECT_ROOT / "code" / "data").exists()
    assert not (PROJECT_ROOT / "code" / "models").exists()
    assert LIF_MANIFEST.is_file()
    assert not list((PROJECT_ROOT / "code").glob("*.py"))
