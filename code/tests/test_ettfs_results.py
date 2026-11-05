"""A suite audit must reject stale proof rows and missing fused artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from snnverify.experiments.ettfs_results import audit_model, digest_file
from snnverify.models.ettfs import ETTFSConfig, ETTFSNetwork, INFERENCE_CONTRACT, InferenceMode


def completed_fixture(directory: Path) -> None:
    directory.mkdir()
    config = ETTFSConfig((2,), hidden=(3,), classes=2, steps=3)
    model = ETTFSNetwork(config).eval()
    torch.save({"state_dict": model.state_dict()}, directory / "best.pt")
    checkpoint_hash = digest_file(directory / "best.pt")
    (directory / "summary.json").write_text(json.dumps({"completed": True, "training_args": {"epochs": 100}}))
    verification = directory / "verification"
    verification.mkdir()
    rows: list[dict[str, object]] = []
    for mode in InferenceMode:
        export = model.export(mode)
        torch.save({"inference_contract": INFERENCE_CONTRACT, "source_checkpoint_sha256": checkpoint_hash,
                    "mode": mode.value, "operations": [{"kind": operation.kind.value,
                        "weight": None if operation.weight is None else torch.from_numpy(operation.weight),
                        "bias": None if operation.bias is None else torch.from_numpy(operation.bias)} for operation in export.operations]},
                   verification / f"fused_{mode.value}.pt")
        for sample in range(10):
            for delta in (1, 2):
                rows.append({"checkpoint_sha256": checkpoint_hash, "inference_contract": INFERENCE_CONTRACT,
                             "input_sha256": hashlib.sha256(str(sample).encode()).hexdigest(),
                             "mode": mode.value, "sample_id": sample, "delta": delta, "method": "bnb_coupled",
                             "result": {"verdict": "robust", "prunes": 1, "completed": True}})
    # A second copy is a repeated observation, not a second sample.
    rows.append(rows[0].copy())
    obsolete = rows[0].copy()
    obsolete["checkpoint_sha256"] = "old-checkpoint"
    obsolete["result"] = {"verdict": "not_robust", "prunes": 0, "completed": False}
    rows.append(obsolete)
    (verification / "results.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    (verification / "summary.json").write_text(json.dumps({"checkpoint_sha256": checkpoint_hash,
        "inference_contract": INFERENCE_CONTRACT, "requested_samples": 10, "requested_deltas": [1, 2],
        "requested_methods": ["bnb_coupled"], "test_accuracy": {"reference": 0.9, "paper": 0.9},
        "audits": {mode.value: {"selected_test_ids": list(range(10)), "samples_checked": 100,
            "prediction_disagreements": 0, "score_disagreements": 0,
            "maximum_score_difference": 0.0} for mode in InferenceMode}}))


def test_coverage_deduplicates_and_rejects_stale_checkpoint_proofs(tmp_path: Path) -> None:
    directory = tmp_path / "model"
    completed_fixture(directory)
    result = audit_model(directory, "toy", 100)
    assert result.verification_complete
    assert result.current_rows == result.expected_rows == 40
    assert result.obsolete_rows == 1
    assert result.verdicts == {"robust": 40}
    assert result.prunes == 40
    assert result.fusion_audits["reference"]["samples_checked"] == 100
    # Replacing the trained model invalidates every proof from the former one.
    torch.save({"different_state_dict": True}, directory / "best.pt")
    changed = audit_model(directory, "toy", 100)
    assert not changed.verification_complete
    assert changed.current_rows == 0


def test_coverage_requires_both_fused_weight_bias_artifacts(tmp_path: Path) -> None:
    directory = tmp_path / "model"
    completed_fixture(directory)
    (directory / "verification" / "fused_paper.pt").unlink()
    result = audit_model(directory, "toy", 100)
    assert not result.verification_complete
    assert any("fused weights/bias artifact is missing" in error for error in result.errors)


def test_coverage_requires_a_full_output_score_fusion_audit(tmp_path: Path) -> None:
    directory = tmp_path / "model"
    completed_fixture(directory)
    path = directory / "verification" / "summary.json"
    summary = json.loads(path.read_text())
    del summary["audits"]["paper"]["score_disagreements"]
    path.write_text(json.dumps(summary))
    result = audit_model(directory, "toy", 100)
    assert not result.verification_complete
    assert any("full output-score fusion audit is missing" in error for error in result.errors)
