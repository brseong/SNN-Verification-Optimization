"""Audit ETTFS suite coverage without counting obsolete or duplicated verdicts."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math

import torch
from pathlib import Path

from snnverify.models.ettfs import INFERENCE_CONTRACT, InferenceMode, Op
from snnverify.paths import ETTFS_MODEL_ROOT, PROJECT_ROOT
from snnverify.training.ettfs_suite import Group, recipes
from snnverify.verification.protocol import LIFMethod, LIFVerdict


def mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("expected a JSON object with string keys")
    return {key: item for key, item in value.items()}


def integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("expected an integer")
    return value


def string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a string")
    return value


def sequence(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return list(value)


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Coverage:
    model: str
    trained: bool
    checkpoint_sha256: str | None
    verification_complete: bool
    expected_rows: int
    current_rows: int
    obsolete_rows: int
    verdicts: dict[str, int]
    verdicts_by_mode_budget: dict[str, dict[str, int]]
    prunes: int
    pruning_by_mode_budget: dict[str, dict[str, int]]
    original_prediction_disagreements: int
    fusion_audits: dict[str, dict[str, int | float]]
    test_accuracy: dict[str, object]
    errors: tuple[str, ...]


def audit_model(directory: Path, name: str, expected_epochs: int) -> Coverage:
    errors: list[str] = []
    training_path = directory / "summary.json"
    training = mapping(json.loads(training_path.read_text())) if training_path.exists() else {}
    trained = training.get("completed") is True
    if trained and integer(mapping(training["training_args"])["epochs"]) != expected_epochs:
        errors.append("training epoch target differs from recipe")
        trained = False
    checkpoint = directory / "best.pt"
    checkpoint_hash = digest_file(checkpoint) if trained and checkpoint.exists() else None
    if trained and checkpoint_hash is None:
        errors.append("completed training has no checkpoint")
        trained = False
    summary_path = directory / "verification" / "summary.json"
    summary = mapping(json.loads(summary_path.read_text())) if summary_path.exists() else {}
    rows_path = directory / "verification" / "results.jsonl"
    current: dict[tuple[InferenceMode, int, int, LIFMethod], dict[str, object]] = {}
    obsolete = 0
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            if not line.strip():
                continue
            row = mapping(json.loads(line))
            if row.get("checkpoint_sha256") != checkpoint_hash or row.get("inference_contract") != INFERENCE_CONTRACT or not row.get("input_sha256"):
                obsolete += 1
                continue
            key = (InferenceMode(string(row["mode"])), integer(row["sample_id"]), integer(row["delta"]), LIFMethod(string(row["method"])))
            current[key] = row
    expected: set[tuple[InferenceMode, int, int, LIFMethod]] = set()
    disagreements = 0
    fusion_audits: dict[str, dict[str, int | float]] = {}
    if summary.get("checkpoint_sha256") == checkpoint_hash and summary.get("inference_contract") == INFERENCE_CONTRACT:
        audits = mapping(summary["audits"])
        count = integer(summary["requested_samples"])
        deltas = [integer(value) for value in sequence(summary["requested_deltas"])]
        methods = [LIFMethod(string(value)) for value in sequence(summary["requested_methods"])]
        if count != 10 or set(deltas) != {1, 2} or methods != [LIFMethod.BNB_COUPLED]:
            errors.append("verification does not cover ten samples, budgets 1/2 and BC-IBP BnB")
        for mode_name, raw_audit in audits.items():
            mode = InferenceMode(mode_name)
            audit = mapping(raw_audit)
            ids = [integer(value) for value in sequence(audit["selected_test_ids"])]
            if len(set(ids)) != count:
                errors.append(f"{mode.value}: insufficient unique selected samples")
            disagreements += integer(audit["prediction_disagreements"])
            if not {"samples_checked", "score_disagreements", "maximum_score_difference"} <= audit.keys():
                errors.append(f"{mode.value}: full output-score fusion audit is missing")
            else:
                checked = integer(audit["samples_checked"])
                score_disagreements = integer(audit["score_disagreements"])
                difference = audit["maximum_score_difference"]
                if not isinstance(difference, (int, float)) or isinstance(difference, bool) or not math.isfinite(difference) or difference < 0:
                    errors.append(f"{mode.value}: invalid fusion score difference")
                else:
                    fusion_audits[mode.value] = {"samples_checked": checked,
                        "prediction_disagreements": integer(audit["prediction_disagreements"]),
                        "score_disagreements": score_disagreements, "maximum_score_difference": float(difference)}
                    if checked < 100 or not 0 <= integer(audit["prediction_disagreements"]) <= score_disagreements <= checked or (score_disagreements == 0) != (difference == 0):
                        errors.append(f"{mode.value}: insufficient or inconsistent fusion score audit")
            expected.update((mode, sample, delta, method) for sample in ids for delta in deltas for method in methods)
        if set(audits) != {mode.value for mode in InferenceMode}:
            errors.append("both inference modes were not evaluated")
    else:
        errors.append("current verification summary is missing")
    if disagreements:
        errors.append("original and fused predictions disagree in the fusion audit")
    if expected:
        for mode in InferenceMode:
            path = directory / "verification" / f"fused_{mode.value}.pt"
            if not path.exists():
                errors.append(f"{mode.value}: fused weights/bias artifact is missing")
                continue
            try:
                fused = mapping(torch.load(path, map_location="cpu", weights_only=True))
                if fused.get("inference_contract") != INFERENCE_CONTRACT or fused.get("source_checkpoint_sha256") != checkpoint_hash or fused.get("mode") != mode.value:
                    errors.append(f"{mode.value}: fused artifact provenance differs")
                for raw_operation in sequence(fused["operations"]):
                    operation = mapping(raw_operation)
                    kind = Op(string(operation["kind"]))
                    if kind in {Op.LINEAR, Op.CONV}:
                        weight, bias = operation["weight"], operation["bias"]
                        if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
                            raise ValueError("affine tensors missing")
                        if weight.dtype != torch.float64 or bias.dtype != torch.float64 or not bool(torch.isfinite(weight).all() and torch.isfinite(bias).all()):
                            raise ValueError("fused affine tensors must be finite float64 values")
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                errors.append(f"{mode.value}: invalid fused artifact: {error}")
    relevant = {key: row for key, row in current.items() if key in expected}
    verdicts: Counter[str] = Counter()
    grouped: dict[str, Counter[str]] = {}
    prunes = 0
    pruning: dict[str, Counter[str]] = {}
    for (mode, _, delta, _), row in relevant.items():
        result = mapping(row["result"])
        verdict = LIFVerdict(string(result["verdict"]))
        verdicts[verdict.value] += 1
        group = f"{mode.value}:delta{delta}"
        grouped.setdefault(group, Counter())[verdict.value] += 1
        prunes += integer(result["prunes"])
        stats = pruning.setdefault(group, Counter())
        stats["bound_calls"] += integer(result.get("bound_calls", 0))
        stats["prunes"] += integer(result["prunes"])
        stats["exact_forwards"] += integer(result.get("exact_forwards", 0))
        # Rows written before detailed pruning statistics lack these fields.
        if "nodes" in result:
            stats["rows_with_detail"] += 1
            stats["nodes"] += integer(result["nodes"])
            stats["root_certified"] += int(result["root_certified"] is True)
        if verdict is LIFVerdict.ROBUST and result.get("completed") is not True:
            errors.append(f"{group}: robust verdict lacks certificate/exhaustion completion")
        if verdict is LIFVerdict.NOT_ROBUST:
            witness = sequence(result["witness"])
            if not witness or sum(integer(mapping(move)["cost"]) for move in witness) > delta or result["witness_prediction"] == result["prediction"]:
                errors.append(f"{group}: invalid adversarial witness metadata")
        if verdict in {LIFVerdict.ERROR, LIFVerdict.NUMERICAL_UNKNOWN}:
            errors.append(f"{group}: {verdict.value}")
    complete = trained and bool(expected) and expected <= current.keys() and not errors
    return Coverage(name, trained, checkpoint_hash, complete, len(expected), len(relevant), obsolete,
                    dict(verdicts), {key: dict(value) for key, value in grouped.items()}, prunes,
                    {key: dict(value) for key, value in pruning.items()},
                    disagreements, fusion_audits, mapping(summary.get("test_accuracy", {})), tuple(errors))


def write_report(group: Group, output: Path | None = None, model_root: Path = ETTFS_MODEL_ROOT) -> Path:
    destination = output or PROJECT_ROOT / "results" / f"ettfs_{group.value}_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [audit_model(model_root / recipe.name, recipe.name, recipe.epochs) for recipe in recipes(group)]
    payload = {"inference_contract": INFERENCE_CONTRACT, "models": len(rows),
               "trained": sum(row.trained for row in rows), "verified": sum(row.verification_complete for row in rows),
               "complete": all(row.verification_complete for row in rows), "numerical_certificates_provisional": True,
               "coverage": [asdict(row) for row in rows]}
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(destination)
    with destination.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "trained", "verification_complete", "mode", "delta", "robust", "not_robust", "timeout", "numerical_unknown", "test_accuracy", "bound_calls", "prunes", "exact_forwards"])
        for row in rows:
            for mode in InferenceMode:
                for delta in (1, 2):
                    counts = row.verdicts_by_mode_budget.get(f"{mode.value}:delta{delta}", {})
                    writer.writerow([row.model, row.trained, row.verification_complete, mode.value, delta,
                                     *(counts.get(verdict.value, 0) for verdict in (LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST, LIFVerdict.TIMEOUT, LIFVerdict.NUMERICAL_UNKNOWN)),
                                     row.test_accuracy.get(mode.value),
                                     *(row.pruning_by_mode_budget.get(f"{mode.value}:delta{delta}", {}).get(key, 0) for key in ("bound_calls", "prunes", "exact_forwards"))])
    return destination
