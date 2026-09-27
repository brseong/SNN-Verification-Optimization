"""Build a validation-only checkpoint map from completed LIF training runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
                        default=root / "lif_paper_manifest.json")
    parser.add_argument("--checkpoint-root", type=Path,
                        default=root / "models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path)
    return parser.parse_args()


def architecture_key(dataset: str, q: int, hidden: list[int]) -> str:
    return f"{dataset}:q{q}:h{'x'.join(map(str, hidden))}"


def score(result: dict[str, Any]) -> tuple[float, float, float]:
    validation = result["validation"]
    return (
        float(validation["accuracy"]),
        -float(validation["output_all_silent_rate"]),
        -float(validation["loss"]),
    )


def stage(name: str) -> str | None:
    for value in ("fallback_extend", "extend", "final"):
        if name.startswith(f"lif_{value}_"):
            return value
    return None


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def discover(manifest: dict[str, Any], checkpoint_root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result_path in checkpoint_root.glob("lif_*/result.json"):
        run_stage = stage(result_path.parent.name)
        if run_stage is None:
            continue
        try:
            result = json.loads(result_path.read_text())
            config = result["config"]
            dataset = str(config["dataset"])
            hidden = [int(value) for value in config["hidden"]]
            q = int(config["num_time_levels"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if dataset not in manifest["datasets"]:
            continue
        checkpoint = result_path.parent / "best.pt"
        if not checkpoint.exists():
            continue
        key = architecture_key(dataset, q, hidden)
        candidates[key].append({
            "stage": run_stage,
            "dataset": dataset,
            "hidden": hidden,
            "q": q,
            "result": result,
            "result_path": result_path,
            "checkpoint": checkpoint,
        })

    mapping: dict[str, str] = {}
    selections: dict[str, Any] = {}
    for key, values in sorted(candidates.items()):
        dataset = values[0]["dataset"]
        hidden = values[0]["hidden"]
        representative = [int(value) for value in
                          manifest["datasets"][dataset]["representative_architecture"]]
        final = [value for value in values if value["stage"] == "final"]
        if final:
            eligible = final
            reason = "completed final-architecture training"
        else:
            extended = [value for value in values
                        if value["stage"] in {"extend", "fallback_extend"}]
            if hidden != representative or len(extended) < 2:
                continue
            eligible = extended
            reason = "best of at least two completed 150-epoch representative candidates"
        selected = max(eligible, key=lambda value: score(value["result"]))
        checkpoint = selected["checkpoint"].resolve()
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        result = selected["result"]
        mapping[key] = str(checkpoint)
        selections[key] = {
            "reason": reason,
            "stage": selected["stage"],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest,
            "best_epoch": result["best_epoch"],
            "validation": result["validation"],
            "test_report_only": result["test"],
            "test_used_for_selection": False,
            "eligible_candidates": len(eligible),
        }
    return mapping, {
        "status": manifest["status"],
        "selection_protocol": "validation_accuracy_then_output_silence_then_loss",
        "test_used_for_selection": False,
        "selections": selections,
    }


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    mapping, selections = discover(manifest, args.checkpoint_root)
    atomic_json(args.output, mapping)
    selection_output = args.selection_output or args.output.with_name(
        args.output.stem + "_selection.json"
    )
    atomic_json(selection_output, selections)
    print(f"ready={len(mapping)} map={args.output}")


if __name__ == "__main__":
    main()
