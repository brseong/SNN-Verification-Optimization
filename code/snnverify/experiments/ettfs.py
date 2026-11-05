"""Verify pinned ETTFS checkpoints; write per-sample verdicts and fused weights."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from snnverify.models.ettfs import Encoding, ETTFSInference, InferenceMode, load_checkpoint, UPSTREAM_COMMIT, INFERENCE_CONTRACT, REFERENCE_ARITHMETIC
from snnverify.training.ettfs import DatasetName, evaluate, load_training_data
from snnverify.verification.ettfs_bnb import TimeMove, verify, witness_from_payload
from snnverify.verification.protocol import LIFMethod, LIFVerdict


@torch.no_grad()
def run(args: argparse.Namespace) -> Path:
    if not math.isfinite(args.timeout) or args.timeout < 0:
        raise ValueError("timeout must be finite and nonnegative; use 0 for no limit")
    timeout = None if args.timeout == 0 else args.timeout
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, saved = load_checkpoint(args.checkpoint, device)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    checkpoint_sha256 = digest.hexdigest()
    dataset_value = saved["dataset"]
    if not isinstance(dataset_value, str):
        raise ValueError("checkpoint dataset name must be a string")
    dataset = DatasetName(dataset_value)
    _, _, test, _ = load_training_data(dataset, model.config)
    output = args.output or args.checkpoint.parent / "verification"
    output.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, object]] = []
    target = output / "results.jsonl"
    cached = [json.loads(line) for line in target.read_text().splitlines() if line.strip()] if target.exists() else []
    audits: dict[str, object] = {}
    test_accuracy: dict[str, float] = {}
    test_loader = DataLoader(test, batch_size=max(64, args.batch), shuffle=False)
    for mode in args.modes:
        test_accuracy[mode.value] = evaluate(model, test_loader, device, mode)[0]
        inference = ETTFSInference(model.export(mode), device)
        # Serializable inference artifact contains only fixed weights and biases.
        fused_path = output / f"fused_{mode.value}.pt"
        temporary_fused = fused_path.with_suffix(".pt.tmp")
        torch.save({"format": "ettfs-fused-v1", "inference_contract": INFERENCE_CONTRACT, "config": model.config.to_dict(), "upstream_commit": UPSTREAM_COMMIT,
                    "mode": mode.value, "source_checkpoint": str(args.checkpoint.resolve()),
                    "source_checkpoint_sha256": checkpoint_sha256,
                    "operations": [{"kind": op.kind.value, "weight": None if op.weight is None else op.weight.cpu(),
                                    "bias": None if op.bias is None else op.bias.cpu(),
                                    "stride": op.stride, "padding": op.padding} for op in inference.operations]}, temporary_fused)
        temporary_fused.replace(fused_path)
        ids = list(range(len(test)))
        random.Random(args.seed).shuffle(ids)
        selected: list[tuple[int, torch.Tensor, int]] = []
        checked = disagreements = score_disagreements = 0
        maximum_score_difference = 0.0
        for sample_id in ids:
            values, label = test[sample_id]
            values = values.unsqueeze(0).to(device)
            original_logits = model(values, mode)
            fused_logits = inference.forward(values)
            difference = float((original_logits.double() - fused_logits).abs().max())
            maximum_score_difference = max(maximum_score_difference, difference)
            score_disagreements += int(difference > 0)
            original_prediction = int(original_logits.argmax(1)[0])
            prediction = int(fused_logits.argmax(1)[0])
            checked += 1
            if original_prediction != prediction:
                disagreements += 1
            if prediction == int(label) and original_prediction == prediction and len(selected) < args.samples:
                selected.append((sample_id, values, int(label)))
            if checked >= args.audit_samples and len(selected) >= args.samples:
                break
        audits[mode.value] = {"samples_checked": checked, "prediction_disagreements": disagreements,
                              "score_disagreements": score_disagreements, "maximum_score_difference": maximum_score_difference,
                              "selected_test_ids": [item[0] for item in selected], "selected_n": len(selected)}
        for sample_id, values, label in selected:
            hint: tuple[TimeMove, ...] = ()
            input_array = values.cpu().numpy()
            input_digest = hashlib.sha256(str(input_array.dtype).encode() + str(input_array.shape).encode() + input_array.tobytes()).hexdigest()
            for delta in args.deltas:
                for method in args.methods:
                    identity = (mode, sample_id, delta, method)
                    existing = next((row for row in reversed(cached)
                        if row.get("checkpoint_sha256") == checkpoint_sha256
                        and row.get("inference_contract") == INFERENCE_CONTRACT
                        and row.get("input_sha256") == input_digest and row["label"] == label
                        and (InferenceMode(row["mode"]), row["sample_id"], row["delta"], LIFMethod(row["method"])) == identity), None)
                    if existing is not None and (
                        LIFVerdict(existing["result"]["verdict"]) is not LIFVerdict.TIMEOUT
                        or (timeout is not None and existing.get("timeout_s") is not None and existing["timeout_s"] >= timeout)
                    ) and not (hint and sum(move.cost for move in hint) <= delta and LIFVerdict(existing["result"]["verdict"]) is LIFVerdict.TIMEOUT):
                        all_results.append(existing)
                        if LIFVerdict(existing["result"]["verdict"]) is LIFVerdict.NOT_ROBUST:
                            hint = witness_from_payload(existing["result"]["witness"])
                        continue
                    result = verify(inference, values, delta, method=method, timeout=timeout,
                                    batch_size=args.batch, original=model,
                                    witness_hint=hint if sum(move.cost for move in hint) <= delta else ())
                    if result.verdict is LIFVerdict.NOT_ROBUST:
                        hint = tuple(result.witness)
                    row = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_sha256, "inference_contract": INFERENCE_CONTRACT, "timeout_s": timeout, "dataset": dataset.value, "mode": mode.value,
                           "sample_id": sample_id, "label": label, "input_sha256": input_digest, "delta": delta, "method": method.value,
                           "threat_model": "ttfs_input_time_l1" if model.config.encoding is Encoding.TTFS else "direct_input_onset_time_l1",
                           "numerical_model": "fused_float64_with_original_witness_replay", "result": asdict(result)}
                    with target.open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    all_results.append(row)
    summary = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_sha256, "inference_contract": INFERENCE_CONTRACT, "upstream_commit": UPSTREAM_COMMIT,
               "evaluation_reference_arithmetic": REFERENCE_ARITHMETIC,
               "config": model.config.to_dict(), "audits": audits, "requested_samples": args.samples,
               "requested_deltas": args.deltas, "requested_methods": [method.value for method in args.methods],
               "rows": len(all_results), "test_accuracy": test_accuracy, "numerical_certificates_provisional": True}
    training_summary_path = args.checkpoint.parent / "summary.json"
    if training_summary_path.exists():
        training_summary = json.loads(training_summary_path.read_text())
        training_summary["test_accuracy"].update(test_accuracy)
        training_summary["test_inference_contract"] = INFERENCE_CONTRACT
        training_summary["test_evaluation_checkpoint_sha256"] = checkpoint_sha256
        training_summary_path.write_text(json.dumps(training_summary, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return output / "summary.json"


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--deltas", type=int, nargs="+", default=[1, 2])
    p.add_argument("--modes", type=InferenceMode, choices=list(InferenceMode), nargs="+", default=list(InferenceMode))
    p.add_argument("--methods", type=LIFMethod, nargs="+", choices=[LIFMethod.BNB_COUPLED, LIFMethod.BNB_UNCOUPLED, LIFMethod.EXHAUSTIVE, LIFMethod.BCIBP_ROOT], default=[LIFMethod.BNB_COUPLED])
    p.add_argument("--timeout", type=float, default=300, help="Seconds per case; 0 disables the time limit")
    p.add_argument("--audit-samples", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if args.samples < 1 or args.audit_samples < 1 or min(args.deltas) < 0:
        raise ValueError("invalid sample count or delta")
    run(args)


if __name__ == "__main__":
    main()
