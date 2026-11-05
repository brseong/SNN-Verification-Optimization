"""Train manifest-compatible continuous-time first-spike LIF networks.

Inputs are the exact integer time bins used by the IF experiments, mapped
affinely to continuous time.  Checkpoint selection uses a deterministic
stratified validation split; the test set is evaluated exactly once after
training and is never used to choose an epoch or hyperparameter.
"""
from __future__ import annotations

from snnverify.paths import LIF_MODEL_ROOT, PROJECT_ROOT

import argparse
import hashlib
import json
import os
import os.path as osp
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from snnverify.models.lif_torch import GoeltzLIFNetwork, SpikeTimeLayerResult
from snnverify.datasets.lif import DATASETS, LIFDatasetBundle, load_lif_dataset


@dataclass
class TrainConfig:
    dataset: str
    hidden: list[int]
    epochs: int
    batch: int
    lr: float
    seed: int
    split_seed: int
    validation_fraction: float
    num_time_levels: int
    deadline: float
    tau_mem: float
    tau_syn: float
    threshold: float
    early: float
    late: float
    eta: float
    input_noise_bins: float
    input_noise_time: float
    xi: float
    early_reg_alpha: float
    early_reg_beta: float
    max_update: float
    weight_bump: float
    max_missing: list[float]
    train_n: int
    test_n: int
    input_dim: int
    num_classes: int
    dataset_sha256: str
    split_sha256: str
    validation_indices_sha256: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(DATASETS), default="mnist")
    p.add_argument("--hidden", type=int, nargs="+", default=[200])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=0,
                   help="0 selects the dataset-specific manifest default")
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--num-time-levels", type=int, default=0,
                   help="0 selects the dataset's IF value")
    p.add_argument("--deadline", type=float, default=10.0)
    p.add_argument("--tau-syn", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--early", type=float, default=0.15)
    p.add_argument("--late", type=float, default=2.0)
    p.add_argument("--input-noise-bins", type=float, default=0.5,
                   help="Gaussian standard deviation in IF-bin units")
    p.add_argument("--xi", type=float, default=0.2,
                   help="Temperature in cross-entropy over negative spike times")
    p.add_argument("--early-reg-alpha", type=float, default=0.005)
    p.add_argument("--early-reg-beta", type=float, default=1.0)
    p.add_argument("--max-update", type=float, default=0.2)
    p.add_argument("--weight-bump", type=float, default=0.005)
    p.add_argument("--max-missing", type=float, nargs="+", default=[0.15, 0.05])
    p.add_argument("--train-n", type=int, default=0,
                   help="Stratified limit after reserving validation; 0 uses all")
    p.add_argument("--test-n", type=int, default=0,
                   help="Stratified test limit for smoke runs; 0 uses all")
    p.add_argument("--save-root", default=str(LIF_MODEL_ROOT))
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def spike_time_loss(
    output: SpikeTimeLayerResult,
    labels: torch.Tensor,
    *,
    tau_syn: float,
    xi: float,
    early_reg_alpha: float,
    early_reg_beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = -output.times / (xi * tau_syn)
    ce = F.cross_entropy(logits, labels)
    correct_t = output.times.gather(1, labels[:, None]).squeeze(1)
    correct_spiked = output.spiked.gather(1, labels[:, None]).squeeze(1)
    early_term = torch.expm1(
        (correct_t / (early_reg_beta * tau_syn)).clamp(max=12.0)
    )
    early_term = torch.where(correct_spiked, early_term, torch.zeros_like(early_term))
    reg = early_reg_alpha * early_term.mean()
    return ce + reg, ce.detach(), reg.detach()


@torch.no_grad()
def apply_silent_neuron_bump(
    model: GoeltzLIFNetwork,
    results: list[SpikeTimeLayerResult],
    max_missing: list[float],
    base_bump: float,
    consecutive_failures: list[int],
) -> int | None:
    for layer_index, (layer, result) in enumerate(zip(model.layers, results)):
        allowed = max_missing[min(layer_index, len(max_missing) - 1)]
        missing_by_neuron = (~result.spiked).float().mean(dim=0)
        if float(missing_by_neuron.mean()) <= allowed:
            consecutive_failures[layer_index] = 0
            continue
        consecutive_failures[layer_index] += 1
        silent = missing_by_neuron > allowed
        if silent.any():
            multiplier = 2.0 ** min(consecutive_failures[layer_index] - 1, 6)
            layer.weight[silent] += base_bump * multiplier
        return layer_index
    return None


@torch.no_grad()
def bounded_optimizer_step(
    optimizer: torch.optim.Optimizer,
    parameters: list[torch.nn.Parameter],
    max_update: float,
) -> int:
    before = [p.detach().clone() for p in parameters]
    optimizer.step()
    rejected = 0
    for parameter, old in zip(parameters, before):
        too_large = (parameter - old).abs() > max_update
        rejected += int(too_large.sum())
        parameter[too_large] = old[too_large]
    return rejected


@torch.no_grad()
def evaluate(
    model: GoeltzLIFNetwork,
    loader: DataLoader,
    device: torch.device,
    *,
    xi: float,
) -> dict[str, object]:
    model.eval()
    correct = total = 0
    ce_sum = 0.0
    output_silent = 0
    missing_sum = [0.0 for _ in model.layers]
    for times, labels in loader:
        times, labels = times.to(device), labels.to(device)
        results = model(times)
        output = results[-1]
        prediction = output.times.argmin(dim=1)
        correct += int((prediction == labels).sum())
        total += labels.numel()
        ce_sum += float(F.cross_entropy(
            -output.times / (xi * model.tau_syn), labels, reduction="sum"
        ))
        output_silent += int((~output.spiked).all(dim=1).sum())
        for index, result in enumerate(results):
            missing_sum[index] += float((~result.spiked).sum())
    denominators = [total * layer.out_features for layer in model.layers]
    return {
        "accuracy": correct / max(total, 1),
        "loss": ce_sum / max(total, 1),
        "output_all_silent_rate": output_silent / max(total, 1),
        "missing": [value / denom for value, denom in zip(missing_sum, denominators)],
        "samples": total,
    }


def _loader(times: np.ndarray, labels: np.ndarray, batch: int, shuffle: bool,
            pin_memory: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.from_numpy(times.astype(np.float32, copy=False)),
            torch.from_numpy(labels),
        ),
        batch_size=batch,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
    )


def _indices_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()


def _cpu_cuda_rng_states(states: list[torch.Tensor]) -> list[torch.Tensor]:
    """Normalize serialized CUDA RNG states for ``set_rng_state_all``."""
    return [
        state.detach().to(device="cpu", dtype=torch.uint8)
        for state in states
    ]


def _checkpoint_state(
    model: GoeltzLIFNetwork,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: TrainConfig,
    epoch: int,
    validation: dict[str, object],
    best_key: tuple[float, float, float],
    failures: list[int],
    device: torch.device,
) -> dict[str, object]:
    state: dict[str, object] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "validation": validation,
        "validation_accuracy": validation["accuracy"],
        "best_validation_key": best_key,
        "config": asdict(config),
        "consecutive_failures": failures,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "selection_protocol": "validation_accuracy_then_output_silence_then_loss",
        "test_used_for_selection": False,
        "result_status": "provisional_pending_soundness_audit",
    }
    if device.type == "cuda":
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def main() -> None:
    args = parse_args()
    if args.early >= args.late:
        raise ValueError("--early must be smaller than --late")
    if args.deadline <= args.late:
        raise ValueError("--deadline must be later than the input interval")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)

    spec = DATASETS[args.dataset]
    q = args.num_time_levels or spec.num_time_levels
    batch = args.batch or spec.default_batch
    bundle: LIFDatasetBundle = load_lif_dataset(
        args.dataset,
        num_time_levels=q,
        early=args.early,
        late=args.late,
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
        train_n=args.train_n,
        test_n=args.test_n,
    )
    eta = bundle.eta
    config = TrainConfig(
        dataset=args.dataset, hidden=list(args.hidden), epochs=args.epochs,
        batch=batch, lr=args.lr, seed=args.seed, split_seed=args.split_seed,
        validation_fraction=args.validation_fraction, num_time_levels=q,
        deadline=args.deadline, tau_mem=args.tau_syn, tau_syn=args.tau_syn,
        threshold=args.threshold, early=args.early, late=args.late, eta=eta,
        input_noise_bins=args.input_noise_bins,
        input_noise_time=args.input_noise_bins * eta, xi=args.xi,
        early_reg_alpha=args.early_reg_alpha, early_reg_beta=args.early_reg_beta,
        max_update=args.max_update, weight_bump=args.weight_bump,
        max_missing=list(args.max_missing), train_n=args.train_n,
        test_n=args.test_n, input_dim=spec.input_dim, num_classes=spec.num_classes,
        dataset_sha256=bundle.dataset_sha256, split_sha256=bundle.split_sha256,
        validation_indices_sha256=_indices_hash(bundle.validation_indices),
    )

    pin = device.type == "cuda"
    train_loader = _loader(bundle.train_times, bundle.train_labels, batch, True, pin)
    validation_loader = _loader(
        bundle.validation_times, bundle.validation_labels, max(batch, 128), False, pin
    )
    test_loader = _loader(bundle.test_times, bundle.test_labels, max(batch, 128), False, pin)

    dims = [spec.input_dim] + list(args.hidden) + [spec.num_classes]
    model = GoeltzLIFNetwork(
        dims, tau_syn=args.tau_syn, threshold=args.threshold,
        no_spike_time=args.deadline,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.9)
    parameters = list(model.parameters())
    consecutive_failures = [0] * len(model.layers)

    hidden_name = "x".join(str(value) for value in args.hidden)
    run_name = args.run_name or (
        f"lif_goltz_ct_{args.dataset}_q{q}_h{hidden_name}_seed{args.seed}"
    )
    save_dir = osp.join(args.save_root, run_name)
    os.makedirs(save_dir, exist_ok=True)
    with open(osp.join(save_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)

    print(f"device={device} architecture={' -> '.join(map(str, dims))}")
    print(
        f"dataset={args.dataset} Q={q} eta={eta:.9g} "
        f"train={len(bundle.train_times)} validation={len(bundle.validation_times)} "
        f"test={len(bundle.test_times)} save={save_dir}"
    )
    start_epoch = 0
    best_key = (-1.0, float("-inf"), float("-inf"))
    if args.resume is not None:
        resume_path = osp.abspath(args.resume)
        if osp.isdir(resume_path):
            resume_path = osp.join(resume_path, "last.pt")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        old_config = checkpoint.get("config", {})
        for field in ("dataset", "num_time_levels", "dataset_sha256", "split_sha256"):
            if old_config.get(field) != getattr(config, field):
                raise ValueError(f"resume checkpoint has incompatible {field}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"])
        best_key = tuple(checkpoint.get("best_validation_key", best_key))  # type: ignore[assignment]
        consecutive_failures = list(checkpoint.get(
            "consecutive_failures", consecutive_failures
        ))
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state_all" in checkpoint:
            # ``map_location=device`` also moves serialized RNG byte tensors
            # to CUDA, while set_rng_state_all requires CPU ByteTensors.
            cuda_rng_states = _cpu_cuda_rng_states(
                checkpoint["cuda_rng_state_all"]
            )
            torch.cuda.set_rng_state_all(cuda_rng_states)
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if start_epoch > args.epochs:
            raise ValueError("resume checkpoint is beyond the requested epoch")
        if start_epoch == args.epochs:
            print(
                f"resumed={resume_path} start_epoch={start_epoch} "
                "training_complete=true finalizing_result=true"
            )
        else:
            print(f"resumed={resume_path} start_epoch={start_epoch}")

    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_total = ce_total = reg_total = 0.0
        sample_total = rejected_total = 0
        bumps = [0] * len(model.layers)
        for clean_times, labels in train_loader:
            clean_times = clean_times.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if config.input_noise_time > 0:
                input_times = (
                    clean_times + torch.randn_like(clean_times) * config.input_noise_time
                ).clamp(args.early, args.late)
            else:
                input_times = clean_times

            optimizer.zero_grad(set_to_none=True)
            results = model(input_times)
            loss, ce, reg = spike_time_loss(
                results[-1], labels, tau_syn=args.tau_syn, xi=args.xi,
                early_reg_alpha=args.early_reg_alpha,
                early_reg_beta=args.early_reg_beta,
            )
            if loss.requires_grad:
                loss.backward()
                rejected_total += bounded_optimizer_step(
                    optimizer, parameters, args.max_update
                )
            bumped = apply_silent_neuron_bump(
                model, results, list(args.max_missing), args.weight_bump,
                consecutive_failures,
            )
            if bumped is not None:
                bumps[bumped] += 1
            count = labels.numel()
            loss_total += float(loss.detach()) * count
            ce_total += float(ce) * count
            reg_total += float(reg) * count
            sample_total += count

        scheduler.step()
        validation = evaluate(model, validation_loader, device, xi=args.xi)
        # Maximize accuracy, then minimize all-output-silent rate, then loss.
        key = (
            float(validation["accuracy"]),
            -float(validation["output_all_silent_rate"]),
            -float(validation["loss"]),
        )
        is_best = key > best_key
        if is_best:
            best_key = key
        state = _checkpoint_state(
            model, optimizer, scheduler, config, epoch + 1, validation,
            best_key, consecutive_failures, device,
        )
        torch.save(state, osp.join(save_dir, "last.pt"))
        if is_best:
            torch.save(state, osp.join(save_dir, "best.pt"))
        elapsed = time.time() - started
        missing = validation["missing"]
        print(
            f"epoch={epoch + 1:03d} loss={loss_total/sample_total:.5f} "
            f"ce={ce_total/sample_total:.5f} reg={reg_total/sample_total:.5f} "
            f"val_acc={float(validation['accuracy']):.4f} "
            f"val_loss={float(validation['loss']):.5f} "
            f"val_all_silent={float(validation['output_all_silent_rate']):.4f} "
            f"missing={','.join(f'{float(x):.3f}' for x in missing)} "
            f"bumps={bumps} rejected={rejected_total} elapsed={elapsed:.1f}s"
        )

    best_path = osp.join(save_dir, "best.pt")
    best_state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    test_metrics = evaluate(model, test_loader, device, xi=args.xi)
    best_state["test"] = test_metrics
    best_state["test_accuracy"] = test_metrics["accuracy"]
    best_state["test_evaluated_after_selection"] = True
    torch.save(best_state, best_path)
    for index, layer in enumerate(model.layers):
        np.save(
            osp.join(save_dir, f"weights_best_{index}.npy"),
            layer.weight.detach().cpu().numpy(),
        )
    result = {
        "run_name": run_name,
        "best_epoch": int(best_state["epoch"]),
        "validation": best_state["validation"],
        "test": test_metrics,
        "config": asdict(config),
        "selection_protocol": best_state["selection_protocol"],
        "test_used_for_selection": False,
        "status": "provisional_pending_soundness_audit",
    }
    with open(osp.join(save_dir, "result.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"selected_epoch={best_state['epoch']} "
        f"validation_accuracy={float(best_state['validation_accuracy']):.4f} "
        f"test_accuracy={float(test_metrics['accuracy']):.4f}"
    )


if __name__ == "__main__":
    main()
