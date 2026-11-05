"""Train deep cumulative-IF TTFS networks with an S4NN-style update.

This is the protocol-safe replacement for the older multi-hidden scripts:
the original training split is divided deterministically into train/validation,
the held-out test split is evaluated only after validation model selection, and
every checkpoint records the dataset/split hashes used by the LIF trainer.

The forward model matches the IF verifier convention.  A threshold crossing
caused by arrivals in bin t produces a spike in bin t+1; neurons which have not
crossed are forced to the terminal bin.  Consequently terminal spikes are
propagated to the next layer and an all-terminal output is decoded as class 0.
"""
from __future__ import annotations

from snnverify.paths import MODEL_ROOT

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from snnverify.datasets.lif import DATASETS, load_lif_dataset


@dataclass
class Config:
    dataset: str
    hidden: list[int]
    epochs: int
    batch: int
    lr: float
    weight_decay: float
    seed: int
    split_seed: int
    validation_fraction: float
    num_time_levels: int
    threshold: float
    gamma: int
    input_init_high: float
    hidden_init_high: float
    dataset_sha256: str
    split_sha256: str
    validation_indices_sha256: str
    input_dim: int
    num_classes: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="mnist")
    parser.add_argument("--hidden", type=int, nargs="+", default=[200, 200, 200])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--num-time-levels", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=100.0)
    parser.add_argument("--gamma", type=int, default=3)
    parser.add_argument("--input-init-high", type=float, default=5.0)
    parser.add_argument("--hidden-init-high", type=float, default=50.0)
    parser.add_argument("--train-n", type=int, default=0)
    parser.add_argument("--test-n", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-root", type=Path,
                        default=MODEL_ROOT)
    parser.add_argument("--run-name")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def times_to_bins(times: np.ndarray, early: float, eta: float, q: int) -> np.ndarray:
    bins = np.rint((times - early) / eta).astype(np.int64)
    return np.clip(bins, 0, q - 1)


def index_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()


def if_layer(pre_times: torch.Tensor, weight: torch.Tensor, q: int,
             threshold: float) -> torch.Tensor:
    """Cumulative IF first-spike time with the S4NN one-bin synaptic delay."""
    arrivals = F.one_hot(pre_times, num_classes=q).to(weight.dtype)
    voltage = torch.einsum("oi,bit->bot", weight, arrivals).cumsum(dim=2)
    # This is the original S4NN terminal forced-fire convention.
    voltage[:, :, q - 1] = threshold + 1.0
    crossing_bin = (voltage > threshold).to(weight.dtype).argmax(dim=2)
    return (crossing_bin + 1).clamp_max(q - 1).long()


def forward_network(inputs: torch.Tensor, weights: list[torch.Tensor], q: int,
                    threshold: float) -> list[torch.Tensor]:
    firing_times: list[torch.Tensor] = []
    current = inputs
    for weight in weights:
        current = if_layer(current, weight, q, threshold)
        firing_times.append(current)
    return firing_times


def targets(output_times: torch.Tensor, labels: torch.Tensor, q: int,
            gamma: int) -> torch.Tensor:
    terminal = q - 1
    minimum = output_times.min(dim=1, keepdim=True).values
    result = output_times.clone()
    close = output_times - minimum < gamma
    result = torch.where(close, (minimum + gamma).clamp_max(terminal), result)
    result.scatter_(1, labels[:, None], minimum)
    all_terminal = minimum.squeeze(1) == terminal
    dead = torch.full_like(result, terminal)
    dead.scatter_(1, labels[:, None], max(terminal - gamma, 0))
    return torch.where(all_terminal[:, None], dead, result)


@torch.no_grad()
def s4nn_step(inputs: torch.Tensor, firing_times: list[torch.Tensor],
              weights: list[torch.Tensor], labels: torch.Tensor, q: int,
              threshold: float, gamma: int, lr: float,
              weight_decay: float) -> None:
    """Batched S4NN update, averaging sequential per-sample contributions."""
    del threshold  # Documents that the update is tied to the forward dynamics.
    desired = targets(firing_times[-1], labels, q, gamma)
    delta = (desired - firing_times[-1]).to(weights[0].dtype) / max(q - 1, 1)

    for layer in range(len(weights) - 1, -1, -1):
        norm = delta.norm(dim=1, keepdim=True).clamp_min(1e-12)
        delta = torch.where(norm > 1e-12, delta / norm, delta)
        pre_times = inputs if layer == 0 else firing_times[layer - 1]
        post_times = firing_times[layer]
        contributes = (pre_times[:, None, :] < post_times[:, :, None]).to(delta.dtype)

        # Use the pre-update weight for the chain rule, then apply the shared
        # minibatch estimate. This is deterministic and stable for GPU runs.
        if layer > 0:
            lower_delta = torch.einsum(
                "bo,boi,oi->bi", delta, contributes, weights[layer]
            )
        gradient = torch.einsum("bo,boi->oi", delta, contributes) / inputs.shape[0]
        weights[layer].sub_(lr * gradient)
        weights[layer].sub_(lr * weight_decay * weights[layer])
        if layer > 0:
            delta = lower_delta


@torch.no_grad()
def evaluate(inputs: np.ndarray, labels: np.ndarray, weights: list[torch.Tensor],
             q: int, threshold: float, batch: int, device: torch.device) -> dict[str, float]:
    correct = total = terminal = 0
    for start in range(0, len(inputs), batch):
        end = min(start + batch, len(inputs))
        x = torch.from_numpy(inputs[start:end]).to(device)
        y = torch.from_numpy(labels[start:end]).to(device)
        output = forward_network(x, weights, q, threshold)[-1]
        correct += int((output.argmin(dim=1) == y).sum())
        terminal += int((output == q - 1).all(dim=1).sum())
        total += len(x)
    return {
        "accuracy": correct / max(total, 1),
        "output_all_terminal_rate": terminal / max(total, 1),
        "samples": float(total),
    }


def main() -> None:
    args = parse_args()
    if not args.hidden or any(value <= 0 for value in args.hidden):
        raise ValueError("--hidden must contain positive widths")
    spec = DATASETS[args.dataset]
    q = args.num_time_levels or spec.num_time_levels
    if q < 3:
        raise ValueError("S4NN delayed-spike training needs at least three time levels")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)

    bundle = load_lif_dataset(
        args.dataset, num_time_levels=q, validation_fraction=args.validation_fraction,
        split_seed=args.split_seed, train_n=args.train_n, test_n=args.test_n,
    )
    train_x = times_to_bins(bundle.train_times, bundle.early, bundle.eta, q)
    validation_x = times_to_bins(bundle.validation_times, bundle.early, bundle.eta, q)
    test_x = times_to_bins(bundle.test_times, bundle.early, bundle.eta, q)
    config = Config(
        dataset=args.dataset, hidden=list(args.hidden), epochs=args.epochs,
        batch=args.batch, lr=args.lr, weight_decay=args.weight_decay,
        seed=args.seed, split_seed=args.split_seed,
        validation_fraction=args.validation_fraction, num_time_levels=q,
        threshold=args.threshold, gamma=args.gamma,
        input_init_high=args.input_init_high,
        hidden_init_high=args.hidden_init_high,
        dataset_sha256=bundle.dataset_sha256, split_sha256=bundle.split_sha256,
        validation_indices_sha256=index_hash(bundle.validation_indices),
        input_dim=spec.input_dim, num_classes=spec.num_classes,
    )

    dims = [spec.input_dim, *args.hidden, spec.num_classes]
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    weights: list[torch.Tensor] = []
    for layer, (n_in, n_out) in enumerate(zip(dims[:-1], dims[1:])):
        high = args.input_init_high if layer == 0 else args.hidden_init_high
        weight = torch.rand(n_out, n_in, generator=generator) * high
        weights.append(weight.to(device))

    arch = "x".join(map(str, args.hidden))
    run_name = args.run_name or f"if_deep_{args.dataset}_q{q}_h{arch}"
    save_dir = args.save_root / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    start_epoch = 0
    best_key = (-1.0, float("-inf"))
    best_weights: list[torch.Tensor] | None = None
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        weights = [value.to(device) for value in state["weights"]]
        start_epoch = int(state["epoch"])
        best_key = tuple(state["best_key"])
        best_weights = [value.to(device) for value in state["best_weights"]]
        torch.set_rng_state(state["torch_rng_state"].cpu())
        np.random.set_state(state["numpy_rng_state"])

    print(f"device={device} architecture={' -> '.join(map(str, dims))} Q={q}", flush=True)
    rng = np.random.default_rng(args.seed + start_epoch)
    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        permutation = rng.permutation(len(train_x))
        correct = total = 0
        for start in range(0, len(permutation), args.batch):
            indices = permutation[start:start + args.batch]
            x = torch.from_numpy(train_x[indices]).to(device)
            y = torch.from_numpy(bundle.train_labels[indices]).to(device)
            fts = forward_network(x, weights, q, args.threshold)
            correct += int((fts[-1].argmin(dim=1) == y).sum())
            total += len(x)
            s4nn_step(x, fts, weights, y, q, args.threshold, args.gamma,
                      args.lr, args.weight_decay)

        validation = evaluate(
            validation_x, bundle.validation_labels, weights, q, args.threshold,
            max(args.batch, 256), device,
        )
        key = (validation["accuracy"], -validation["output_all_terminal_rate"])
        is_best = key > best_key
        if is_best:
            best_key = key
            best_weights = [value.detach().cpu().clone() for value in weights]
        state = {
            "weights": [value.detach().cpu() for value in weights],
            "best_weights": best_weights, "epoch": epoch + 1,
            "best_key": best_key, "validation": validation,
            "config": asdict(config), "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "test_used_for_selection": False,
            "status": "provisional_pending_verifier_evaluation",
        }
        torch.save(state, save_dir / "last.pt")
        if is_best:
            torch.save(state, save_dir / "best.pt")
        print(
            f"epoch={epoch + 1:03d} train_acc={correct/max(total,1):.4f} "
            f"val_acc={validation['accuracy']:.4f} "
            f"val_all_terminal={validation['output_all_terminal_rate']:.4f} "
            f"elapsed={time.time()-started:.1f}s", flush=True,
        )

    if best_weights is None:
        raise RuntimeError("training produced no checkpoint")
    weights = [value.to(device) for value in best_weights]
    test = evaluate(test_x, bundle.test_labels, weights, q, args.threshold,
                    max(args.batch, 256), device)
    for index, weight in enumerate(best_weights):
        array = weight.numpy().astype(np.float64)
        if index == 0:
            array = array.reshape(args.hidden[0], *spec.input_shape)
        else:
            array = array[..., None]
        np.save(save_dir / f"weights_{index}.npy", array)
    (save_dir / "threshold.txt").write_text(f"{args.threshold}\n")
    result = {
        "run_name": run_name, "validation": {
            "accuracy": best_key[0], "output_all_terminal_rate": -best_key[1]},
        "test": test, "config": asdict(config),
        "test_used_for_selection": False,
        "status": "provisional_pending_verifier_evaluation",
    }
    (save_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"selected_val={best_key[0]:.4f} test_accuracy={test['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
