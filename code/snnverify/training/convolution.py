"""Train LIF convolution; explicit s4nn-legacy is for historical comparison."""
from __future__ import annotations

from snnverify.paths import model_root_for

import argparse
from dataclasses import asdict, dataclass
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from snnverify.datasets.lif import DATASETS, LIFDatasetBundle, load_lif_dataset
from snnverify.training.lif import bounded_optimizer_step, spike_time_loss
from snnverify.models.convolution import (
    ConvDeepLIFNetwork,
    ConvGeometry,
    conv_deep_s4nn_forward,
    geometry_from_stacked_shape,
    s4nn_conv_deep_step,
)


class ConvolutionNeuron(StrEnum):
    LIF = "lif"
    S4NN_LEGACY = "s4nn-legacy"


@dataclass
class Config:
    neuron: ConvolutionNeuron
    dataset: str
    out_channels: int
    kernel_size: int
    stride: int
    hidden_features: int
    dense_hidden: list[int]
    epochs: int
    batch: int
    lr: float
    lr_output: float
    weight_decay: float
    seed: int
    split_seed: int
    validation_fraction: float
    num_time_levels: int
    deadline: float
    early: float
    late: float
    eta: float
    tau_mem: float
    tau_syn: float
    threshold: float
    gamma: int
    xi: float
    input_noise_bins: float
    dataset_sha256: str
    split_sha256: str
    validation_indices_sha256: str
    input_shape: tuple[int, int]
    num_classes: int


def configuration_payload(config: Config) -> dict[str, object]:
    return {key: value.value if isinstance(value, StrEnum) else value for key, value in asdict(config).items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neuron", type=ConvolutionNeuron, choices=list(ConvolutionNeuron), required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="cifar10")
    parser.add_argument("--out-channels", type=int, default=16)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--dense-hidden", type=int, nargs="*", default=[],
                        help="Dense hidden widths after the convolution")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lr-output", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--num-time-levels", type=int, default=0)
    parser.add_argument("--deadline", type=float, default=10.0)
    parser.add_argument("--early", type=float, default=0.15)
    parser.add_argument("--late", type=float, default=2.0)
    parser.add_argument("--tau-syn", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="0 selects 100 for historical S4NN and 1 for LIF")
    parser.add_argument("--gamma", type=int, default=3)
    parser.add_argument("--xi", type=float, default=0.2)
    parser.add_argument("--input-noise-bins", type=float, default=0.5)
    parser.add_argument("--max-update", type=float, default=0.2)
    parser.add_argument("--weight-bump", type=float, default=0.005)
    parser.add_argument("--train-n", type=int, default=0)
    parser.add_argument("--test-n", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-root", type=Path, default=None,
                        help="default: the model-family directory for the run name")
    parser.add_argument("--run-name")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def index_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()


def times_to_bins(times: np.ndarray, early: float, eta: float, q: int) -> np.ndarray:
    return np.clip(np.rint((times - early) / eta), 0, q - 1).astype(np.int64)


def make_loader(values: np.ndarray, labels: np.ndarray, batch: int,
                shuffle: bool, pin: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.from_numpy(values), torch.from_numpy(labels)),
        batch_size=batch, shuffle=shuffle, num_workers=0, pin_memory=pin,
    )


@torch.no_grad()
def evaluate_lif(model: ConvDeepLIFNetwork, loader: DataLoader, device: torch.device,
                 xi: float) -> dict[str, object]:
    model.eval()
    correct = total = all_silent = 0
    loss_sum = 0.0
    missing_hidden = missing_output = 0
    hidden_count = output_count = 0
    for values, labels in loader:
        values = values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        results = model(values)
        hidden, output = results[0], results[-1]
        correct += int((output.times.argmin(1) == labels).sum())
        total += len(labels)
        all_silent += int((~output.spiked).all(1).sum())
        loss_sum += float(F.cross_entropy(
            -output.times / (xi * model.tau_syn), labels, reduction="sum"
        ))
        missing_hidden += int((~hidden.spiked).sum())
        missing_output += int((~output.spiked).sum())
        hidden_count += hidden.spiked.numel()
        output_count += output.spiked.numel()
    return {
        "accuracy": correct / max(total, 1), "loss": loss_sum / max(total, 1),
        "output_all_silent_rate": all_silent / max(total, 1),
        "missing": [missing_hidden / max(hidden_count, 1),
                    missing_output / max(output_count, 1)],
        "samples": total,
    }


@torch.no_grad()
def evaluate_s4nn_legacy(values: np.ndarray, labels: np.ndarray, kernel: torch.Tensor,
                dense_weights: list[torch.Tensor], geometry: ConvGeometry, q: int, threshold: float,
                batch: int, device: torch.device) -> dict[str, object]:
    correct = total = all_terminal = 0
    for start in range(0, len(values), batch):
        end = min(start + batch, len(values))
        x = torch.from_numpy(values[start:end]).to(device)
        y = torch.from_numpy(labels[start:end]).to(device)
        firing_times, _ = conv_deep_s4nn_forward(
            x, kernel, dense_weights, geometry, q, threshold
        )
        output = firing_times[-1]
        correct += int((output.argmin(1) == y).sum())
        all_terminal += int((output == q - 1).all(1).sum())
        total += len(y)
    return {
        "accuracy": correct / max(total, 1),
        "output_all_terminal_rate": all_terminal / max(total, 1),
        "samples": total,
    }


def train_lif(args: argparse.Namespace, config: Config, bundle, geometry,
              save_dir: Path, device: torch.device) -> None:
    batch = config.batch
    pin = device.type == "cuda"
    train_loader = make_loader(
        bundle.train_times.astype(np.float32), bundle.train_labels, batch, True, pin
    )
    validation_loader = make_loader(
        bundle.validation_times.astype(np.float32), bundle.validation_labels,
        max(batch, 64), False, pin,
    )
    test_loader = make_loader(
        bundle.test_times.astype(np.float32), bundle.test_labels,
        max(batch, 64), False, pin,
    )
    model = ConvDeepLIFNetwork(
        geometry, config.num_classes, tau_syn=config.tau_syn,
        threshold=config.threshold, deadline=config.deadline,
        dense_hidden=config.dense_hidden,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 15, gamma=0.9)
    parameters = list(model.parameters())
    start_epoch = 0
    best_key = (-1.0, float("-inf"), float("-inf"))
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        best_key = tuple(state["best_key"])

    started = time.time()
    for epoch in range(start_epoch, config.epochs):
        model.train()
        correct = total = rejected = 0
        for clean, labels in train_loader:
            clean = clean.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if config.input_noise_bins:
                values = (clean + torch.randn_like(clean) *
                          config.input_noise_bins * config.eta).clamp(
                              config.early, config.late)
            else:
                values = clean
            optimizer.zero_grad(set_to_none=True)
            results = model(values)
            hidden, output = results[0], results[-1]
            loss, _, _ = spike_time_loss(
                output, labels, tau_syn=config.tau_syn, xi=config.xi,
                early_reg_alpha=0.005, early_reg_beta=1.0,
            )
            loss.backward()
            rejected += bounded_optimizer_step(optimizer, parameters, args.max_update)
            # Preserve the Goltz missing-spike recovery, adapted to a shared
            # convolutional kernel (a silent output channel receives one bump).
            with torch.no_grad():
                missing_channel = (~hidden.spiked).reshape(
                    len(labels), geometry.out_channels, -1
                ).float().mean((0, 2))
                silent_channels = missing_channel > 0.15
                if silent_channels.any():
                    model.conv.weight[silent_channels] += args.weight_bump
                for layer, result in zip(model.dense, results[1:]):
                    if float((~result.spiked).float().mean()) > 0.05:
                        layer.weight += args.weight_bump
            correct += int((output.times.argmin(1) == labels).sum())
            total += len(labels)
        scheduler.step()
        validation = evaluate_lif(model, validation_loader, device, config.xi)
        key = (float(validation["accuracy"]),
               -float(validation["output_all_silent_rate"]),
               -float(validation["loss"]))
        is_best = key > best_key
        if is_best:
            best_key = key
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
            "best_key": best_key, "validation": validation,
            "config": configuration_payload(config), "test_used_for_selection": False,
            "status": "provisional_pending_conv_bcibp",
        }
        torch.save(state, save_dir / "last.pt")
        if is_best:
            torch.save(state, save_dir / "best.pt")
        print(
            f"epoch={epoch+1:03d} train_acc={correct/max(total,1):.4f} "
            f"val_acc={validation['accuracy']:.4f} "
            f"val_silent={validation['output_all_silent_rate']:.4f} "
            f"rejected={rejected} elapsed={time.time()-started:.1f}s", flush=True,
        )

    best = torch.load(save_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    test = evaluate_lif(model, test_loader, device, config.xi)
    torch.save({**best, "test": test, "test_evaluated_after_selection": True},
               save_dir / "best.pt")
    np.save(save_dir / "kernel.npy", model.conv.weight.detach().cpu().numpy())
    for index, layer in enumerate(model.dense):
        np.save(save_dir / f"dense_weight_{index}.npy",
                layer.weight.detach().cpu().numpy())
    np.save(save_dir / "output_weight.npy", model.output.weight.detach().cpu().numpy())
    result = {
        "run_name": save_dir.name, "best_epoch": int(best["epoch"]),
        "validation": best["validation"], "test": test,
        "config": configuration_payload(config), "test_used_for_selection": False,
        "status": "provisional_pending_conv_bcibp",
    }
    (save_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def train_s4nn_legacy(args: argparse.Namespace, config: Config, bundle: LIFDatasetBundle, geometry: ConvGeometry,
             save_dir: Path, device: torch.device) -> None:
    q = config.num_time_levels
    train_x = times_to_bins(bundle.train_times, config.early, config.eta, q)
    validation_x = times_to_bins(bundle.validation_times, config.early, config.eta, q)
    test_x = times_to_bins(bundle.test_times, config.early, config.eta, q)
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    kernel = (torch.rand(
        geometry.out_channels, geometry.channels, geometry.kernel_size,
        geometry.kernel_size, generator=generator
    ) * 5.0).to(device)
    dims = [geometry.hidden_features, *config.dense_hidden, config.num_classes]
    dense_weights = [
        (torch.rand(n_out, n_in, generator=generator) * 50.0).to(device)
        for n_in, n_out in zip(dims[:-1], dims[1:])
    ]
    start_epoch = 0
    best_key = (-1.0, float("-inf"))
    best_kernel = None
    best_dense: list[torch.Tensor] | None = None
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        kernel = state["kernel"].to(device)
        dense_weights = [value.to(device) for value in state["dense_weights"]]
        start_epoch = int(state["epoch"])
        best_key = tuple(state["best_key"])
        best_kernel = state["best_kernel"]
        best_dense = state["best_dense"]

    rng = np.random.default_rng(config.seed + start_epoch)
    started = time.time()
    for epoch in range(start_epoch, config.epochs):
        order = rng.permutation(len(train_x))
        correct = total = 0
        for start in range(0, len(order), config.batch):
            indices = order[start:start + config.batch]
            values = torch.from_numpy(train_x[indices]).to(device)
            labels = torch.from_numpy(bundle.train_labels[indices]).to(device)
            firing_times, patches = conv_deep_s4nn_forward(
                values, kernel, dense_weights, geometry, q, config.threshold
            )
            output = firing_times[-1]
            correct += int((output.argmin(1) == labels).sum())
            total += len(labels)
            s4nn_conv_deep_step(
                labels, firing_times, patches, kernel, dense_weights, geometry,
                q, config.gamma, config.lr, config.lr_output, config.weight_decay,
            )
        validation = evaluate_s4nn_legacy(
            validation_x, bundle.validation_labels, kernel, dense_weights,
            geometry, q, config.threshold, max(config.batch, 64), device,
        )
        key = (float(validation["accuracy"]),
               -float(validation["output_all_terminal_rate"]))
        is_best = key > best_key
        if is_best:
            best_key = key
            best_kernel = kernel.detach().cpu().clone()
            best_dense = [value.detach().cpu().clone() for value in dense_weights]
        state = {
            "kernel": kernel.detach().cpu(),
            "dense_weights": [value.detach().cpu() for value in dense_weights],
            "best_kernel": best_kernel, "best_dense": best_dense,
            "epoch": epoch + 1, "best_key": best_key,
            "validation": validation, "config": configuration_payload(config),
            "test_used_for_selection": False,
            "status": "provisional_pending_conv_bcibp",
        }
        torch.save(state, save_dir / "last.pt")
        if is_best:
            torch.save(state, save_dir / "best.pt")
        print(
            f"epoch={epoch+1:03d} train_acc={correct/max(total,1):.4f} "
            f"val_acc={validation['accuracy']:.4f} "
            f"val_terminal={validation['output_all_terminal_rate']:.4f} "
            f"elapsed={time.time()-started:.1f}s", flush=True,
        )
    if best_kernel is None or best_dense is None:
        raise RuntimeError("training produced no checkpoint")
    kernel = best_kernel.to(device)
    dense_weights = [value.to(device) for value in best_dense]
    test = evaluate_s4nn_legacy(
        test_x, bundle.test_labels, kernel, dense_weights, geometry, q,
        config.threshold, max(config.batch, 64), device,
    )
    np.save(save_dir / "kernel.npy", best_kernel.numpy())
    for index, weight in enumerate(best_dense):
        np.save(save_dir / f"dense_weight_{index}.npy", weight.numpy())
    np.save(save_dir / "output_weight.npy", best_dense[-1].numpy())
    result = {
        "run_name": save_dir.name,
        "validation": {"accuracy": best_key[0],
                       "output_all_terminal_rate": -best_key[1]},
        "test": test, "config": configuration_payload(config),
        "test_used_for_selection": False,
        "status": "provisional_pending_conv_bcibp",
    }
    (save_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    spec = DATASETS[args.dataset]
    q = args.num_time_levels or spec.num_time_levels
    threshold = args.threshold or (100.0 if args.neuron is ConvolutionNeuron.S4NN_LEGACY else 1.0)
    batch = args.batch or (32 if args.neuron is ConvolutionNeuron.S4NN_LEGACY else spec.default_batch)
    geometry = geometry_from_stacked_shape(
        spec.input_shape, args.out_channels, args.kernel_size, args.stride
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    bundle = load_lif_dataset(
        args.dataset, num_time_levels=q, early=args.early, late=args.late,
        validation_fraction=args.validation_fraction, split_seed=args.split_seed,
        train_n=args.train_n, test_n=args.test_n,
    )
    config = Config(
        neuron=args.neuron, dataset=args.dataset, out_channels=args.out_channels,
        kernel_size=args.kernel_size, stride=args.stride,
        hidden_features=geometry.hidden_features, dense_hidden=list(args.dense_hidden),
        epochs=args.epochs, batch=batch,
        lr=args.lr, lr_output=args.lr_output, weight_decay=args.weight_decay,
        seed=args.seed, split_seed=args.split_seed,
        validation_fraction=args.validation_fraction, num_time_levels=q,
        deadline=args.deadline, early=args.early, late=args.late, eta=bundle.eta,
        tau_mem=args.tau_syn, tau_syn=args.tau_syn, threshold=threshold,
        gamma=args.gamma, xi=args.xi, input_noise_bins=args.input_noise_bins,
        dataset_sha256=bundle.dataset_sha256, split_sha256=bundle.split_sha256,
        validation_indices_sha256=index_hash(bundle.validation_indices),
        input_shape=spec.input_shape, num_classes=spec.num_classes,
    )
    dense_suffix = ("_d" + "x".join(map(str, args.dense_hidden))
                    if args.dense_hidden else "")
    run_name = args.run_name or (
        f"{args.neuron}_conv_{args.dataset}_q{q}_c{args.out_channels}_"
        f"k{args.kernel_size}s{args.stride}{dense_suffix}"
    )
    save_dir = (args.save_root or model_root_for(run_name)) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "config.json").write_text(json.dumps(configuration_payload(config), indent=2) + "\n")
    print(
        f"device={device} neuron={args.neuron} dataset={args.dataset} "
        f"input={geometry.channels}x{geometry.height}x{geometry.width} "
        f"conv={geometry.out_channels}x{geometry.kernel_size}s{geometry.stride} "
        f"hidden_features={geometry.hidden_features} dense_hidden={args.dense_hidden}",
        flush=True,
    )
    if args.neuron is ConvolutionNeuron.LIF:
        train_lif(args, config, bundle, geometry, save_dir, device)
    else:
        train_s4nn_legacy(args, config, bundle, geometry, save_dir, device)


if __name__ == "__main__":
    main()
