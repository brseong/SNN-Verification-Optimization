"""Direct surrogate-gradient ETTFS training for former S4NN widths and SCNN6."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from enum import StrEnum
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms  # type: ignore[import-untyped]  # torchvision ships no type metadata
from torchvision.transforms import v2  # type: ignore[import-untyped]

from snnverify.datasets.lif import DATASETS, _stratified_validation_indices
from snnverify.models.ettfs import (
    Architecture, Encoding, ETTFSConfig, ETTFSNetwork, InferenceMode,
    UPSTREAM_COMMIT, INFERENCE_CONTRACT, REFERENCE_ARITHMETIC, NeuronExecution, WeightSpace,
)
from snnverify.paths import DATA_ROOT, ETTFS_MODEL_ROOT
from snnverify.verification.if_config import CFG


class DatasetName(StrEnum):
    MNIST = "mnist"
    FMNIST = "fmnist"
    CIFAR10 = "cifar10"
    NMNIST = "nmnist"
    DVS_GESTURE = "dvs_gesture"
    CIFAR10_DVS = "cifar10_dvs"


class Loss(StrEnum):
    MSE = "mse"
    CE = "ce"


class Optimizer(StrEnum):
    ADAM = "adam"
    SGD = "sgd"


def restore_cuda_rng(states: Sequence[torch.Tensor], source: torch.device, target: torch.device) -> None:
    """Keep the active training stream when resuming on another CUDA device."""
    if target.type != "cuda":
        raise ValueError("CUDA RNG restoration requires a CUDA target")
    for index, state in enumerate(states[:torch.cuda.device_count()]):
        torch.cuda.set_rng_state(state, device=index)
    if source.type == "cuda":
        source_index = source.index if source.index is not None else 0
        if source_index >= len(states):
            raise ValueError("checkpoint has no RNG state for its training device")
        torch.cuda.set_rng_state(states[source_index], device=target)


def cifar_transform(augment: bool) -> transforms.Compose:
    pipeline: list[nn.Module | transforms.ToTensor | transforms.Normalize] = []
    if augment:
        pipeline.extend([transforms.RandomHorizontalFlip(0.5), transforms.TrivialAugmentWide(interpolation=transforms.InterpolationMode.BILINEAR)])
    pipeline.extend([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    if augment:
        pipeline.append(transforms.RandomErasing(0.1))
    return transforms.Compose(pipeline)


def load_training_data(dataset: DatasetName, config: ETTFSConfig, split_seed: int = 42) -> tuple[Dataset, Dataset, Dataset, np.ndarray]:
    if config.architecture is Architecture.SCNN6:
        raw = datasets.CIFAR10(str(DATA_ROOT), train=True, download=False, transform=cifar_transform(True))
        validation_raw = datasets.CIFAR10(str(DATA_ROOT), train=True, download=False, transform=cifar_transform(False))
        test = datasets.CIFAR10(str(DATA_ROOT), train=False, download=False, transform=cifar_transform(False))
        labels = np.asarray(raw.targets)
        validation_ids = _stratified_validation_indices(labels, 0.1, split_seed)
        train_ids = np.setdiff1d(np.arange(labels.size), validation_ids)
        return Subset(raw, train_ids.tolist()), Subset(validation_raw, validation_ids.tolist()), test, validation_ids
    spec = DATASETS[dataset.value]
    cfg = CFG(log_name="ettfs_data", subtype=dataset.value, load_data_func=spec.loader,
              num_steps=config.steps, layer_shapes=(spec.input_shape,))
    images, labels, test_images, test_labels = spec.loader(cfg)
    if len(images) == 0 or len(test_images) == 0:
        raise ValueError("empty dataset split")
    validation_ids = _stratified_validation_indices(labels, 0.1, split_seed)
    train_ids = np.setdiff1d(np.arange(labels.size), validation_ids)
    # int16 keeps event data memory bounded; comparison encoding happens on GPU.
    values = torch.from_numpy(np.asarray(images, dtype=np.int16).reshape((-1, *config.input_shape)))
    targets = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    test = TensorDataset(torch.from_numpy(np.asarray(test_images, dtype=np.int16).reshape((-1, *config.input_shape))), torch.from_numpy(np.asarray(test_labels, dtype=np.int64)))
    full = TensorDataset(values, targets)
    return Subset(full, train_ids.tolist()), Subset(full, validation_ids.tolist()), test, validation_ids


@torch.no_grad()
def evaluate(model: ETTFSNetwork, loader: DataLoader, device: torch.device, mode: InferenceMode) -> tuple[float, float]:
    model.eval()
    correct = 0
    count = 0
    total_loss = 0.0
    for values, labels in loader:
        logits = model(values.to(device), mode)
        labels = labels.to(device)
        correct += int((logits.argmax(1) == labels).sum())
        count += len(labels)
        total_loss += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum"))
    return correct / count, total_loss / count


def train(args: argparse.Namespace) -> Path:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    dataset = DatasetName(args.dataset)
    architecture = Architecture(args.architecture)
    spec = DATASETS[dataset.value]
    config = ETTFSConfig(
        input_shape=(3, 32, 32) if architecture is Architecture.SCNN6 else (1, *spec.input_shape) if architecture is Architecture.CONVSMALL else (spec.input_dim,),
        hidden=tuple(args.hidden), classes=spec.num_classes, steps=args.steps,
        threshold=args.threshold or (3 if architecture is Architecture.SCNN6 else 1),
        encoding=Encoding.DIRECT if architecture is Architecture.SCNN6 else Encoding.TTFS,
        architecture=architecture, channels=args.channels, weight_base=3 if architecture is Architecture.SCNN6 else 1,
        training_norm=not args.no_training_norm, affine=not args.no_affine,
    )
    if architecture is Architecture.SCNN6 and dataset is not DatasetName.CIFAR10:
        raise ValueError("SCNN6 training dataset must be CIFAR-10")
    if architecture is Architecture.CONVSMALL and len(spec.input_shape) != 2:
        raise ValueError("ConvSmall needs single-channel HxW image datasets")
    device = torch.device(args.device)
    train_data, val_data, test_data, validation_ids = load_training_data(dataset, config)
    if args.train_limit:
        train_data = Subset(train_data, list(range(min(args.train_limit, len(train_data)))))
    loader_options = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_data, shuffle=True, drop_last=architecture is Architecture.SCNN6, **loader_options)
    validation_loader = DataLoader(val_data, shuffle=False, **loader_options)
    test_loader = DataLoader(test_data, shuffle=False, **loader_options)
    model = ETTFSNetwork(config, neuron_execution=NeuronExecution.COMPILED if args.compile_neurons else NeuronExecution.EAGER).to(device)
    optimizer_kind = Optimizer(args.optimizer)
    loss_kind = Loss(args.loss)
    optimizer = (torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9) if optimizer_kind is Optimizer.SGD else torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay))
    warmup = min(args.warmup, max(0, args.epochs - 1))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs - warmup)
    if warmup:
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6 / args.lr, total_iters=warmup), cosine], milestones=[warmup])
    else:
        scheduler = cosine
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    output = Path(args.output) if args.output else ETTFS_MODEL_ROOT / f"ettfs_{dataset.value}_{architecture.value}_q{args.steps}_h{'x'.join(map(str, args.hidden))}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and not args.resume:
        raise FileExistsError(f"{output} already contains training; pass --resume")
    training_args = {key: value.value if isinstance(value, StrEnum) else str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    training_args["evaluation_reference_arithmetic"] = REFERENCE_ARITHMETIC
    start_epoch = 0
    best_acc = -1.0
    if args.resume:
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if saved["config"] != config.to_dict() or saved["training_args"]["epochs"] != args.epochs:
            raise ValueError("resume configuration differs")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng_torch"])
        np.random.set_state(saved["rng_numpy"])
        random.setstate(saved["rng_python"])
        if device.type == "cuda":
            raw_states = saved["rng_cuda"]
            if not isinstance(raw_states, list):
                raise ValueError("CUDA RNG states must be a list")
            cuda_states: list[torch.Tensor] = []
            for state in raw_states:
                if not isinstance(state, torch.Tensor):
                    raise ValueError("CUDA RNG states must be tensors")
                cuda_states.append(state)
            source_device = saved["training_args"]["device"]
            if not isinstance(source_device, str):
                raise ValueError("checkpoint training device must be a string")
            restore_cuda_rng(cuda_states, torch.device(source_device), device)
        start_epoch = saved["epoch"] + 1
        # Recheck the incumbent under the current evaluation arithmetic without
        # changing resumed parameters, optimizer state or future random draws.
        incumbent = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
        resumed_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        numpy_rng, python_rng = np.random.get_state(), random.getstate()
        rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=rng_devices):
                model.load_state_dict(incumbent["state_dict"])
                best_acc = evaluate(model, validation_loader, device, InferenceMode.REFERENCE)[0]
                model.load_state_dict(resumed_state)
                resumed_acc = evaluate(model, validation_loader, device, InferenceMode.REFERENCE)[0]
                if resumed_acc > best_acc:
                    incumbent, best_acc = saved, resumed_acc
        finally:
            model.load_state_dict(resumed_state)
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)
        incumbent["best_validation_accuracy"] = best_acc
        incumbent["evaluation_reference_arithmetic"] = REFERENCE_ARITHMETIC
        temporary_incumbent = output / "best.pt.tmp"
        torch.save(incumbent, temporary_incumbent)
        temporary_incumbent.replace(output / "best.pt")
        del resumed_state, incumbent
        print(json.dumps({"resumed_epoch": start_epoch, "incumbent_validation_accuracy": best_acc,
                          "evaluation_reference_arithmetic": REFERENCE_ARITHMETIC}), flush=True)
    mixup = v2.MixUp(num_classes=config.classes, alpha=0.2) if architecture is Architecture.SCNN6 else None
    cutmix = v2.CutMix(num_classes=config.classes, alpha=1.0) if architecture is Architecture.SCNN6 else None
    print(json.dumps({"output": str(output), "config": config.to_dict(), "train_n": len(train_data), "validation_n": len(val_data), "test_n": len(test_data)}), flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = time.monotonic()
        loss_sum = 0.0
        correct = 0
        seen = 0
        for values, labels in train_loader:
            values, labels = values.to(device), labels.to(device)
            hard_labels = labels
            if mixup is not None and cutmix is not None:
                values, labels = (mixup if random.random() < 0.5 else cutmix)(values, labels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(values)
                if loss_kind is Loss.MSE:
                    target = torch.nn.functional.one_hot(labels, config.classes).float()
                    loss = torch.nn.functional.mse_loss(logits, target)
                else:
                    loss = torch.nn.functional.cross_entropy(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("training loss is not finite")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(values)
            correct += int((logits.argmax(1) == hard_labels).sum())
            seen += len(values)
        validation_acc, validation_loss = evaluate(model, validation_loader, device, InferenceMode.REFERENCE)
        improved = validation_acc > best_acc
        best_acc = max(best_acc, validation_acc)
        scheduler.step()
        row = {"epoch": epoch + 1, "train_loss": loss_sum / seen, "train_accuracy": correct / seen, "validation_accuracy": validation_acc, "validation_loss": validation_loss, "seconds": time.monotonic() - started, "lr": optimizer.param_groups[0]["lr"]}
        print(json.dumps(row), flush=True)
        with (output / "epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        saved = {"format": "ettfs-v1", "upstream_commit": UPSTREAM_COMMIT, "config": config.to_dict(), "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best_validation_accuracy": best_acc, "training_args": training_args, "dataset": dataset.value, "validation_ids": validation_ids, "train_n": len(train_data), "validation_n": len(val_data), "test_n": len(test_data), "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state(), "rng_python": random.getstate(), "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        for name in ("last.pt", "best.pt") if improved else ("last.pt",):
            temporary = output / (name + ".tmp")
            torch.save(saved, temporary)
            temporary.replace(output / name)
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"])
    scores = {mode.value: evaluate(model, test_loader, device, mode)[0] for mode in InferenceMode}
    summary = {"completed": True, "dataset": dataset.value, "config": config.to_dict(), "upstream_commit": UPSTREAM_COMMIT, "training_args": training_args, "train_n": len(train_data), "validation_n": len(val_data), "test_n": len(test_data), "best_epoch": saved["epoch"] + 1, "best_validation_accuracy": best_acc, "test_accuracy": scores, "test_inference_contract": INFERENCE_CONTRACT}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return output / "best.pt"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=DatasetName, choices=list(DatasetName), default=DatasetName.MNIST)
    p.add_argument("--architecture", type=Architecture, choices=list(Architecture), default=Architecture.MLP)
    p.add_argument("--hidden", type=int, nargs="+", default=[200])
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--channels", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0)
    p.add_argument("--optimizer", type=Optimizer, choices=list(Optimizer), default=Optimizer.ADAM)
    p.add_argument("--loss", type=Loss, choices=list(Loss), default=Loss.MSE)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--compile-neurons", action="store_true", help="Compile the same neuron dynamics; no algorithm substitution")
    p.add_argument("--no-training-norm", action="store_true")
    p.add_argument("--no-affine", action="store_true")
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train-limit", type=int, default=0, help="debug only; recorded in checkpoint")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.epochs < 1 or args.batch < 1 or args.steps < 2:
        raise ValueError("epochs, batch and horizon must be positive")
    train(args)


if __name__ == "__main__":
    main()
