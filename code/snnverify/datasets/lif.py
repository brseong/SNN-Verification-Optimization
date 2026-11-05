"""Shared dataset protocol for the continuous-time LIF paper experiments.

The cumulative-IF experiments first quantize every input to an integer TTFS
bin. The LIF experiments reuse those bins and map them affinely to continuous
time; they do not train on unquantized image values.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable

import numpy as np

from snnverify.verification.if_config import CFG
from snnverify.datasets.loaders import (
    load_cifar,
    load_cifar10_dvs,
    load_dvs_gesture,
    load_fmnist,
    load_mnist,
    load_nmnist,
)


Array = np.ndarray
Loader = Callable[[CFG], tuple[Array, Array, Array, Array]]


@dataclass(frozen=True)
class LIFDatasetSpec:
    name: str
    loader: Loader
    input_dim: int
    num_classes: int
    num_time_levels: int
    default_batch: int
    input_shape: tuple[int, int]


DATASETS: dict[str, LIFDatasetSpec] = {
    "mnist": LIFDatasetSpec("mnist", load_mnist, 784, 10, 5, 80, (28, 28)),
    "fmnist": LIFDatasetSpec("fmnist", load_fmnist, 784, 10, 256, 80, (28, 28)),
    "cifar10": LIFDatasetSpec("cifar10", load_cifar, 3072, 10, 5, 16, (96, 32)),
    "nmnist": LIFDatasetSpec("nmnist", load_nmnist, 2048, 10, 5, 32, (64, 32)),
    "dvs_gesture": LIFDatasetSpec(
        "dvs_gesture", load_dvs_gesture, 32768, 11, 5, 2, (256, 128)
    ),
    "cifar10_dvs": LIFDatasetSpec(
        "cifar10_dvs", load_cifar10_dvs, 32768, 10, 5, 4, (256, 128)
    ),
}


@dataclass(frozen=True)
class LIFDatasetBundle:
    spec: LIFDatasetSpec
    train_times: Array
    train_labels: Array
    validation_times: Array
    validation_labels: Array
    test_times: Array
    test_labels: Array
    dataset_sha256: str
    split_sha256: str
    train_indices: Array
    test_indices: Array
    validation_indices: Array
    num_time_levels: int
    early: float
    late: float

    @property
    def eta(self) -> float:
        return (self.late - self.early) / (self.num_time_levels - 1)


def bins_to_times(
    bins: Array,
    num_time_levels: int,
    early: float,
    late: float,
) -> Array:
    """Map integer IF bins 0..Q-1 to the LIF input-time interval."""
    values = np.asarray(bins)
    if num_time_levels < 2:
        raise ValueError("num_time_levels must be at least two")
    if early >= late:
        raise ValueError("early must be smaller than late")
    if values.size and (
        int(values.min()) < 0 or int(values.max()) >= num_time_levels
    ):
        raise ValueError("dataset contains a spike-time bin outside 0..Q-1")
    eta = (late - early) / (num_time_levels - 1)
    return (early + values.astype(np.float64) * eta).reshape(values.shape[0], -1)


def _hash_arrays(*arrays: Array) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        view = memoryview(array).cast("B")
        for offset in range(0, len(view), 8 * 1024 * 1024):
            digest.update(view[offset:offset + 8 * 1024 * 1024])
    return digest.hexdigest()


def _stratified_validation_indices(
    labels: Array,
    fraction: float,
    seed: int,
) -> Array:
    if not 0.0 < fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between zero and one")
    rng = np.random.default_rng(seed)
    classes, sizes = np.unique(labels, return_counts=True)
    target = int(round(labels.size * fraction))
    raw = sizes.astype(np.float64) * fraction
    quotas = np.floor(raw).astype(np.int64)
    quotas = np.maximum(quotas, 1)
    quotas = np.minimum(quotas, sizes - 1)
    remainder = target - int(quotas.sum())
    if remainder > 0:
        order = np.argsort(-(raw - np.floor(raw)), kind="stable")
        while remainder > 0:
            changed = False
            for position in order:
                if quotas[position] < sizes[position] - 1:
                    quotas[position] += 1
                    remainder -= 1
                    changed = True
                    if remainder == 0:
                        break
            if not changed:
                break
    elif remainder < 0:
        order = np.argsort(raw - np.floor(raw), kind="stable")
        while remainder < 0:
            changed = False
            for position in order:
                if quotas[position] > 1:
                    quotas[position] -= 1
                    remainder += 1
                    changed = True
                    if remainder == 0:
                        break
            if not changed:
                break
    if remainder:
        raise ValueError("cannot construct the requested stratified split")
    selected: list[Array] = []
    for label, count in zip(classes, quotas):
        indices = np.flatnonzero(labels == label)
        indices = indices[rng.permutation(indices.size)]
        selected.append(indices[:int(count)])
    return np.sort(np.concatenate(selected)).astype(np.int64)


def _stratified_limit(indices: Array, labels: Array, limit: int, seed: int) -> Array:
    if limit <= 0 or limit >= indices.size:
        return indices
    rng = np.random.default_rng(seed)
    candidate = indices[rng.permutation(indices.size)]
    by_class = {
        int(label): list(candidate[labels[candidate] == label])
        for label in np.unique(labels[candidate])
    }
    result: list[int] = []
    classes = sorted(by_class)
    while len(result) < limit and classes:
        next_classes: list[int] = []
        for label in classes:
            bucket = by_class[label]
            if bucket and len(result) < limit:
                result.append(int(bucket.pop()))
            if bucket:
                next_classes.append(label)
        classes = next_classes
    return np.sort(np.asarray(result, dtype=np.int64))


def load_lif_dataset(
    dataset: str,
    *,
    num_time_levels: int | None = None,
    early: float = 0.15,
    late: float = 2.0,
    validation_fraction: float = 0.1,
    split_seed: int = 42,
    train_n: int = 0,
    test_n: int = 0,
) -> LIFDatasetBundle:
    """Load IF-compatible bins, split train/validation, then map to LIF time."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    spec = DATASETS[dataset]
    q = int(num_time_levels or spec.num_time_levels)
    cfg = CFG(
        log_name="lif_dataset",
        subtype=dataset,  # type: ignore[arg-type]
        load_data_func=spec.loader,
        seed=split_seed,
        num_samples=0,
        n_layer_neurons=(spec.input_dim, 1, spec.num_classes),
        layer_shapes=(spec.input_shape, (1, 1), (spec.num_classes, 1)),
        num_steps=q,
    )
    train_bins, train_labels, test_bins, test_labels = spec.loader(cfg)
    train_bins = np.asarray(train_bins)
    train_labels = np.asarray(train_labels, dtype=np.int64)
    test_bins = np.asarray(test_bins)
    test_labels = np.asarray(test_labels, dtype=np.int64)
    if train_bins.shape[0] != train_labels.size or test_bins.shape[0] != test_labels.size:
        raise ValueError("dataset images and labels have incompatible lengths")
    if train_bins.reshape(train_bins.shape[0], -1).shape[1] != spec.input_dim:
        raise ValueError(
            f"{dataset} input dimension does not match registry entry {spec.input_dim}"
        )

    dataset_sha256 = _hash_arrays(train_bins, train_labels, test_bins, test_labels)
    validation_indices = _stratified_validation_indices(
        train_labels, validation_fraction, split_seed
    )
    validation_mask = np.zeros(train_labels.size, dtype=bool)
    validation_mask[validation_indices] = True
    train_indices = np.flatnonzero(~validation_mask)
    train_indices = _stratified_limit(train_indices, train_labels, train_n, split_seed)
    test_indices = _stratified_limit(
        np.arange(test_labels.size, dtype=np.int64),
        test_labels,
        test_n,
        split_seed,
    )
    split_sha256 = _hash_arrays(train_indices, validation_indices, test_indices)

    return LIFDatasetBundle(
        spec=spec,
        train_times=bins_to_times(train_bins[train_indices], q, early, late),
        train_labels=train_labels[train_indices],
        validation_times=bins_to_times(
            train_bins[validation_indices], q, early, late
        ),
        validation_labels=train_labels[validation_indices],
        test_times=bins_to_times(test_bins[test_indices], q, early, late),
        test_labels=test_labels[test_indices],
        dataset_sha256=dataset_sha256,
        split_sha256=split_sha256,
        train_indices=train_indices,
        test_indices=test_indices,
        validation_indices=validation_indices,
        num_time_levels=q,
        early=float(early),
        late=float(late),
    )


def dataset_availability() -> dict[str, dict[str, object]]:
    """Return lightweight registry metadata for manifests and diagnostics."""
    return {
        name: {
            "input_dim": spec.input_dim,
            "num_classes": spec.num_classes,
            "num_time_levels": spec.num_time_levels,
            "default_batch": spec.default_batch,
        }
        for name, spec in DATASETS.items()
    }
