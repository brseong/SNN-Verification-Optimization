"""TIME_SHIFT firing-time planes and backward CROWN for ETTFS multilayer perceptrons.

Paper-mode ETTFS inference with first-spike input coding is a cumulative IF
network with a per-instant bias, a threshold that fires on equality, and
same-bin transmission. A silent neuron has time ``steps`` and contributes
nothing downstream; the decoder picks the earliest output with lowest-index
ties. Only an independent box of integer input times is supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from snnverify.models.ettfs import Architecture, Encoding, ETTFSExport, InferenceMode, Op
from snnverify.verification.if_affine import (
    AffineBoundSide, IFTimeDomain, _FloatLayer, _FloatPlanes, _backward_float, _fit_time_shift_batch, _float_choose,
    _float_support, time_shift_box,
)


@dataclass(frozen=True)
class ETTFSAffineCertificate:
    box_proved: bool
    crown_proved: bool
    box_margins: tuple[int, ...]          # competitor earliest minus predicted latest, box intervals only
    crown_margins: tuple[float, ...]      # back-substituted lower bound of the same difference
    box_intervals: tuple[tuple[np.ndarray, np.ndarray], ...]
    crown_intervals: tuple[tuple[np.ndarray, np.ndarray], ...]


def dense_layers(export: ETTFSExport) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Weights and biases of a paper-mode first-spike multilayer perceptron."""
    config = export.config
    if (export.mode is not InferenceMode.PAPER or config.encoding is not Encoding.TTFS
            or config.architecture is not Architecture.MLP):
        raise ValueError("ETTFS affine bounds support paper-mode first-spike perceptrons")
    operations = tuple(operation for operation in export.operations if operation.kind is not Op.FLATTEN)
    kinds = tuple(operation.kind for operation in operations)
    if not kinds or kinds != (Op.LINEAR, Op.SPIKE) * (len(kinds) // 2):
        raise ValueError(f"unexpected ETTFS perceptron operations: {kinds}")
    layers = []
    for operation in operations[::2]:
        if operation.weight is None or operation.bias is None:
            raise ValueError("missing ETTFS perceptron tensors")
        layers.append((np.asarray(operation.weight, dtype=np.float64), np.asarray(operation.bias, dtype=np.float64)))
    return tuple(layers)


def firing_times(layers: Sequence[tuple[np.ndarray, np.ndarray]], times: np.ndarray, threshold: float,
                 steps: int) -> list[np.ndarray]:
    """Reference integer execution; ``times`` holds one input time per pixel."""
    result, current = [], np.asarray(times)
    grid = np.arange(steps)
    for weight, bias in layers:
        arrived = (current[None, :] <= grid[:, None]).astype(np.float64)
        voltage = arrived @ weight.T + (grid[:, None] + 1) * bias[None, :]
        crossing = voltage >= threshold
        current = np.where(crossing.any(axis=0), crossing.argmax(axis=0), steps)
        result.append(current)
    return result


def verify_ettfs_time_shift(layers: Sequence[tuple[np.ndarray, np.ndarray]], domain: IFTimeDomain,
                            prediction: int, *, threshold: float, steps: int) -> ETTFSAffineCertificate:
    if domain.terminal != steps - 1:
        raise ValueError("ETTFS input times end at the last bin")
    lower = np.asarray(domain.lower, dtype=np.float64)
    upper = np.asarray(domain.upper, dtype=np.float64)
    box_lower, box_upper = lower, upper
    history: list[_FloatLayer] = []
    box_intervals, crown_intervals = [], []
    for weight, bias in layers:
        rows = len(weight)
        # Box propagation uses the same rounding guards as the planes.
        box_lower, box_upper = time_shift_box(weight, box_lower, box_upper, threshold, steps, 0, bias=bias, strict=False)
        box_intervals.append((box_lower, box_upper))
        local = _fit_time_shift_batch(weight, lower, upper, threshold, steps, 0, bias=bias, strict=False)
        units = np.eye(rows)
        for _ in range(2):
            trial = history + [local]
            minimum = np.maximum(0, np.ceil(_float_support(
                domain, _backward_float(trial, units, AffineBoundSide.LOWER, None), AffineBoundSide.LOWER)))
            maximum = np.minimum(steps, np.floor(_float_support(
                domain, _backward_float(trial, units, AffineBoundSide.UPPER, None), AffineBoundSide.UPPER)))
            minimum, maximum = np.maximum(minimum, box_lower), np.minimum(maximum, box_upper)
            if np.any(minimum > maximum):
                raise ArithmeticError("inconsistent ETTFS firing-time bounds")
            local = _fit_time_shift_batch(weight, lower, upper, threshold, steps, 0, (minimum, maximum),
                                          bias=bias, strict=False)
        fixed = minimum == maximum
        constant = _FloatPlanes(np.zeros_like(weight), minimum.copy())
        local = _FloatLayer(_float_choose(fixed, constant, local.lower), _float_choose(fixed, constant, local.upper), upper)
        history.append(local)
        crown_intervals.append((minimum, maximum))
        lower, upper = minimum, maximum
    count = len(layers[-1][0])
    if not 0 <= prediction < count:
        raise ValueError("invalid baseline prediction")
    specifications = np.eye(count)
    specifications[:, prediction] -= 1
    margins = _float_support(domain, _backward_float(history, specifications, AffineBoundSide.LOWER, None),
                             AffineBoundSide.LOWER)
    required = [int(index < prediction) for index in range(count)]
    box = [int(box_lower[index] - box_upper[prediction]) for index in range(count)]
    interval = [int(lower[index] - upper[prediction]) for index in range(count)]
    crown = [max(float(value), float(gap)) for value, gap in zip(margins, interval)]
    others = [index for index in range(count) if index != prediction]
    return ETTFSAffineCertificate(
        all(box[index] >= required[index] for index in others),
        all(np.ceil(crown[index]) >= required[index] for index in others),
        tuple(box), tuple(crown), tuple(box_intervals), tuple(crown_intervals))
