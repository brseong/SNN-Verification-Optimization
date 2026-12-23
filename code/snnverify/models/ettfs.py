"""ETTFS dynamics and trainable MLP/SCNN6/ConvSmall; immutable inference exports.

Reference: external/ETTFS, commit 3bf5f2c. Times are zero based; current
from a spike reaches the next layer in the SAME bin. Bias is per timestep.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import StrEnum
import math
from pathlib import Path
from typing import TypeAlias
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import FunctionCtx

Array: TypeAlias = npt.NDArray[np.float64]
UPSTREAM_COMMIT = "3bf5f2c167c734f81eb2a25459e58a3075f60ba1"
INFERENCE_CONTRACT = "ettfs-reference-twd-paper-argmin-v2"
REFERENCE_ARITHMETIC = "ieee-float32-v1"


@contextmanager
def reference_arithmetic() -> Iterator[None]:
    """Evaluate without TF32; restore the caller's backend settings afterward."""
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(allow_tf32=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


class Encoding(StrEnum):
    TTFS = "ttfs"
    DIRECT = "direct"


class Architecture(StrEnum):
    MLP = "mlp"
    SCNN6 = "scnn6"
    CONVSMALL = "convsmall"  # ERAN ConvSmall-style: two 4x4 stride-2 convs, no BN/pool


class InferenceMode(StrEnum):
    REFERENCE = "reference"  # public code: use_last_fire=1 also in eval
    PAPER = "paper"          # paper: no forced hidden/output spikes in inference


class NeuronExecution(StrEnum):
    EAGER = "eager"
    COMPILED = "compiled"


class WeightSpace(StrEnum):
    LINEAR = "linspace"
    EXPONENTIAL = "logspace"


class Op(StrEnum):
    LINEAR = "linear"
    CONV = "conv"
    POOL = "avg_pool"
    FLATTEN = "flatten"
    SPIKE = "spike"


@dataclass(frozen=True)
class ETTFSConfig:
    input_shape: tuple[int, ...]
    hidden: tuple[int, ...] = (200,)
    classes: int = 10
    steps: int = 5
    threshold: float = 1.0
    beta: float = 2.5
    encoding: Encoding = Encoding.TTFS
    architecture: Architecture = Architecture.MLP
    channels: int = 256
    training_norm: bool = True
    affine: bool = True
    weight_space: WeightSpace = WeightSpace.LINEAR
    weight_base: float = 1.0
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.steps < 2 or any(not math.isfinite(value) or value <= 0 for value in (self.threshold, self.beta, self.temperature, self.weight_base)):
            raise ValueError("invalid horizon, threshold, surrogate beta or temperature")
        if any(d <= 0 for d in (*self.input_shape, *self.hidden, self.classes)):
            raise ValueError("network dimensions must be positive")
        if self.weight_base <= 0 or (self.weight_space is WeightSpace.EXPONENTIAL and self.weight_base <= 1):
            raise ValueError("decoder weights must decrease with time")
        if self.architecture is Architecture.SCNN6 and self.input_shape != (3, 32, 32):
            raise ValueError("SCNN6 requires 3x32x32 inputs")
        if self.architecture is Architecture.CONVSMALL and (len(self.input_shape) != 3 or len(self.hidden) != 1):
            raise ValueError("ConvSmall requires CxHxW inputs and one dense hidden width")

    def to_dict(self) -> dict[str, object]:
        return {key: value.value if isinstance(value, StrEnum) else value for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ETTFSConfig:
        def integer(key: str) -> int:
            value = data[key]
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{key} must be an integer")
            return value

        def number(key: str) -> float:
            value = data[key]
            if not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be numeric")
            return float(value)

        def string(key: str) -> str:
            value = data[key]
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            return value

        def dimensions(key: str) -> tuple[int, ...]:
            value = data[key]
            if not isinstance(value, (list, tuple)) or any(not isinstance(x, int) for x in value):
                raise ValueError(f"{key} must contain integer dimensions")
            return tuple(value)

        def boolean(key: str) -> bool:
            value = data[key]
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be boolean")
            return value

        return cls(input_shape=dimensions("input_shape"), hidden=dimensions("hidden"),
                   classes=integer("classes"), steps=integer("steps"),
                   threshold=number("threshold"), beta=number("beta"),
                   encoding=Encoding(string("encoding")), architecture=Architecture(string("architecture")),
                   channels=integer("channels"), training_norm=boolean("training_norm"),
                   affine=boolean("affine"), weight_space=WeightSpace(string("weight_space")),
                   weight_base=number("weight_base"), temperature=number("temperature"))


class _ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, value: torch.Tensor, beta: float) -> torch.Tensor:
        ctx.save_for_backward(value)
        ctx.beta = beta
        return (value >= 0).to(value)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad / (1 + (ctx.saved_tensors[0] * ctx.beta).square()), None


def _neuron_sequence(currents: torch.Tensor, threshold: float, beta: float, force_last: bool) -> torch.Tensor:
    voltage = torch.zeros_like(currents[0])
    fired = torch.zeros_like(voltage)
    output: list[torch.Tensor] = []
    for current in currents.unbind(0):
        voltage = voltage + current
        spike = _ATan.apply(voltage - threshold, beta) * (1 - fired)
        fired = fired + spike
        voltage = voltage * (1 - spike)
        output.append(spike)
    if force_last:
        output[-1] = output[-1] + 1 - fired
    return torch.stack(output)


class ETTFSNeuron(nn.Module):
    def __init__(self, threshold: float, beta: float, *, execution: NeuronExecution = NeuronExecution.EAGER) -> None:
        super().__init__()
        self.threshold = threshold
        self.beta = beta
        # Compiler selection is fixed at construction; there is one dynamics
        # function and no eager fallback if compilation fails.
        self.execution: Callable[[torch.Tensor, bool], torch.Tensor] = (
            torch.compile(self._evaluate, dynamic=True, fullgraph=True)
            if execution is NeuronExecution.COMPILED else self._evaluate
        )

    def forward(self, currents: torch.Tensor, force_last: bool = True) -> torch.Tensor:
        return self.execution(currents, force_last)

    def _evaluate(self, currents: torch.Tensor, force_last: bool) -> torch.Tensor:
        return _neuron_sequence(currents, self.threshold, self.beta, force_last)


class NormalizedSynapse(nn.Module):
    def __init__(self, weight_shape: tuple[int, ...], config: ETTFSConfig, *, input_layer: bool, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.stride, self.padding = stride, padding
        self.kind = Op.LINEAR if len(weight_shape) == 2 else Op.CONV
        fan_in = math.prod(weight_shape[1:])
        self.variance = (1 if input_layer and config.encoding is Encoding.DIRECT else config.steps) / fan_in
        self.normalize = config.training_norm
        self.affine = config.affine
        if config.training_norm and fan_in < 2:
            raise ValueError("reference weight normalization needs fan_in >= 2")
        self.weight = nn.Parameter(torch.empty(weight_shape))
        self.scale = nn.Parameter(torch.ones(weight_shape[0]), requires_grad=config.affine)
        self.bias = nn.Parameter(torch.zeros(weight_shape[0]), requires_grad=config.affine)
        nn.init.normal_(self.weight, 0, math.sqrt(self.variance))

    def normalized_weight(self) -> torch.Tensor:
        weight = self.weight
        if self.normalize:
            flat = weight.flatten(1)
            weight = ((flat - flat.mean(1, keepdim=True)) / (flat.std(1, keepdim=True) + 1e-5) * math.sqrt(self.variance)).view_as(weight)
        return weight

    def effective(self) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.normalized_weight()
        shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
        if self.affine:
            return weight * self.scale.view(shape), self.bias
        return weight, torch.zeros_like(self.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Upstream applies the learned affine AFTER the autocast synapse. This
        # promotes the membrane input to FP32; folding during AMP training
        # would instead integrate FP16 currents and change threshold crossings.
        weight = self.normalized_weight()
        steps, batch = value.shape[:2]
        if self.kind is Op.LINEAR:
            current = F.linear(value.flatten(0, 1), weight)
            if self.affine:
                current = current * self.scale + self.bias
        else:
            current = F.conv2d(value.flatten(0, 1), weight, stride=self.stride, padding=self.padding)
            if self.affine:
                current = current * self.scale[None, :, None, None] + self.bias[None, :, None, None]
        return current.view(steps, batch, *current.shape[1:])


class TemporalBatchNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        steps, batch = value.shape[:2]
        result = self.bn(value.flatten(0, 1))
        return result.view(steps, batch, *result.shape[1:])


class TemporalPool(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        steps, batch = value.shape[:2]
        result = F.avg_pool2d(value.flatten(0, 1), 2)
        return result.view(steps, batch, *result.shape[1:])


class TemporalFlatten(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.flatten(2)


@dataclass(frozen=True)
class ExportOp:
    kind: Op
    weight: Array | None = None
    bias: Array | None = None
    stride: int = 1
    padding: int = 1


@dataclass(frozen=True)
class ETTFSExport:
    config: ETTFSConfig
    operations: tuple[ExportOp, ...]
    mode: InferenceMode

    @property
    def force_last(self) -> bool:
        return self.mode is InferenceMode.REFERENCE


class ETTFSNetwork(nn.Module):
    def __init__(self, config: ETTFSConfig, *, neuron_execution: NeuronExecution = NeuronExecution.EAGER) -> None:
        super().__init__()
        self.config = config
        operations: list[nn.Module] = []
        if config.architecture is Architecture.MLP:
            operations.append(TemporalFlatten())
            dims = (math.prod(config.input_shape), *config.hidden, config.classes)
            for i, (n_in, n_out) in enumerate(zip(dims, dims[1:])):
                operations.extend([NormalizedSynapse((n_out, n_in), config, input_layer=i == 0), ETTFSNeuron(config.threshold, config.beta, execution=neuron_execution)])
        elif config.architecture is Architecture.CONVSMALL:
            height, width = config.input_shape[1:]
            widths = (config.input_shape[0], config.channels, 2 * config.channels)
            for index, (c_in, c_out) in enumerate(zip(widths, widths[1:])):
                operations.extend([
                    NormalizedSynapse((c_out, c_in, 4, 4), config, input_layer=index == 0, stride=2, padding=1),
                    ETTFSNeuron(config.threshold, config.beta, execution=neuron_execution),
                ])
                height, width = (height - 2) // 2 + 1, (width - 2) // 2 + 1
            operations.append(TemporalFlatten())
            dims = (widths[-1] * height * width, *config.hidden, config.classes)
            for n_in, n_out in zip(dims, dims[1:]):
                operations.extend([NormalizedSynapse((n_out, n_in), config, input_layer=False), ETTFSNeuron(config.threshold, config.beta, execution=neuron_execution)])
        else:
            channels = config.channels
            for block in range(2):
                for index in range(2):
                    first = block == 0 and index == 0
                    operations.extend([
                        NormalizedSynapse((channels, 3 if first else channels, 3, 3), config, input_layer=first),
                        TemporalBatchNorm(channels), ETTFSNeuron(config.threshold, config.beta, execution=neuron_execution),
                    ])
                operations.append(TemporalPool())
            operations.append(TemporalFlatten())
            dims = (channels * 64, channels * 16, config.classes)
            for n_in, n_out in zip(dims, dims[1:]):
                operations.extend([NormalizedSynapse((n_out, n_in), config, input_layer=False), ETTFSNeuron(config.threshold, config.beta, execution=neuron_execution)])
        self.operations = nn.ModuleList(operations)
        self.register_buffer("decoder", decoder_weights(config))

    def encode(self, values: torch.Tensor, onset: torch.Tensor | None = None) -> torch.Tensor:
        grid = torch.arange(self.config.steps, device=values.device).view((-1,) + (1,) * values.ndim)
        if self.config.encoding is Encoding.TTFS:
            return (grid == values.unsqueeze(0)).to(self.decoder.dtype)
        if onset is None:
            return values.unsqueeze(0).expand(self.config.steps, *values.shape)
        return values.unsqueeze(0) * (grid >= onset.unsqueeze(0))

    def spike_sequence(self, values: torch.Tensor, mode: InferenceMode = InferenceMode.REFERENCE, onset: torch.Tensor | None = None) -> torch.Tensor:
        with nullcontext() if self.training else reference_arithmetic():
            result = self.encode(values, onset)
            force = self.training or mode is InferenceMode.REFERENCE
            for operation in self.operations:
                if isinstance(operation, ETTFSNeuron):
                    result = operation(result, force)
                else:
                    result = operation(result)
            return result

    def forward(self, values: torch.Tensor, mode: InferenceMode = InferenceMode.REFERENCE, onset: torch.Tensor | None = None) -> torch.Tensor:
        spikes = self.spike_sequence(values, mode, onset)
        decoder = self.decoder if self.training else inference_decoder(self.config, mode).to(spikes)
        return (spikes * decoder[:, None, None]).sum(0)

    def export(self, mode: InferenceMode = InferenceMode.REFERENCE) -> ETTFSExport:
        if self.training:
            raise ValueError("export requires eval() so BatchNorm statistics are fixed")
        output: list[ExportOp] = []
        for layer in self.operations:
            if isinstance(layer, NormalizedSynapse):
                weight, bias = layer.effective()
                output.append(ExportOp(layer.kind, weight.detach().cpu().double().numpy(), bias.detach().cpu().double().numpy(), layer.stride, layer.padding))
            elif isinstance(layer, TemporalBatchNorm):
                previous = output.pop()
                bn = layer.bn
                scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().cpu().double().numpy()
                offset = (bn.bias - bn.running_mean * bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().cpu().double().numpy()
                if previous.weight is None or previous.bias is None:
                    raise ValueError("BatchNorm must follow a synapse")
                output.append(ExportOp(previous.kind, previous.weight * scale.reshape((-1,) + (1,) * (previous.weight.ndim - 1)), previous.bias * scale + offset, previous.stride, previous.padding))
            elif isinstance(layer, ETTFSNeuron):
                output.append(ExportOp(Op.SPIKE))
            elif isinstance(layer, TemporalPool):
                output.append(ExportOp(Op.POOL))
            elif isinstance(layer, TemporalFlatten):
                output.append(ExportOp(Op.FLATTEN))
            else:
                raise TypeError(f"unsupported export layer {type(layer)}")
        if any(op.weight is not None and not np.isfinite(op.weight).all() or op.bias is not None and not np.isfinite(op.bias).all() for op in output):
            raise FloatingPointError("exported synapses contain non-finite parameters")
        return ETTFSExport(self.config, tuple(output), mode)


def decoder_weights(config: ETTFSConfig) -> torch.Tensor:
    if config.weight_space is WeightSpace.LINEAR:
        return torch.linspace(config.weight_base, 0, config.steps) / config.temperature
    return torch.logspace(0, 1 - config.steps, config.steps, base=config.weight_base) / config.temperature


def inference_decoder(config: ETTFSConfig, mode: InferenceMode) -> torch.Tensor:
    if mode is InferenceMode.PAPER:
        # Positive for every actual spike, zero for silence: argmax is exactly
        # argmin(first-spike time) with silence at T, as paper Eq. 21 requires.
        return torch.arange(config.steps, 0, -1, dtype=torch.float32)
    return decoder_weights(config)


def first_spikes_numpy(currents: Array, threshold: float, force_last: bool) -> Array:
    voltage = np.cumsum(currents, axis=0)
    crossing = voltage >= threshold
    any_spike = crossing.any(axis=0)
    times = np.where(any_spike, crossing.argmax(axis=0), currents.shape[0])
    if force_last:
        times = np.minimum(times, currents.shape[0] - 1)
    return (np.arange(currents.shape[0]).reshape((-1,) + (1,) * times.ndim) == times).astype(np.float64)


def affine_numpy(value: Array, operation: ExportOp) -> Array:
    if operation.weight is None or operation.bias is None:
        raise ValueError("missing affine tensors")
    if operation.kind is Op.LINEAR:
        return value @ operation.weight.T + operation.bias
    pad, stride = operation.padding, operation.stride
    kh, kw = operation.weight.shape[2:]
    padded = np.pad(value, ((0, 0), (0, 0), (0, 0), (pad, pad), (pad, pad)))
    t, batch, _, height, width = value.shape
    height, width = (height + 2 * pad - kh) // stride + 1, (width + 2 * pad - kw) // stride + 1
    result = np.zeros((t, batch, operation.weight.shape[0], height, width))
    for row in range(kh):
        for column in range(kw):
            window = padded[..., row:row + stride * (height - 1) + 1:stride, column:column + stride * (width - 1) + 1:stride]
            result += np.einsum("tbchw,oc->tbohw", window, operation.weight[:, :, row, column], optimize=True)
    return result + operation.bias[None, None, :, None, None]


def forward_numpy(export: ETTFSExport, values: Array, onset: npt.NDArray[np.int64] | None = None) -> tuple[Array, tuple[Array, ...]]:
    config = export.config
    grid = np.arange(config.steps).reshape((-1,) + (1,) * values.ndim)
    if config.encoding is Encoding.TTFS:
        result = (grid == values[None]).astype(np.float64)
    else:
        result = np.broadcast_to(values[None], (config.steps, *values.shape)).copy()
        if onset is not None:
            result *= grid >= onset[None]
    spikes: list[Array] = []
    for operation in export.operations:
        if operation.kind in (Op.LINEAR, Op.CONV):
            result = affine_numpy(result, operation)
        elif operation.kind is Op.SPIKE:
            result = first_spikes_numpy(result, config.threshold, export.force_last)
            spikes.append(result)
        elif operation.kind is Op.FLATTEN:
            result = result.reshape(config.steps, values.shape[0], -1)
        elif operation.kind is Op.POOL:
            t, b, c, h, w = result.shape
            result = result.reshape(t, b, c, h // 2, 2, w // 2, 2).mean(axis=(4, 6))
    decoder = inference_decoder(config, export.mode).double().numpy()
    return (result * decoder[:, None, None]).sum(0), tuple(spikes)


def load_checkpoint(path: Path, device: torch.device) -> tuple[ETTFSNetwork, dict[str, object]]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format") != "ettfs-v1" or saved.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError("not a pinned ETTFS checkpoint; S4NN weights cannot be reused")
    config = ETTFSConfig.from_dict(saved["config"])
    model = ETTFSNetwork(config).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved


@dataclass(frozen=True)
class TensorOp:
    kind: Op
    weight: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    stride: int = 1
    padding: int = 1


class ETTFSInference:
    """Fixed fused synapses, no BatchNorm or training normalization in execution."""
    def __init__(self, export: ETTFSExport, device: torch.device) -> None:
        self.export = export
        self.config = export.config
        self.device = device
        self.operations = tuple(TensorOp(op.kind,
            None if op.weight is None else torch.as_tensor(op.weight, dtype=torch.float64, device=device),
            None if op.bias is None else torch.as_tensor(op.bias, dtype=torch.float64, device=device), op.stride, op.padding) for op in export.operations)
        self.decoder = inference_decoder(export.config, export.mode).to(device=device, dtype=torch.float64)

    def encode(self, values: torch.Tensor, onset: torch.Tensor | None = None) -> torch.Tensor:
        grid = torch.arange(self.config.steps, device=self.device).view((-1,) + (1,) * values.ndim)
        if self.config.encoding is Encoding.TTFS:
            return (grid == values.unsqueeze(0)).double()
        result = values.double().unsqueeze(0).expand(self.config.steps, *values.shape)
        return result if onset is None else result * (grid >= onset.unsqueeze(0))

    def forward(self, values: torch.Tensor, onset: torch.Tensor | None = None) -> torch.Tensor:
        result = self.encode(values, onset)
        for operation in self.operations:
            if operation.kind in (Op.LINEAR, Op.CONV):
                result = affine_tensor(result, operation)
            elif operation.kind is Op.SPIKE:
                result = first_spikes_tensor(result.cumsum(0), self.config.threshold, self.export.force_last)
            elif operation.kind is Op.FLATTEN:
                result = result.flatten(2)
            elif operation.kind is Op.POOL:
                t, b = result.shape[:2]
                result = F.avg_pool2d(result.flatten(0, 1), 2).view(t, b, result.shape[2], result.shape[3] // 2, result.shape[4] // 2)
        return (result * self.decoder[:, None, None]).sum(0)


def affine_tensor(value: torch.Tensor, operation: TensorOp) -> torch.Tensor:
    if operation.weight is None or operation.bias is None:
        raise ValueError("missing affine tensors")
    if operation.kind is Op.LINEAR:
        return F.linear(value, operation.weight, operation.bias)
    t, b = value.shape[:2]
    result = F.conv2d(value.flatten(0, 1), operation.weight, operation.bias, stride=operation.stride, padding=operation.padding)
    return result.view(t, b, *result.shape[1:])


def first_spikes_tensor(voltage: torch.Tensor, threshold: float, force_last: bool) -> torch.Tensor:
    crossing = voltage >= threshold
    times = torch.where(crossing.any(0), crossing.long().argmax(0), voltage.shape[0])
    if force_last:
        times = times.clamp_max(voltage.shape[0] - 1)
    grid = torch.arange(voltage.shape[0], device=voltage.device).view((-1,) + (1,) * times.ndim)
    return (grid == times).to(voltage)



def load_fused(path: Path, device: torch.device) -> ETTFSInference:
    """Load the inference-only artifact, which has no normalization modules."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format") != "ettfs-fused-v1" or saved.get("upstream_commit") != UPSTREAM_COMMIT or saved.get("inference_contract") != INFERENCE_CONTRACT:
        raise ValueError("not a pinned ETTFS fused artifact")
    config = ETTFSConfig.from_dict(saved["config"])
    mode = InferenceMode(saved["mode"])
    operations: list[ExportOp] = []
    for item in saved["operations"]:
        kind = Op(item["kind"])
        weight, bias = item["weight"], item["bias"]
        if kind in {Op.LINEAR, Op.CONV}:
            if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
                raise ValueError("missing fused weight/bias tensors")
            expected_rank = 2 if kind is Op.LINEAR else 4
            if weight.ndim != expected_rank or bias.shape != (weight.shape[0],):
                raise ValueError("invalid fused synapse shape")
            if not bool(torch.isfinite(weight).all() and torch.isfinite(bias).all()):
                raise ValueError("fused parameters must be finite")
            stride, padding = item.get("stride", 1), item.get("padding", 1)
            if not isinstance(stride, int) or not isinstance(padding, int) or stride < 1 or padding < 0:
                raise ValueError("invalid convolution stride/padding")
            operations.append(ExportOp(kind, weight.double().numpy(), bias.double().numpy(), stride, padding))
        else:
            if weight is not None or bias is not None:
                raise ValueError("non-synaptic operation cannot have parameters")
            operations.append(ExportOp(kind))
    if not operations or operations[-1].kind is not Op.SPIKE:
        raise ValueError("fused ETTFS graph must end in a spike layer")
    return ETTFSInference(ETTFSExport(config, tuple(operations), mode), device)
