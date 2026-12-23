"""Single-convolution-hidden-layer TTFS models for cumulative IF and LIF.

Convolution changes only connectivity and weight sharing: every spatial
location applies the same first-spike neuron to a local receptive field.  No
pooling, bias, batch normalization, or preprocessing outside the existing IF
time-bin protocol is introduced, keeping the trained model suitable for a
future convolution-aware BC-IBP implementation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from snnverify.models.lif_torch import GoeltzLIFLayer, SpikeTimeLayerResult


@dataclass(frozen=True)
class ConvGeometry:
    channels: int
    height: int
    width: int
    out_channels: int
    kernel_size: int
    stride: int

    @property
    def out_height(self) -> int:
        return (self.height - self.kernel_size) // self.stride + 1

    @property
    def out_width(self) -> int:
        return (self.width - self.kernel_size) // self.stride + 1

    @property
    def patch_features(self) -> int:
        return self.channels * self.kernel_size * self.kernel_size

    @property
    def hidden_features(self) -> int:
        return self.out_channels * self.out_height * self.out_width


def geometry_from_stacked_shape(
    input_shape: tuple[int, int], out_channels: int, kernel_size: int, stride: int
) -> ConvGeometry:
    rows, width = input_shape
    if rows % width:
        raise ValueError(f"cannot infer square channels from stacked shape {input_shape}")
    channels = rows // width
    if kernel_size > width or stride <= 0:
        raise ValueError("invalid convolution kernel or stride")
    return ConvGeometry(channels, width, width, out_channels, kernel_size, stride)


def unfold_times(flat_times: torch.Tensor, geometry: ConvGeometry) -> torch.Tensor:
    """Return local spike times as ``(batch, patches, patch_features)``."""
    images = flat_times.reshape(
        flat_times.shape[0], geometry.channels, geometry.height, geometry.width
    ).to(torch.float32)
    patches = F.unfold(images, kernel_size=geometry.kernel_size,
                       stride=geometry.stride)
    return patches.transpose(1, 2).contiguous()


class ConvDeepLIFNetwork(nn.Module):
    """Exact LIF convolution followed by zero or more dense hidden layers."""

    def __init__(self, geometry: ConvGeometry, num_classes: int, *,
                 dense_hidden: tuple[int, ...] | list[int] = (),
                 tau_syn: float = 1.0, threshold: float = 1.0,
                 deadline: float = 10.0) -> None:
        super().__init__()
        self.geometry = geometry
        self.conv = GoeltzLIFLayer(
            geometry.patch_features, geometry.out_channels,
            tau_syn=tau_syn, threshold=threshold, no_spike_time=deadline,
            weight_mean=0.05, weight_std=0.8,
        )
        dims = [geometry.hidden_features, *dense_hidden, num_classes]
        self.dense = nn.ModuleList([
            GoeltzLIFLayer(
                n_in, n_out, tau_syn=tau_syn, threshold=threshold,
                no_spike_time=deadline, weight_mean=0.15, weight_std=0.8,
            )
            for n_in, n_out in zip(dims[:-1], dims[1:])
        ])
        self.dense_hidden = tuple(dense_hidden)
        self.tau_syn = float(tau_syn)

    @property
    def output(self) -> GoeltzLIFLayer:
        return self.dense[-1]

    def forward(self, flat_times: torch.Tensor) -> list[SpikeTimeLayerResult]:
        patches = unfold_times(flat_times, self.geometry)
        batch, locations, features = patches.shape
        hidden_local = self.conv(patches.reshape(batch * locations, features))
        hidden_times = hidden_local.times.reshape(
            batch, locations, self.geometry.out_channels
        ).transpose(1, 2).reshape(batch, -1)
        hidden_spiked = hidden_local.spiked.reshape(
            batch, locations, self.geometry.out_channels
        ).transpose(1, 2).reshape(batch, -1)
        hidden = SpikeTimeLayerResult(hidden_times, hidden_spiked)
        results = [hidden]
        current = hidden
        for layer in self.dense:
            current = layer(current.times, current.spiked)
            results.append(current)
        return results


class ConvLIFNetwork(ConvDeepLIFNetwork):
    """Backward-compatible single-convolution-hidden-layer LIF network."""

    def forward(self, flat_times: torch.Tensor) -> tuple[SpikeTimeLayerResult,
                                                          SpikeTimeLayerResult]:
        results = super().forward(flat_times)
        return results[0], results[-1]


def s4nn_first_spike(voltage: torch.Tensor, q: int, threshold: float) -> torch.Tensor:
    """Apply the original S4NN terminal-fire and one-bin-delay convention."""
    voltage = voltage.clone()
    voltage[..., q - 1] = threshold + 1.0
    crossing = (voltage > threshold).to(voltage.dtype).argmax(dim=-1)
    return (crossing + 1).clamp_max(q - 1).long()


def conv_s4nn_forward(
    flat_bins: torch.Tensor,
    kernel: torch.Tensor,
    output_weight: torch.Tensor,
    geometry: ConvGeometry,
    q: int,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return hidden times, output times, and unfolded input times."""
    patches = unfold_times(flat_bins, geometry).long()  # B,P,K
    arrivals = F.one_hot(patches, num_classes=q).to(kernel.dtype)
    kernel_flat = kernel.reshape(geometry.out_channels, geometry.patch_features)
    hidden_voltage = torch.einsum("ok,bpkt->bopt", kernel_flat, arrivals).cumsum(-1)
    hidden = s4nn_first_spike(hidden_voltage, q, threshold)  # B,O,P
    hidden_flat = hidden.reshape(hidden.shape[0], -1)
    hidden_arrivals = F.one_hot(hidden_flat, num_classes=q).to(output_weight.dtype)
    output_voltage = torch.einsum("ci,bit->bct", output_weight,
                                  hidden_arrivals).cumsum(-1)
    output = s4nn_first_spike(output_voltage, q, threshold)
    return hidden, output, patches


def conv_deep_s4nn_forward(
    flat_bins: torch.Tensor,
    kernel: torch.Tensor,
    dense_weights: list[torch.Tensor],
    geometry: ConvGeometry,
    q: int,
    threshold: float,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Forward a convolution followed by configurable cumulative-IF layers."""
    if not dense_weights:
        raise ValueError("dense_weights must include the output layer")
    patches = unfold_times(flat_bins, geometry).long()
    arrivals = F.one_hot(patches, num_classes=q).to(kernel.dtype)
    kernel_flat = kernel.reshape(geometry.out_channels, geometry.patch_features)
    hidden_voltage = torch.einsum("ok,bpkt->bopt", kernel_flat, arrivals).cumsum(-1)
    hidden = s4nn_first_spike(hidden_voltage, q, threshold).reshape(flat_bins.shape[0], -1)
    results = [hidden]
    current = hidden
    for weight in dense_weights:
        dense_arrivals = F.one_hot(current, num_classes=q).to(weight.dtype)
        voltage = torch.einsum("oi,bit->bot", weight, dense_arrivals).cumsum(-1)
        current = s4nn_first_spike(voltage, q, threshold)
        results.append(current)
    return results, patches


@torch.no_grad()
def s4nn_conv_step(
    flat_bins: torch.Tensor,
    labels: torch.Tensor,
    hidden: torch.Tensor,
    output: torch.Tensor,
    patches: torch.Tensor,
    kernel: torch.Tensor,
    output_weight: torch.Tensor,
    q: int,
    gamma: int,
    lr_kernel: float,
    lr_output: float,
    weight_decay: float,
) -> None:
    """S4NN temporal update with gradients accumulated over shared locations."""
    del flat_bins
    terminal = q - 1
    minimum = output.min(dim=1, keepdim=True).values
    desired = torch.where(
        output - minimum < gamma,
        (minimum + gamma).clamp_max(terminal), output,
    )
    desired.scatter_(1, labels[:, None], minimum)
    dead = torch.full_like(desired, terminal)
    dead.scatter_(1, labels[:, None], max(terminal - gamma, 0))
    desired = torch.where((minimum.squeeze(1) == terminal)[:, None], dead, desired)

    delta_out = (desired - output).to(output_weight.dtype) / max(terminal, 1)
    norm = delta_out.norm(dim=1, keepdim=True).clamp_min(1e-12)
    delta_out = torch.where(norm > 1e-12, delta_out / norm, delta_out)
    hidden_flat = hidden.reshape(hidden.shape[0], -1)
    contributes_out = (
        hidden_flat[:, None, :] < output[:, :, None]
    ).to(output_weight.dtype)
    delta_hidden = torch.einsum(
        "bc,bci,ci->bi", delta_out, contributes_out, output_weight
    )
    gradient_out = torch.einsum(
        "bc,bci->ci", delta_out, contributes_out
    ) / output.shape[0]
    output_weight.sub_(lr_output * gradient_out)
    output_weight.sub_(lr_output * weight_decay * output_weight)

    delta_hidden = delta_hidden.reshape_as(hidden)
    hidden_norm = delta_hidden.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
    delta_hidden = torch.where(
        hidden_norm[:, :, None] > 1e-12,
        delta_hidden / hidden_norm[:, :, None], delta_hidden,
    )
    contributes_kernel = (
        patches[:, None, :, :] < hidden[:, :, :, None]
    ).to(kernel.dtype)
    gradient_kernel = torch.einsum(
        "bop,bopk->ok", delta_hidden, contributes_kernel
    ) / hidden.shape[0]
    kernel.sub_(lr_kernel * gradient_kernel.reshape_as(kernel))
    kernel.sub_(lr_kernel * weight_decay * kernel)


@torch.no_grad()
def s4nn_conv_deep_step(
    labels: torch.Tensor,
    firing_times: list[torch.Tensor],
    patches: torch.Tensor,
    kernel: torch.Tensor,
    dense_weights: list[torch.Tensor],
    geometry: ConvGeometry,
    q: int,
    gamma: int,
    lr_kernel: float,
    lr_dense: float,
    weight_decay: float,
) -> None:
    """S4NN update for a shared convolution and arbitrary dense depth."""
    terminal = q - 1
    output = firing_times[-1]
    minimum = output.min(dim=1, keepdim=True).values
    desired = torch.where(
        output - minimum < gamma,
        (minimum + gamma).clamp_max(terminal), output,
    )
    desired.scatter_(1, labels[:, None], minimum)
    dead = torch.full_like(desired, terminal)
    dead.scatter_(1, labels[:, None], max(terminal - gamma, 0))
    desired = torch.where((minimum.squeeze(1) == terminal)[:, None], dead, desired)
    delta = (desired - output).to(kernel.dtype) / max(terminal, 1)

    # firing_times[0] is the flattened convolution output; weight j maps
    # firing_times[j] to firing_times[j+1].
    for index in range(len(dense_weights) - 1, -1, -1):
        norm = delta.norm(dim=1, keepdim=True).clamp_min(1e-12)
        delta = torch.where(norm > 1e-12, delta / norm, delta)
        pre = firing_times[index]
        post = firing_times[index + 1]
        contributes = (pre[:, None, :] < post[:, :, None]).to(delta.dtype)
        lower_delta = torch.einsum(
            "bo,boi,oi->bi", delta, contributes, dense_weights[index]
        )
        gradient = torch.einsum("bo,boi->oi", delta, contributes) / output.shape[0]
        dense_weights[index].sub_(lr_dense * gradient)
        dense_weights[index].sub_(lr_dense * weight_decay * dense_weights[index])
        delta = lower_delta

    delta = delta.reshape(
        output.shape[0], geometry.out_channels,
        geometry.out_height * geometry.out_width,
    )
    norm = delta.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
    delta = torch.where(norm[:, :, None] > 1e-12, delta / norm[:, :, None], delta)
    hidden_spatial = firing_times[0].reshape_as(delta)
    contributes = (
        patches[:, None, :, :] < hidden_spatial[:, :, :, None]
    ).to(delta.dtype)
    gradient = torch.einsum("bop,bopk->ok", delta, contributes) / output.shape[0]
    kernel.sub_(lr_kernel * gradient.reshape_as(kernel))
    kernel.sub_(lr_kernel * weight_decay * kernel)
