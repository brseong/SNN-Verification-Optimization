"""Shared-budget ETTFS bounds over cumulative input/spike signals.

No synaptic time offset; threshold comparison is >=. Affine bias contributes
(t+1)*b to the membrane. Silence is time T, never propagated as a spike.
Conv receptive fields use MCKP, average pooling propagates cumulative bounds.
Floating-point certificates include conservative local gamma_n error margins;
these experimental certificates still require a formal rounding proof.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from snnverify.models.ettfs import Encoding, ETTFSInference, Op, TensorOp, affine_tensor


@dataclass(frozen=True)
class OutputBounds:
    earliest: torch.Tensor
    latest: torch.Tensor
    lower_scores: torch.Tensor
    upper_scores: torch.Tensor

    def proves(self, prediction: int) -> bool:
        target = self.lower_scores[0, prediction]
        indices = torch.arange(self.upper_scores.shape[1], device=target.device)
        lower_indices = indices < prediction
        higher_indices = indices > prediction
        return bool((target > self.upper_scores[0, lower_indices]).all() and (target >= self.upper_scores[0, higher_indices]).all())


def zero_one_knapsack(costs: torch.Tensor, benefits: torch.Tensor, budget: int) -> torch.Tensor:
    """Vectorized exact <= budget 0/1 knapsack; axis zero enumerates inputs.

    For a given cost c, only the largest floor(budget/c) nonnegative benefits
    can occur in an optimum. This avoids a Python loop over image pixels.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    shape = benefits.shape[1:]
    dp = torch.zeros((budget + 1, *shape), device=benefits.device, dtype=benefits.dtype)
    for cost in range(1, budget + 1):
        count = min(budget // cost, benefits.shape[0])
        candidates = torch.where(costs == cost, benefits.clamp_min(0), 0)
        largest = candidates.topk(count, dim=0).values
        cumulative = torch.cat([torch.zeros_like(largest[:1]), largest.cumsum(0)], 0)
        previous = dp.clone()
        for selected in range(1, count + 1):
            total = selected * cost
            dp[total:] = torch.maximum(dp[total:], previous[:-total] + cumulative[selected])
    return dp[budget]


def first_affine_bounds(
    inference: ETTFSInference, values: torch.Tensor, times: torch.Tensor,
    mutable: torch.Tensor, budget: int, operation: TensorOp,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output first-layer knapsack under one total L1 time budget."""
    if operation.weight is None or operation.bias is None:
        raise ValueError("missing affine tensors")
    steps = inference.config.steps
    shape: tuple[int, ...]
    if operation.kind is Op.LINEAR:
        inputs = values.flatten(1).double()
        starts = times.flatten(1)
        changeable = mutable.flatten(1)
        presence = torch.ones_like(starts, dtype=torch.bool)
        weight = operation.weight
        shape = (1, weight.shape[0])
        fan_in = weight.shape[1]
    elif operation.kind is Op.CONV:
        kernel = tuple(operation.weight.shape[2:])
        geometry = dict(kernel_size=kernel, padding=operation.padding, stride=operation.stride)
        inputs = F.unfold(values.double(), **geometry)
        starts = F.unfold(times.double(), **geometry).long()
        changeable = F.unfold(mutable.double(), **geometry).bool()
        # Zero padding is a constant absent input; it never spikes and cannot move.
        presence = F.unfold(torch.ones_like(values, dtype=torch.float64), **geometry).bool()
        weight = operation.weight.flatten(1)
        out_h = (values.shape[-2] + 2 * operation.padding - kernel[0]) // operation.stride + 1
        out_w = (values.shape[-1] + 2 * operation.padding - kernel[1]) // operation.stride + 1
        shape = (1, weight.shape[0], out_h, out_w)
        fan_in = weight.shape[1]
    else:
        raise ValueError("first operation must be linear or convolution")
    if len(values) != 1:
        raise ValueError("bound accepts one sample/subtree")
    input_times = starts[0]
    active = changeable[0]
    voltage_lower: list[torch.Tensor] = []
    voltage_upper: list[torch.Tensor] = []
    for time_index in range(steps):
        if inference.config.encoding is Encoding.TTFS:
            base = ((input_times <= time_index) & presence[0]).double()
        else:
            base = (time_index - input_times + 1).clamp_min(0).double() * inputs[0]
        # contributions input x output x [spatial position]
        contributions = weight.T * base[:, None] if operation.kind is Op.LINEAR else weight.T[:, :, None] * base[:, None, :]
        baseline = contributions.sum(0) + (time_index + 1) * operation.bias.view((-1,) + (1,) * (contributions.ndim - 2))
        if inference.config.encoding is Encoding.TTFS:
            fired = input_times <= time_index
            costs = torch.where(fired, time_index + 1 - input_times, input_times - time_index)
            eligible = active & (~fired | (time_index < steps - 1)) & (costs <= budget)
            delta = weight.T * torch.where(fired, -1, 1)[:, None] if operation.kind is Op.LINEAR else weight.T[:, :, None] * torch.where(fired, -1, 1)[:, None, :]
            eligible_expanded = eligible[:, None] if operation.kind is Op.LINEAR else eligible[:, None, :]
            cost_expanded = costs[:, None] if operation.kind is Op.LINEAR else costs[:, None, :]
            benefit = torch.where(eligible_expanded, delta, 0)
            up = zero_one_knapsack(cost_expanded, benefit, budget)
            down = zero_one_knapsack(cost_expanded, -benefit, budget)
        else:
            # Each input can choose one onset shift, including its zero option.
            # Multiple cost choices for the SAME pixel must share the old DP.
            dp_up = torch.zeros((budget + 1, *baseline.shape), device=values.device, dtype=torch.float64)
            dp_down = torch.zeros_like(dp_up)
            for index in range(input_times.shape[0]):
                previous_up, previous_down = dp_up.clone(), dp_down.clone()
                for displacement in range(-budget, budget + 1):
                    cost = abs(displacement)
                    if cost == 0:
                        continue
                    start = (input_times[index] + displacement).clamp(0, steps - 1)
                    canonical = (start - input_times[index]).abs() == cost
                    changed = (time_index - start + 1).clamp_min(0).double() * inputs[0, index] - base[index]
                    delta = weight[:, index] * changed if operation.kind is Op.LINEAR else weight[:, index, None] * changed[None]
                    valid = active[index] & canonical
                    delta = torch.where(valid, delta, 0)
                    dp_up[cost:] = torch.maximum(dp_up[cost:], previous_up[:-cost] + delta)
                    dp_down[cost:] = torch.maximum(dp_down[cost:], previous_down[:-cost] - delta)
            up, down = dp_up[budget], dp_down[budget]
        absolute = contributions.abs().sum(0) + (time_index + 1) * operation.bias.abs().view((-1,) + (1,) * (contributions.ndim - 2)) + up + down
        error = (4 * fan_in + 16) * torch.finfo(torch.float64).eps * absolute + torch.finfo(torch.float64).tiny
        voltage_lower.append((baseline - down - error).view(shape))
        voltage_upper.append((baseline + up + error).view(shape))
    return torch.stack(voltage_lower), torch.stack(voltage_upper)


def spike_times_bounds(lower: torch.Tensor, upper: torch.Tensor, threshold: float, force_last: bool) -> tuple[torch.Tensor, torch.Tensor]:
    possible = upper >= threshold
    guaranteed = lower >= threshold
    horizon = lower.shape[0]
    earliest = torch.where(possible.any(0), possible.long().argmax(0), horizon)
    latest = torch.where(guaranteed.any(0), guaranteed.long().argmax(0), horizon)
    if force_last:
        earliest = earliest.clamp_max(horizon - 1)
        latest = latest.clamp_max(horizon - 1)
    return earliest, latest


def affine_cumulative_bounds(lower: torch.Tensor, upper: torch.Tensor, operation: TensorOp) -> tuple[torch.Tensor, torch.Tensor]:
    if operation.weight is None or operation.bias is None:
        raise ValueError("missing affine tensors")
    zero_bias = torch.zeros_like(operation.bias)
    positive = TensorOp(operation.kind, operation.weight.clamp_min(0), zero_bias, operation.stride, operation.padding)
    negative = TensorOp(operation.kind, operation.weight.clamp_max(0), zero_bias, operation.stride, operation.padding)
    low = affine_tensor(lower, positive) + affine_tensor(upper, negative)
    high = affine_tensor(upper, positive) + affine_tensor(lower, negative)
    grid = torch.arange(1, lower.shape[0] + 1, device=lower.device, dtype=lower.dtype)
    bias_shape = (1, 1, -1) + ((1, 1) if operation.kind is Op.CONV else ())
    bias = grid.view((-1,) + (1,) * (low.ndim - 1)) * operation.bias.view(bias_shape)
    magnitude = affine_tensor(torch.maximum(lower.abs(), upper.abs()), TensorOp(operation.kind, operation.weight.abs(), zero_bias, operation.stride, operation.padding)) + bias.abs()
    fan_in = math.prod(operation.weight.shape[1:])
    error = (4 * fan_in + 16) * torch.finfo(lower.dtype).eps * magnitude + torch.finfo(lower.dtype).tiny
    return low + bias - error, high + bias + error


@torch.no_grad()
def output_bounds(inference: ETTFSInference, values: torch.Tensor, times: torch.Tensor, mutable: torch.Tensor, budget: int, *, coupled: bool = True) -> OutputBounds:
    config = inference.config
    values, times, mutable = values.to(inference.device), times.to(inference.device), mutable.to(inference.device)
    earliest = latest = torch.empty(0, device=inference.device)
    lower = upper = torch.empty(0, device=inference.device)
    first = True
    for operation in inference.operations:
        if operation.kind is Op.FLATTEN:
            if not first:
                lower, upper = lower.flatten(2), upper.flatten(2)
        elif operation.kind in (Op.LINEAR, Op.CONV):
            if first:
                if coupled:
                    lower, upper = first_affine_bounds(inference, values, times, mutable, budget, operation)
                else:
                    lo_times = torch.where(mutable, (times - budget).clamp_min(0), times)
                    hi_times = torch.where(mutable, (times + budget).clamp_max(config.steps - 1), times)
                    grid = torch.arange(config.steps, device=values.device).view((-1,) + (1,) * values.ndim)
                    if config.encoding is Encoding.TTFS:
                        lower, upper = (grid >= hi_times).double(), (grid >= lo_times).double()
                    else:
                        a = (grid - hi_times + 1).clamp_min(0) * values.double()
                        b = (grid - lo_times + 1).clamp_min(0) * values.double()
                        lower, upper = torch.minimum(a, b), torch.maximum(a, b)
                    if operation.kind is Op.LINEAR:
                        lower, upper = lower.flatten(2), upper.flatten(2)
                    lower, upper = affine_cumulative_bounds(lower, upper, operation)
                first = False
            else:
                lower, upper = affine_cumulative_bounds(lower, upper, operation)
        elif operation.kind is Op.SPIKE:
            earliest, latest = spike_times_bounds(lower, upper, config.threshold, inference.export.force_last)
            grid = torch.arange(config.steps, device=values.device).view((-1,) + (1,) * earliest.ndim)
            lower, upper = (grid >= latest).double(), (grid >= earliest).double()
        elif operation.kind is Op.POOL:
            t, batch = lower.shape[:2]
            shape = (t, batch, lower.shape[2], lower.shape[3] // 2, lower.shape[4] // 2)
            lower = F.avg_pool2d(lower.flatten(0, 1), 2).view(shape)
            upper = F.avg_pool2d(upper.flatten(0, 1), 2).view(shape)
    # Last-bin zero scores are indistinguishable from silence for linspace.
    scores = torch.cat([inference.decoder, torch.zeros(1, device=values.device, dtype=inference.decoder.dtype)])
    return OutputBounds(earliest, latest, scores[latest], scores[earliest])
