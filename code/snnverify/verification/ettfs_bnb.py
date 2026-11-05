"""Finite-domain verification with ETTFS bounds and exact witness replay."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import math
import time

import torch

from snnverify.models.ettfs import Encoding, ETTFSInference, ETTFSNetwork, InferenceMode
from snnverify.verification.ettfs_bounds import output_bounds
from snnverify.verification.protocol import LIFMethod, LIFVerdict


@dataclass(frozen=True)
class TimeMove:
    pixel: int
    time: int
    cost: int


def witness_from_payload(value: object) -> tuple[TimeMove, ...]:
    """Validate the serialized witness before using it as a search hint."""
    if not isinstance(value, list):
        raise ValueError("witness must be an array")
    moves: list[TimeMove] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("witness move must be an object")
        pixel, time_index, cost = item.get("pixel"), item.get("time"), item.get("cost")
        if not isinstance(pixel, int) or isinstance(pixel, bool) or not isinstance(time_index, int) or isinstance(time_index, bool) or not isinstance(cost, int) or isinstance(cost, bool):
            raise ValueError("witness coordinates and costs must be integers")
        moves.append(TimeMove(pixel, time_index, cost))
    return tuple(moves)


@dataclass
class ETTFSResult:
    verdict: LIFVerdict
    prediction: int
    seconds: float
    exact_forwards: int = 0
    bound_calls: int = 0
    prunes: int = 0
    completed: bool = False
    witness: list[TimeMove] = field(default_factory=list)
    witness_prediction: int | None = None
    numerical_disagreements: int = 0
    # Pruning statistics. Depth is the number of committed moves at the node;
    # budget is the remaining L1 time budget that the bound covered.
    nodes: int = 0
    leaves: int = 0
    max_depth: int = 0
    root_certified: bool = False
    bound_seconds: float = 0.0
    bound_calls_by_depth: dict[int, int] = field(default_factory=dict)
    prunes_by_depth: dict[int, int] = field(default_factory=dict)
    bound_calls_by_budget: dict[int, int] = field(default_factory=dict)
    prunes_by_budget: dict[int, int] = field(default_factory=dict)


def pixel_moves(baseline: torch.Tensor, lower_pixel: int, budget: int, steps: int) -> Iterator[TimeMove]:
    """Cheapest unique clipped shifts, ascending cost then pixel then target."""
    starts = baseline.flatten().cpu().tolist()
    for cost in range(1, budget + 1):
        for pixel in range(lower_pixel, len(starts)):
            origin = int(starts[pixel])
            for target in (origin - cost, origin + cost):
                if 0 <= target < steps:
                    yield TimeMove(pixel, target, cost)


@torch.no_grad()
def verify(
    inference: ETTFSInference, values: torch.Tensor, delta: int,
    *, method: LIFMethod = LIFMethod.BNB_COUPLED, timeout: float | None = 300,
    batch_size: int = 128, original: ETTFSNetwork | None = None,
    witness_hint: Sequence[TimeMove] = (),
) -> ETTFSResult:
    """Verify the finite threat set; ``timeout=None`` disables the deadline."""
    if delta < 0 or (timeout is not None and (not math.isfinite(timeout) or timeout <= 0)) or batch_size <= 0:
        raise ValueError("invalid budget, timeout or batch size")
    if method not in {LIFMethod.BNB_COUPLED, LIFMethod.BNB_UNCOUPLED, LIFMethod.EXHAUSTIVE, LIFMethod.BCIBP_ROOT}:
        raise ValueError("unsupported ETTFS method")
    started = time.monotonic()
    values = values.to(inference.device)
    if len(values) != 1:
        raise ValueError("verification requires one sample")
    baseline_times = values.long() if inference.config.encoding is Encoding.TTFS else torch.zeros_like(values, dtype=torch.long)

    def classify(times: torch.Tensor) -> torch.Tensor:
        if inference.config.encoding is Encoding.TTFS:
            return inference.forward(times).argmax(1)
        return inference.forward(values.expand(len(times), *values.shape[1:]), times).argmax(1)

    prediction = int(classify(baseline_times)[0])
    result = ETTFSResult(LIFVerdict.UNKNOWN, prediction, 0, exact_forwards=1)

    def replay_original(times: torch.Tensor) -> int:
        if original is None:
            return int(classify(times)[0])
        if inference.config.encoding is Encoding.TTFS:
            return int(original(times, inference.export.mode).argmax(1)[0])
        return int(original(values.float(), inference.export.mode, times).argmax(1)[0])

    if replay_original(baseline_times) != prediction:
        result.verdict = LIFVerdict.NUMERICAL_UNKNOWN
        result.numerical_disagreements = 1
        result.seconds = time.monotonic() - started
        return result
    if delta == 0:
        result.verdict, result.completed = LIFVerdict.ROBUST, True
        result.seconds = time.monotonic() - started
        return result

    if witness_hint and method is not LIFMethod.BCIBP_ROOT:
        candidate = baseline_times.clone()
        pixels: set[int] = set()
        cost = 0
        for move in witness_hint:
            if move.pixel in pixels or not 0 <= move.pixel < candidate.numel() or not 0 <= move.time < inference.config.steps or move.cost <= 0:
                raise ValueError("invalid witness hint coordinates")
            actual_cost = abs(int(baseline_times.flatten()[move.pixel]) - move.time)
            if actual_cost != move.cost:
                raise ValueError("witness hint cost differs from the actual time shift")
            pixels.add(move.pixel)
            cost += actual_cost
            candidate.flatten()[move.pixel] = move.time
        if cost > delta:
            raise ValueError("witness hint exceeds the verification budget")
        hinted_prediction = int(classify(candidate)[0])
        result.exact_forwards += 1
        if hinted_prediction != prediction:
            original_prediction = replay_original(candidate)
            if original_prediction == hinted_prediction:
                result.verdict = LIFVerdict.NOT_ROBUST
                result.witness = list(witness_hint)
                result.witness_prediction = original_prediction
            else:
                result.verdict = LIFVerdict.NUMERICAL_UNKNOWN
                result.numerical_disagreements = 1
            result.seconds = time.monotonic() - started
            return result

    def certificate(times: torch.Tensor, lower_pixel: int, budget: int, depth: int) -> bool:
        mask = torch.zeros_like(times, dtype=torch.bool).flatten()
        mask[lower_pixel:] = True
        result.bound_calls += 1
        result.bound_calls_by_depth[depth] = result.bound_calls_by_depth.get(depth, 0) + 1
        result.bound_calls_by_budget[budget] = result.bound_calls_by_budget.get(budget, 0) + 1
        bound_started = time.monotonic()
        bounds = output_bounds(inference, values, times, mask.view_as(times), budget, coupled=method is not LIFMethod.BNB_UNCOUPLED)
        proved = bounds.proves(prediction)
        result.bound_seconds += time.monotonic() - bound_started
        if proved:
            result.prunes += 1
            result.prunes_by_depth[depth] = result.prunes_by_depth.get(depth, 0) + 1
            result.prunes_by_budget[budget] = result.prunes_by_budget.get(budget, 0) + 1
            result.root_certified |= depth == 0
        return proved

    if method is LIFMethod.BCIBP_ROOT:
        proved = certificate(baseline_times, 0, delta, 0)
        result.verdict = LIFVerdict.ROBUST if proved else LIFVerdict.UNKNOWN
        result.completed = proved
        result.seconds = time.monotonic() - started
        return result

    def expired() -> bool:
        return timeout is not None and time.monotonic() - started >= timeout

    def visit(times: torch.Tensor, lower_pixel: int, budget: int, moves: list[TimeMove]) -> bool:
        if expired():
            result.verdict = LIFVerdict.TIMEOUT
            return False
        result.nodes += 1
        result.max_depth = max(result.max_depth, len(moves))
        if budget == 0 or lower_pixel >= times.numel():
            result.leaves += 1
            return True
        if method is not LIFMethod.EXHAUSTIVE and certificate(times, lower_pixel, budget, len(moves)):
            return True
        if expired():
            result.verdict = LIFVerdict.TIMEOUT
            return False
        # Check finite children in batches, then recurse in canonical pixel order.
        pending: list[TimeMove] = []

        def check_batch(children: list[TimeMove]) -> bool:
            repeated = times.expand(len(children), *times.shape[1:]).clone()
            for row, move in enumerate(children):
                repeated[row].flatten()[move.pixel] = move.time
            predictions = classify(repeated)
            result.exact_forwards += len(children)
            for row, move in enumerate(children):
                candidate = repeated[row:row + 1]
                if int(predictions[row]) != prediction:
                    original_pred = replay_original(candidate)
                    if original_pred != int(predictions[row]):
                        result.numerical_disagreements += 1
                        result.verdict = LIFVerdict.NUMERICAL_UNKNOWN
                        return False
                    result.verdict = LIFVerdict.NOT_ROBUST
                    result.witness = [*moves, move]
                    result.witness_prediction = original_pred
                    return False
            for row, move in enumerate(children):
                if not visit(repeated[row:row + 1], move.pixel + 1, budget - move.cost, [*moves, move]):
                    return False
            return True

        for move in pixel_moves(baseline_times, lower_pixel, budget, inference.config.steps):
            pending.append(move)
            if len(pending) == batch_size:
                if not check_batch(pending):
                    return False
                pending = []
                if expired():
                    result.verdict = LIFVerdict.TIMEOUT
                    return False
        return not pending or check_batch(pending)

    if visit(baseline_times.clone(), 0, delta, []):
        result.verdict, result.completed = LIFVerdict.ROBUST, True
    result.seconds = time.monotonic() - started
    return result
