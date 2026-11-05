"""Complete layer-exact bounds (LIF-CLEB) for budgets Delta <= 2.

The finite IF-bin perturbation domain is enumerated canonically in batches.
Every candidate is evaluated by the analytical continuous-time first-spike
forward, including every hidden layer.  Consequently the recorded extrema
are exact over the finite threat set and form an oracle for BC-IBP/BnB.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Iterator, Sequence

import numpy as np
import torch

from snnverify.models.lif_torch import GoeltzLIFNetwork
from snnverify.verification.lif_bnb import LIFModelSpec, LIFThreatSpec
from snnverify.verification.lif_bounds import canonical_shift_options
from snnverify.verification.protocol import LIFBackend, LIFVerdict
from snnverify.models.lif_numpy import LIFLayerForwardResult, lif_ttfs_forward_batch


@dataclass
class LIFCLEBLayer:
    minimum_time: list[float]
    maximum_time: list[float]
    possibly_spiked: list[bool]
    always_spiked: list[bool]


@dataclass
class LIFCLEBResult:
    verdict: LIFVerdict
    baseline_prediction: int
    candidates: int
    elapsed_s: float
    layers: list[LIFCLEBLayer]
    witness: dict[str, object] | None
    backend: LIFBackend
    numerical_tolerance: float
    enumeration_complete: bool

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["verdict"] = self.verdict.value
        result["backend"] = self.backend.value
        return result


def _nonzero_options(
    baseline: np.ndarray,
    threat: LIFThreatSpec,
) -> list[list[tuple[int, int, float]]]:
    return [
        [option for option in canonical_shift_options(
            value, threat.budget, threat.shift_step,
            threat.input_min, threat.input_max,
        ) if option[0] != 0]
        for value in baseline
    ]


def canonical_perturbation_batches(
    input_times: np.ndarray,
    threat: LIFThreatSpec,
    *,
    batch_size: int = 256,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield each unique canonical perturbation exactly once for Delta <= 2."""
    if threat.budget not in {0, 1, 2}:
        raise ValueError("LIF-CLEB supports only Delta <= 2")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    baseline = np.asarray(input_times, dtype=np.float64).reshape(-1)
    options = _nonzero_options(baseline, threat)
    time_rows: list[np.ndarray] = []
    shift_rows: list[np.ndarray] = []

    def add(changes: Sequence[tuple[int, int, float]]) -> Iterator[
        tuple[np.ndarray, np.ndarray]
    ]:
        row = baseline.copy()
        shifts = np.zeros(baseline.size, dtype=np.int16)
        for index, shift, value in changes:
            row[index] = value
            shifts[index] = shift
        time_rows.append(row)
        shift_rows.append(shifts)
        if len(time_rows) >= batch_size:
            yield np.asarray(time_rows), np.asarray(shift_rows)
            time_rows.clear()
            shift_rows.clear()

    yield from add(())
    if threat.budget >= 1:
        for index, choices in enumerate(options):
            for shift, cost, value in choices:
                if cost <= threat.budget:
                    yield from add(((index, shift, value),))
    if threat.budget == 2:
        for left in range(baseline.size):
            unit_left = [value for value in options[left] if value[1] == 1]
            if not unit_left:
                continue
            for right in range(left + 1, baseline.size):
                unit_right = [value for value in options[right] if value[1] == 1]
                for left_option in unit_left:
                    for right_option in unit_right:
                        yield from add((
                            (left, left_option[0], left_option[2]),
                            (right, right_option[0], right_option[2]),
                        ))
    if time_rows:
        yield np.asarray(time_rows), np.asarray(shift_rows)


def lif_cleb(
    model: LIFModelSpec,
    input_times: np.ndarray,
    threat: LIFThreatSpec,
    *,
    backend: LIFBackend = LIFBackend.NUMPY,
    device: str | None = None,
    batch_size: int = 256,
    numerical_tolerance: float = 1e-9,
    timeout_s: float = 300.0,
) -> LIFCLEBResult:
    if not isinstance(backend, LIFBackend):
        raise ValueError("backend must be numpy or torch")
    baseline = np.asarray(input_times, dtype=np.float64).reshape(-1)
    if baseline.size != model.dims[0]:
        raise ValueError("input dimension does not match model")
    if not np.isfinite(baseline).all():
        raise ValueError("input times must be finite")
    if threat.budget > 2:
        raise ValueError("LIF-CLEB supports only Delta <= 2")
    started = time.perf_counter()
    deadline = started + timeout_s
    layer_min = [np.full(weight.shape[0], np.inf) for weight in model.weights]
    layer_max = [np.full(weight.shape[0], -np.inf) for weight in model.weights]
    layer_any = [np.zeros(weight.shape[0], dtype=bool) for weight in model.weights]
    layer_all = [np.ones(weight.shape[0], dtype=bool) for weight in model.weights]
    exact_model = None
    target = None
    if backend is LIFBackend.TORCH:
        target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        exact_model = GoeltzLIFNetwork(
            list(model.dims), tau_syn=model.tau, threshold=model.threshold,
            no_spike_time=model.no_spike_time,
        ).to(target, dtype=torch.float64).eval()
        with torch.no_grad():
            for layer, weight in zip(exact_model.layers, model.weights):
                layer.weight.copy_(torch.as_tensor(weight, dtype=torch.float64, device=target))

    baseline_prediction: int | None = None
    candidate_count = 0
    witness = None
    numerical_seen = False
    verdict = LIFVerdict.ROBUST
    enumeration_complete = True
    for candidate_times, shifts in canonical_perturbation_batches(
        baseline, threat, batch_size=batch_size
    ):
        if time.perf_counter() >= deadline:
            enumeration_complete = False
            verdict = LIFVerdict.NOT_ROBUST if witness is not None else LIFVerdict.TIMEOUT
            break
        results: list[LIFLayerForwardResult] = []
        if exact_model is None:
            predictions = np.asarray(lif_ttfs_forward_batch(
                model.weights, candidate_times, tau_syn=model.tau,
                threshold=model.threshold, no_spike_time=model.no_spike_time,
                layer_results_return=results,
            )).reshape(-1)
            batch_times = [np.asarray(result.times) for result in results]
            batch_spiked = [np.asarray(result.spiked) for result in results]
        else:
            with torch.no_grad():
                torch_results = exact_model(torch.as_tensor(
                    candidate_times, dtype=torch.float64, device=target
                ))
            predictions = torch_results[-1].times.argmin(dim=1).cpu().numpy()
            batch_times = [value.times.cpu().numpy() for value in torch_results]
            batch_spiked = [value.spiked.cpu().numpy() for value in torch_results]

        for index, (times, spiked) in enumerate(zip(batch_times, batch_spiked)):
            layer_min[index] = np.minimum(layer_min[index], times.min(axis=0))
            layer_max[index] = np.maximum(layer_max[index], times.max(axis=0))
            layer_any[index] |= spiked.any(axis=0)
            layer_all[index] &= spiked.all(axis=0)
        if baseline_prediction is None:
            baseline_prediction = int(predictions[0])
        output_times = batch_times[-1]
        ordered_outputs = np.sort(output_times, axis=1)
        margins = (
            ordered_outputs[:, 1] - ordered_outputs[:, 0]
            if ordered_outputs.shape[1] >= 2
            else np.full(candidate_times.shape[0], np.inf)
        )
        all_terminal = np.all(output_times == model.no_spike_time, axis=1)
        near_tie = (margins <= numerical_tolerance) & ~all_terminal
        numerical_seen |= bool(np.any(near_tie))
        changed = np.flatnonzero(predictions != baseline_prediction)
        candidate_count += candidate_times.shape[0]
        for changed_row in changed:
            row = int(changed_row)
            margin = float(margins[row])
            if not near_tie[row] and witness is None:
                shift = shifts[row].astype(int)
                witness = {
                    "shift_vector": shift.tolist(),
                    "sparse_shifts": {
                        str(index): int(value)
                        for index, value in enumerate(shift) if value
                    },
                    "l1_cost": int(np.abs(shift).sum()),
                    "prediction": int(predictions[row]),
                    "perturbed_times": candidate_times[row].tolist(),
                    "output_margin": margin,
                }
                verdict = LIFVerdict.NOT_ROBUST
    if verdict is LIFVerdict.ROBUST and numerical_seen:
        verdict = LIFVerdict.NUMERICAL_UNKNOWN
    layers = [
        LIFCLEBLayer(
            minimum_time=minimum.tolist(), maximum_time=maximum.tolist(),
            possibly_spiked=any_spike.tolist(), always_spiked=all_spike.tolist(),
        )
        for minimum, maximum, any_spike, all_spike in zip(
            layer_min, layer_max, layer_any, layer_all
        )
    ]
    return LIFCLEBResult(
        verdict=verdict,
        baseline_prediction=int(baseline_prediction if baseline_prediction is not None else -1),
        candidates=candidate_count,
        elapsed_s=time.perf_counter() - started,
        layers=layers,
        witness=witness,
        backend=backend,
        numerical_tolerance=numerical_tolerance,
        enumeration_complete=enumeration_complete,
    )
