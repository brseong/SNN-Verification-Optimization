"""Compare small cumulative-IF affine certificates with complete enumeration.

Run: python -m snnverify.experiments.audits.if_affine --random-cases 60 --systematic
Uses synthetic integer-weight networks and the existing historical IF forward.
No dataset is loaded and no production verification method is replaced.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from snnverify.datasets.loaders import load_mnist
from snnverify.models.if_numpy import forward
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import IFTimeDomain, IFTimeNorm, _fit_neuron, verify_if_affine
from snnverify.verification.if_bnb import IFBranchMethod, verify_if_branch_and_bound
from snnverify.verification.if_bounds import ibp_prove_robust_multilayer
from snnverify.verification.if_config import CFG
from snnverify.verification.if_types import threshold
from snnverify.verification.protocol import LIFVerdict


class AuditSuite(StrEnum):
    SMALL = "small"
    DEEP = "deep"


class FixtureFamily(StrEnum):
    CONTROLLED = "controlled"
    RANDOM_SIGNED = "random_signed"
    ACTIVE_SIGNED = "active_signed"
    SYSTEMATIC = "systematic"


@dataclass(frozen=True)
class Fixture:
    name: str
    weights: tuple[np.ndarray, ...]
    center: tuple[int, ...]
    budget: int
    steps: int = 6
    family: FixtureFamily = FixtureFamily.CONTROLLED
    model_index: int | None = None


def reference_config(fixture: Fixture) -> tuple[CFG, list[np.ndarray]]:
    dimensions = (len(fixture.center),) + tuple(weight.shape[0] for weight in fixture.weights)
    shapes = ((1, dimensions[0]),) + tuple((dimension, 1) for dimension in dimensions[1:])
    config = CFG(log_name="if_affine_audit", subtype="mnist", load_data_func=load_mnist,
                 n_layer_neurons=dimensions, layer_shapes=shapes, num_steps=fixture.steps)
    weights = [weight.reshape((weight.shape[0],) + shapes[index])
               for index, weight in enumerate(fixture.weights)]
    return config, weights


def admissible_inputs(domain: IFTimeDomain) -> list[tuple[int, ...]]:
    return [point for point in product(*(range(int(lo), int(hi) + 1)
                                         for lo, hi in zip(domain.lower, domain.upper)))
            if domain.contains(point)]


def evaluate_fixture(
    fixture: Fixture, *, branch_and_bound: bool = False, branch_timeout: float | None = 30.0,
) -> dict[str, object]:
    config, reference_weights = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, fixture.budget, fixture.steps - 1)
    baseline_layers: list[np.ndarray] = []
    prediction = forward(config, reference_weights, np.asarray(fixture.center).reshape(1, -1),
                         layers_firing_time_return=baseline_layers)
    started = time.perf_counter()
    certificate = verify_if_affine(fixture.weights, domain, prediction, threshold=float(threshold))
    bound_elapsed = time.perf_counter() - started
    points = admissible_inputs(domain)
    witness: dict[str, object] | None = None
    checks = 0
    margin_checks = 0
    exact_margin_minima = [domain.terminal] * fixture.weights[-1].shape[0]
    exact_minimum = [np.full(w.shape[0], domain.terminal, dtype=np.int64) for w in fixture.weights]
    exact_maximum = [np.zeros(w.shape[0], dtype=np.int64) for w in fixture.weights]
    all_outputs_tied = True
    any_output_tie = False
    oracle_outputs: dict[tuple[int, ...], tuple[int, tuple[int, ...]]] = {}
    for point in points:
        actual_layers: list[np.ndarray] = []
        actual_prediction = forward(config, reference_weights, np.asarray(point).reshape(1, -1),
                                    layers_firing_time_return=actual_layers)
        oracle_outputs[point] = (actual_prediction, tuple(int(value) for value in actual_layers[-1]))
        if actual_prediction != prediction and witness is None:
            witness = {"input_times": list(point), "prediction": actual_prediction,
                       "output_times": actual_layers[-1].tolist()}
        ordered = np.sort(actual_layers[-1])
        tied = bool(ordered.size >= 2 and ordered[0] == ordered[1])
        all_outputs_tied &= tied
        any_output_tie |= tied
        for competitor, form in enumerate(certificate.competitor_lower_forms):
            difference = int(actual_layers[-1][competitor]) - int(actual_layers[-1][prediction])
            assert form.evaluate(point) <= difference, (fixture.name, point, competitor)
            assert certificate.competitor_lower_differences[competitor] <= form.evaluate(point)
            exact_margin_minima[competitor] = min(exact_margin_minima[competitor], difference)
            margin_checks += 1
        for layer_index, (actual, layer) in enumerate(zip(actual_layers, certificate.layers)):
            if fixture.family is FixtureFamily.ACTIVE_SIGNED:
                assert np.all(actual < domain.terminal), "active family reached the terminal bin"
            exact_minimum[layer_index] = np.minimum(exact_minimum[layer_index], actual.astype(np.int64))
            exact_maximum[layer_index] = np.maximum(exact_maximum[layer_index], actual.astype(np.int64))
            for index, time_value in enumerate(actual):
                value = Fraction(int(time_value))
                assert layer.lower[index].evaluate(point) <= value <= layer.upper[index].evaluate(point)
                assert layer.minimum_time[index] <= value <= layer.maximum_time[index]
                checks += 1
    oracle_robust = witness is None
    assert not certificate.proved or oracle_robust, fixture.name
    remaining = np.asarray([(0, index) for index in range(len(fixture.center))], dtype=int)
    # The existing multi-layer IBP API requires at least one hidden layer.
    ibp: bool | None = None
    if len(fixture.weights) >= 2:
        ibp = all(ibp_prove_robust_multilayer(
            np.asarray(fixture.center).reshape(1, -1), remaining,
            negative, fixture.budget - negative, reference_weights,
            fixture.steps, threshold, prediction, fixture.weights[-1].shape[0],
        ) for negative in range(fixture.budget + 1))
    layer_rows = []
    for index, layer in enumerate(certificate.layers):
        raw_widths = [domain.maximum(upper) - domain.minimum(lower)
                      for lower, upper in zip(layer.lower, layer.upper)]
        assert all(value >= 0 for value in raw_widths)
        exact_widths = exact_maximum[index] - exact_minimum[index]
        layer_rows.append({
            "layer": index + 1, "neurons": len(layer.lower),
            "minimum_time": list(layer.minimum_time), "maximum_time": list(layer.maximum_time),
            "exact_minimum_time": exact_minimum[index].tolist(),
            "exact_maximum_time": exact_maximum[index].tolist(),
            "exact_mean_time_width": float(exact_widths.mean()),
            "bounded_mean_time_width": float(np.mean(np.subtract(layer.maximum_time, layer.minimum_time))),
            "raw_affine_mean_time_width": float(sum(raw_widths, Fraction(0)) / len(raw_widths)),
            "coincident_local_affine_bounds": sum(bound.lower == bound.upper for bound in layer.local_bounds),
            "baseline_terminal_neurons": int(np.sum(baseline_layers[index] == domain.terminal)),
            "lower": [{"coefficients": [str(v) for v in form.coefficients], "intercept": str(form.intercept)}
                      for form in layer.lower],
            "upper": [{"coefficients": [str(v) for v in form.coefficients], "intercept": str(form.intercept)}
                      for form in layer.upper],
            "order_regions": [bound.regions for bound in layer.local_bounds],
            "constraint_points": [bound.constraint_points for bound in layer.local_bounds],
        })
    baseline_ordered = np.sort(baseline_layers[-1])
    row: dict[str, object] = {
        "name": fixture.name, "dimensions": [len(fixture.center)] + [w.shape[0] for w in fixture.weights],
        "weights": [w.tolist() for w in fixture.weights], "center": list(fixture.center),
        "budget": fixture.budget, "steps": fixture.steps, "prediction": prediction,
        "family": fixture.family, "model_index": fixture.model_index,
        "hidden_layers": len(fixture.weights) - 1,
        "baseline_output_times": baseline_layers[-1].tolist(),
        "baseline_all_terminal": bool(np.all(baseline_layers[-1] == domain.terminal)),
        "baseline_output_tie": bool(baseline_ordered.size >= 2 and baseline_ordered[0] == baseline_ordered[1]),
        "oracle_all_outputs_tied": all_outputs_tied,
        "oracle_has_output_tie": any_output_tie,
        "oracle_robust": oracle_robust, "affine_proved": certificate.proved,
        "ibp_proved": ibp, "candidates": len(points), "containment_checks": checks,
        "margin_containment_checks": margin_checks,
        "affine_false_robust": bool(certificate.proved and not oracle_robust),
        "ibp_false_robust": bool(ibp and not oracle_robust),
        "bound_elapsed_s_auxiliary": bound_elapsed,
        "competitor_lower_differences": [str(v) for v in certificate.competitor_lower_differences],
        "integer_competitor_lower_differences": list(certificate.integer_competitor_lower_differences),
        "competitor_lower_forms": [
            {"coefficients": [str(value) for value in form.coefficients], "intercept": str(form.intercept)}
            for form in certificate.competitor_lower_forms
        ],
        "exact_competitor_lower_differences": exact_margin_minima,
        "layers": layer_rows,
        "witness": witness,
    }
    if branch_and_bound and len(fixture.weights) >= 2:
        row["branch_and_bound"] = evaluate_branch_methods(fixture, config, reference_weights, prediction,
                                                          oracle_outputs, branch_timeout)
    return row


def evaluate_branch_methods(
    fixture: Fixture, config: CFG, weights: list[np.ndarray], prediction: int,
    oracle_outputs: dict[tuple[int, ...], tuple[int, tuple[int, ...]]], timeout: float | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    domain = IFTimeDomain(fixture.center, fixture.budget, fixture.steps - 1)
    oracle_robust = all(actual_prediction == prediction for actual_prediction, _ in oracle_outputs.values())
    for method in (IFBranchMethod.BC_IBP, IFBranchMethod.BC_IBP_CROWN):
        # Cold local-relaxation cache for each measured search; reuse within its tree.
        _fit_neuron.cache_clear()
        result = verify_if_branch_and_bound(config, weights, domain, method=method,
                                           timeout=timeout, record_nodes=True)
        assert result.prediction == prediction
        assert result.bc_ibp_calls == result.nodes == len(result.node_checks)
        if method is IFBranchMethod.BC_IBP_CROWN:
            assert result.crown_calls == sum(not node.bc_ibp_proved for node in result.node_checks)
        else:
            assert result.crown_calls == 0
        if result.verdict is not LIFVerdict.TIMEOUT:
            expected = LIFVerdict.ROBUST if oracle_robust else LIFVerdict.NOT_ROBUST
            assert result.verdict is expected, fixture.name
        if result.witness is not None:
            assert sum(abs(a - b) for a, b in zip(result.witness, fixture.center)) <= fixture.budget
            assert oracle_outputs[result.witness][0] == result.witness_prediction != prediction
        node_checks = 0
        margin_checks = 0
        trace = []
        for node in result.node_checks:
            node_domain = IFTimeDomain(domain.center, domain.budget, domain.terminal, node.fixed_prefix)
            assert node.remaining_budget == node_domain.remaining_budget
            executions = [(point, output) for point, output in oracle_outputs.items()
                          if point[:len(node.fixed_prefix)] == node.fixed_prefix]
            assert executions, "search visited an empty prefix domain"
            if node.bc_ibp_proved or node.crown_proved:
                assert all(output[0] == prediction for _, output in executions), (fixture.name, node.fixed_prefix)
                node_checks += len(executions)
            if node.crown_lower_forms is not None:
                for competitor, form in enumerate(node.crown_lower_forms):
                    minimum = node_domain.minimum(form)
                    for point, (_, times) in executions:
                        actual = times[competitor] - times[prediction]
                        assert minimum <= form.evaluate(point) <= actual, (fixture.name, node.fixed_prefix)
                        margin_checks += 1
            trace.append({
                "fixed_prefix": list(node.fixed_prefix), "remaining_budget": node.remaining_budget,
                "bc_ibp_proved": node.bc_ibp_proved, "crown_proved": node.crown_proved,
            })
        rows.append({
            "method": method, "verdict": result.verdict, "seconds": result.seconds,
            "nodes": result.nodes, "branches": result.branches, "max_depth": result.max_depth,
            "bc_ibp_calls": result.bc_ibp_calls, "bc_ibp_split_calls": result.bc_ibp_split_calls,
            "bc_ibp_prunes": result.bc_ibp_prunes, "crown_calls": result.crown_calls,
            "crown_prunes": result.crown_prunes,
            "crown_nonroot_prunes": sum(count for depth, count in result.crown_prunes_by_depth.items() if depth > 0),
            "root_certified": result.branches == 0 and result.verdict is LIFVerdict.ROBUST,
            "exact_forwards": result.exact_forwards, "exact_leaves": result.exact_leaves,
            "bc_ibp_seconds": result.bc_ibp_seconds, "crown_seconds": result.crown_seconds,
            "nodes_by_depth": result.nodes_by_depth, "crown_calls_by_depth": result.crown_calls_by_depth,
            "crown_prunes_by_depth": result.crown_prunes_by_depth,
            "witness": list(result.witness) if result.witness is not None else None,
            "witness_prediction": result.witness_prediction,
            "node_proof_checks": node_checks, "margin_containment_checks": margin_checks,
            "node_checks": trace,
        })
    return rows


def fixtures(random_cases: int, seed: int) -> list[Fixture]:
    copy = np.asarray([[200., -25.], [-25., 200.]])
    result = [
        Fixture("shared_input_dependence", (copy, np.asarray([[200., 200.], [200., -25.]])), (1, 2), 1),
        Fixture("adversarial_order_change", (copy,), (1, 2), 2),
        Fixture("discontinuous_hidden_tie", (np.asarray([[200., 0.], [200., 0.]]),
                                             np.asarray([[200., -200.], [0., 200.]])), (1, 2), 1),
        Fixture("strict_threshold", (np.asarray([[100., 0.], [0., 200.]]),), (1, 2), 1),
        Fixture("all_terminal_tie", (np.zeros((2, 2)),), (2, 2), 2),
    ]
    rng = np.random.default_rng(seed)
    architectures = ((2, 2), (2, 2, 2), (3, 2, 2), (2, 3, 2), (2, 2, 2, 2))
    choices = np.asarray([-200., -100., -50., 0., 50., 100., 150., 200.])
    for index in range(random_cases):
        dims = architectures[index % len(architectures)]
        matrices = tuple(rng.choice(choices, size=(outgoing, incoming))
                         for incoming, outgoing in zip(dims, dims[1:]))
        # Include an excitatory and an inhibitory connection in every random model.
        matrices[0][0, 0], matrices[0][0, 1] = 200., -100.
        center = tuple(int(value) for value in rng.integers(0, 5, dims[0]))
        result.append(Fixture(f"random_{index:03d}", matrices, center, index % 3,
                              family=FixtureFamily.RANDOM_SIGNED, model_index=index))
    return result


def _deep_matrix(rng: np.random.Generator, width: int, outputs: int,
                 family: FixtureFamily) -> np.ndarray:
    if family not in (FixtureFamily.RANDOM_SIGNED, FixtureFamily.ACTIVE_SIGNED):
        raise ValueError("invalid deep matrix family")
    choices = np.asarray([-150., -100., -50., 50., 100., 150., 200., 250.])
    rows = []
    for _ in range(outputs):
        for _attempt in range(10000):
            row = rng.choice(choices, size=width)
            signed = bool(np.any(row > 0) and np.any(row < 0))
            active = family is FixtureFamily.RANDOM_SIGNED or row.sum() > threshold
            if signed and active:
                rows.append(row)
                break
        else:
            raise RuntimeError("could not generate signed IF weights")
    return np.asarray(rows)


def deep_fixtures(hidden_depths: tuple[int, ...], models: int, budgets: tuple[int, ...],
                  width: int, seed: int) -> list[Fixture]:
    if not hidden_depths or min(hidden_depths) < 1 or models < 1 or not budgets or min(budgets) < 0:
        raise ValueError("invalid deep experiment sizes")
    if not 2 <= width <= 4:
        raise ValueError("deep signed reference experiment requires width 2 through 4")
    center = tuple(1 + 2 * index for index in range(width))
    # One common horizon leaves room beyond every active path at maximum depth.
    steps = max(hidden_depths) + 1 + max(center) + max(budgets) + 3
    result = []
    families = (FixtureFamily.RANDOM_SIGNED, FixtureFamily.ACTIVE_SIGNED)
    for family_index, family in enumerate(families):
        for model_index in range(models):
            rng = np.random.default_rng(np.random.SeedSequence([seed, model_index, family_index]))
            hidden = tuple(_deep_matrix(rng, width, width, family) for _ in range(max(hidden_depths)))
            readout = _deep_matrix(rng, width, 2, family)
            for depth in hidden_depths:
                for budget in budgets:
                    result.append(Fixture(
                        f"{family.value}_m{model_index:02d}_h{depth}_d{budget}",
                        hidden[:depth] + (readout,), center, budget, steps, family, model_index,
                    ))
    # A distinct-output control: the first two channels copy their input times
    # through every hidden layer. At width >= 3 a nonlinear extra channel is
    # present, but the readout ignores it. This isolates depth from instability.
    control = np.zeros((width, width))
    for index in range(width):
        control[index, index] = 200.
        control[index, (index + 1) % width] = -25.
    if width >= 3:
        control[-1] = 0.
        control[-1, 0], control[-1, 1], control[-1, -1] = 150., 150., -150.
    readout = np.zeros((2, width))
    readout[0, 0], readout[0, 1] = 200., -25.
    readout[1, 0], readout[1, 1] = -25., 200.
    for depth in hidden_depths:
        for budget in budgets:
            result.append(Fixture(
                f"controlled_h{depth}_d{budget}", tuple(control.copy() for _ in range(depth)) + (readout,),
                center, budget, steps, FixtureFamily.CONTROLLED, 0,
            ))
    return result


def summarize_group(rows: list[dict[str, object]]) -> dict[str, int]:
    unique = [row for row in rows if not row["baseline_output_tie"]]
    counts = {
        "cases": len(rows),
        "oracle_robust": sum(bool(row["oracle_robust"]) for row in rows),
        "affine_proved": sum(bool(row["affine_proved"]) for row in rows),
        "ibp_proved": sum(bool(row["ibp_proved"]) for row in rows),
        "baseline_all_terminal": sum(bool(row["baseline_all_terminal"]) for row in rows),
        "baseline_output_tie": sum(bool(row["baseline_output_tie"]) for row in rows),
        "oracle_all_outputs_tied": sum(bool(row["oracle_all_outputs_tied"]) for row in rows),
        "unique_baseline_cases": len(unique),
        "unique_baseline_robust": sum(bool(row["oracle_robust"]) for row in unique),
        "unique_baseline_affine_proved": sum(bool(row["affine_proved"]) for row in unique),
        "unique_baseline_ibp_proved": sum(bool(row["ibp_proved"]) for row in unique),
        "affine_false_robust": sum(bool(row["affine_false_robust"]) for row in rows),
        "ibp_false_robust": sum(bool(row["ibp_false_robust"]) for row in rows),
    }
    if rows and all("previous_affine_proved" in row for row in rows):
        counts["previous_affine_proved"] = sum(bool(row["previous_affine_proved"]) for row in rows)
        counts["gained_proofs"] = sum(bool(row["affine_proved"]) and not row["previous_affine_proved"] for row in rows)
        counts["lost_proofs"] = sum(bool(row["previous_affine_proved"]) and not row["affine_proved"] for row in rows)
    return counts


def write_deep_csv(output: Path, rows: list[dict[str, object]],
                    groups: list[dict[str, object]]) -> None:
    with (output.parent / "depth_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    layer_rows: list[dict[str, object]] = []
    for row in rows:
        layers = row["layers"]
        if not isinstance(layers, list):
            raise TypeError("layer results must be a list")
        for layer in layers:
            if not isinstance(layer, dict):
                raise TypeError("layer result must be a dictionary")
            layer_rows.append({
                **{key: row[key] for key in ("name", "family", "model_index", "hidden_layers", "budget")},
                **{key: layer[key] for key in (
                    "layer", "neurons", "exact_mean_time_width", "bounded_mean_time_width",
                    "raw_affine_mean_time_width", "coincident_local_affine_bounds", "baseline_terminal_neurons")},
            })
    with (output.parent / "layers.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(layer_rows[0]))
        writer.writeheader()
        writer.writerows(layer_rows)


def compare_previous_report(rows: list[dict[str, object]], path: Path) -> dict[str, object]:
    """Pair verdicts only after checking the historical network and oracle match."""
    raw = path.read_bytes()
    payload: object = json.loads(raw)
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("comparison report must contain a rows list")
    previous: dict[str, dict[str, object]] = {}
    for item in payload["rows"]:
        if not isinstance(item, dict) or not all(isinstance(key, str) for key in item):
            raise ValueError("invalid comparison row")
        name = item.get("name")
        if not isinstance(name, str) or name in previous:
            raise ValueError("comparison names must be unique strings")
        previous[name] = dict(item)
    if len(previous) != len(rows):
        raise ValueError("comparison reports contain different numbers of cases")
    for row in rows:
        name = str(row["name"])
        old = previous[name]
        for key in ("weights", "dimensions", "center", "budget", "steps", "prediction",
                    "baseline_output_times", "oracle_robust", "candidates", "ibp_proved", "witness"):
            if row[key] != old[key]:
                raise ValueError(f"comparison case differs: {name}, {key}")
        verdict = old["affine_proved"]
        if not isinstance(verdict, bool):
            raise ValueError("comparison affine_proved must be boolean")
        row["previous_affine_proved"] = verdict
    return {
        "report": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "matched_cases": len(rows),
        "previous_affine_proved": sum(bool(row["previous_affine_proved"]) for row in rows),
        "backward_crown_proved": sum(bool(row["affine_proved"]) for row in rows),
        "gained_proofs": [row["name"] for row in rows
                          if row["affine_proved"] and not row["previous_affine_proved"]],
        "lost_proofs": [row["name"] for row in rows
                         if row["previous_affine_proved"] and not row["affine_proved"]],
    }


def branch_records(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    records = []
    for row in rows:
        methods = row.get("branch_and_bound", [])
        if not isinstance(methods, list):
            raise TypeError("branch results must be a list")
        for result in methods:
            if not isinstance(result, dict):
                raise TypeError("branch result must be a dictionary")
            records.append({**{key: row[key] for key in ("name", "family", "hidden_layers", "budget", "oracle_robust")},
                            **result})
    return records


def summarize_branches(records: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for method in IFBranchMethod.for_norm(IFTimeNorm.L1):
        selected = [row for row in records if row["method"] is method]
        if not selected:
            continue
        summaries.append({
            "method": method, "cases": len(selected),
            "robust": sum(row["verdict"] is LIFVerdict.ROBUST for row in selected),
            "not_robust": sum(row["verdict"] is LIFVerdict.NOT_ROBUST for row in selected),
            "timeouts": sum(row["verdict"] is LIFVerdict.TIMEOUT for row in selected),
            "root_certified": sum(bool(row["root_certified"]) for row in selected),
            **{key: sum(int(str(row[key])) for row in selected) for key in (
                "nodes", "branches", "bc_ibp_calls", "bc_ibp_split_calls", "bc_ibp_prunes",
                "crown_calls", "crown_prunes", "crown_nonroot_prunes", "exact_forwards",
                "node_proof_checks", "margin_containment_checks")},
            **{key: sum(float(str(row[key])) for row in selected)
               for key in ("seconds", "bc_ibp_seconds", "crown_seconds")},
        })
    return summaries


def write_branch_csv(output: Path, records: list[dict[str, object]]) -> None:
    fields = ("name", "family", "hidden_layers", "budget", "oracle_robust", "method", "verdict", "seconds",
              "nodes", "branches", "max_depth", "bc_ibp_calls", "bc_ibp_split_calls", "bc_ibp_prunes",
              "crown_calls", "crown_prunes", "crown_nonroot_prunes", "root_certified", "exact_forwards",
              "bc_ibp_seconds", "crown_seconds", "node_proof_checks", "margin_containment_checks")
    with (output.parent / "branch_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in records)
    grouped: list[dict[str, object]] = []
    for family, depth in dict.fromkeys((row["family"], row["hidden_layers"]) for row in records):
        selected = [row for row in records if row["family"] == family and row["hidden_layers"] == depth]
        grouped.extend({"family": family, "hidden_layers": depth, **summary}
                       for summary in summarize_branches(selected))
    with (output.parent / "branch_depth_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-cases", type=int, default=60)
    parser.add_argument("--suite", choices=[suite.value for suite in AuditSuite], default=AuditSuite.SMALL.value)
    parser.add_argument("--hidden-depths", type=int, nargs="+", default=[1, 3, 7, 15])
    parser.add_argument("--models-per-depth", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--systematic", action="store_true",
                        help="also enumerate all 625 two-input/two-output weight matrices")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-to", type=Path, help="pair with an existing report after exact fixture checks")
    parser.add_argument("--branch-and-bound", action="store_true",
                        help="compare BC-IBP alone and BC-IBP then CROWN at every node")
    parser.add_argument("--branch-timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.random_cases < 0:
        parser.error("random-cases must be nonnegative")
    suite = AuditSuite(args.suite)
    if suite is AuditSuite.DEEP and args.systematic:
        parser.error("systematic weight enumeration belongs to the small suite")
    rows = []
    if suite is AuditSuite.DEEP:
        cases = deep_fixtures(tuple(args.hidden_depths), args.models_per_depth,
                              tuple(args.budgets), args.width, args.seed)
    else:
        cases = fixtures(args.random_cases, args.seed)
    if suite is AuditSuite.SMALL and args.systematic:
        for index, values in enumerate(product((-200., -100., 0., 100., 200.), repeat=4)):
            cases.append(Fixture(f"systematic_{index:03d}", (np.asarray(values).reshape(2, 2),), (1, 1), 1,
                                  family=FixtureFamily.SYSTEMATIC))
    for fixture in cases:
        row = evaluate_fixture(fixture, branch_and_bound=args.branch_and_bound, branch_timeout=args.branch_timeout)
        rows.append(row)
        if fixture.family is not FixtureFamily.SYSTEMATIC:
            print(f"{fixture.name}: oracle={row['oracle_robust']} affine={row['affine_proved']} ibp={row['ibp_proved']}", flush=True)
    comparison = compare_previous_report(rows, args.compare_to) if args.compare_to else None
    records = branch_records(rows)
    paired = [row for row in rows if row["ibp_proved"] is not None]
    positive_budget_paired = [row for row in paired if int(str(row["budget"])) > 0]
    summary = {
        "suite": suite.value,
        "verification_method": "backward_crown",
        "specification": "output time competitor minus baseline class; lowest-index tie rule",
        "coefficient_aggregation": "sum all successor contributions before relaxing each shared node",
        "local_bound_optimization": "box midpoint objective; fixed slopes during backward substitution",
        "cases": len(rows), "seed": args.seed, "reference": "snnverify.models.if_numpy.forward",
        "systematic_cases": 625 if args.systematic else 0,
        "threshold": threshold, "delay": 1, "arithmetic": "integer-weight reference; exact-rational affine validation and composition",
        "oracle_robust": sum(bool(row["oracle_robust"]) for row in rows),
        "oracle_not_robust": sum(not bool(row["oracle_robust"]) for row in rows),
        "baseline_all_terminal_cases": sum(bool(row["baseline_all_terminal"]) for row in rows),
        "affine_proved": sum(bool(row["affine_proved"]) for row in rows),
        "ibp_proved": sum(bool(row["ibp_proved"]) for row in rows),
        "ibp_eligible_cases": sum(row["ibp_proved"] is not None for row in rows),
        "affine_false_robust": sum(bool(row["affine_false_robust"]) for row in rows),
        "ibp_false_robust": sum(bool(row["ibp_false_robust"]) for row in rows),
        "candidates": sum(int(str(row["candidates"])) for row in rows),
        "containment_checks": sum(int(str(row["containment_checks"])) for row in rows),
        "margin_containment_checks": sum(int(str(row["margin_containment_checks"])) for row in rows),
        "previous_comparison": comparison,
        "branch_and_bound": summarize_branches(records) if records else None,
        "branch_protocol": {
            "schedule": "BC-IBP at every node; CROWN at every BC-IBP failure in the combined method",
            "branching": "fix consecutive input coordinates; values in increasing displacement cost, then time",
            "domain": "original total L1 budget minus the fixed prefix cost; no extra budget for fixed inputs",
            "comparison": "identical branching order and witness replay; only the CROWN certificate differs",
            "timeout_seconds_per_case_and_method": args.branch_timeout,
            "timing": "sequential single-process wall time; cold local-bound cache per search, reused within the tree",
            "validation": "every visited node proof and CROWN margin checked against all matching oracle inputs",
        } if records else None,
        "affine_only_proofs": [row["name"] for row in rows if row["affine_proved"] and row["ibp_proved"] is False],
        "ibp_only_proofs": [row["name"] for row in rows if row["ibp_proved"] and not row["affine_proved"]],
        "paired_comparison": {
            "cases": len(paired),
            "oracle_robust": sum(bool(row["oracle_robust"]) for row in paired),
            "affine_proved": sum(bool(row["affine_proved"]) for row in paired),
            "ibp_proved": sum(bool(row["ibp_proved"]) for row in paired),
        },
        "positive_budget_paired_comparison": {
            "cases": len(positive_budget_paired),
            "oracle_robust": sum(bool(row["oracle_robust"]) for row in positive_budget_paired),
            "affine_proved": sum(bool(row["affine_proved"]) for row in positive_budget_paired),
            "ibp_proved": sum(bool(row["ibp_proved"]) for row in positive_budget_paired),
        },
        "limitations": ["synthetic cumulative IF only, not ETTFS or LIF",
                        "fan-in capped at 4 because order enumeration grows combinatorially",
                        "midpoint-optimized local bounds; no global slope optimization",
                        "existing IBP comparison requires at least one hidden layer; otherwise null",
                        "tests do not establish trained-network scalability"],
        "rows": rows,
    }
    if suite is AuditSuite.DEEP:
        groups = [{"family": family.value, "hidden_layers": depth, "budget": budget,
                   **summarize_group([row for row in rows if row["family"] is family
                                      and row["hidden_layers"] == depth and row["budget"] == budget])}
                  for family in (FixtureFamily.CONTROLLED, FixtureFamily.RANDOM_SIGNED, FixtureFamily.ACTIVE_SIGNED)
                  for depth in args.hidden_depths for budget in args.budgets]
        summary["depth_groups"] = groups
        summary["depth_protocol"] = {
            "width": args.width, "hidden_depths": args.hidden_depths, "budgets": args.budgets,
            "models_per_depth_and_family": {FixtureFamily.RANDOM_SIGNED.value: args.models_per_depth,
                                            FixtureFamily.ACTIVE_SIGNED.value: args.models_per_depth,
                                            FixtureFamily.CONTROLLED.value: 1},
            "steps": cases[0].steps,
            "matched": "common inputs, hidden-weight prefixes, readout weights and horizon within each model/family",
            "active_family": "every weight row has both signs and sum > threshold; all neurons fire before the terminal bin",
            "controlled_family": "two copied input channels with distinct baseline outputs; extra nonlinear channels do not affect the readout",
            "selection": "no cases filtered by verdict or ties",
        }
    default_directory = "if_affine_crown_deep_20261127" if suite is AuditSuite.DEEP else "if_affine_crown_20261127"
    if args.branch_and_bound:
        default_directory = "if_affine_bnb_deep_20261127" if suite is AuditSuite.DEEP else "if_affine_bnb_20261127"
    output = args.output or PROJECT_ROOT / f"results/{default_directory}/summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if suite is AuditSuite.DEEP:
        write_deep_csv(output, rows, groups)
    if records:
        write_branch_csv(output, records)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
