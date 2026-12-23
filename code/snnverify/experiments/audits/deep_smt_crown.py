"""Experiment: root certificates on deep cumulative IF, existing methods versus SMT-CROWN.

The suite is the synthetic deep IF audit (signed weights, total L1 time
budget). Per case, four root answers are compared with exhaustive enumeration:

* BC-IBP: knapsack first layer, interval propagation afterwards;
* CROWN (existing): ``verify_if_affine`` with its default local relaxation,
  only where its fan-in limit allows;
* SMT-CROWN: for every directional budget split the knapsack supplies the
  first-hidden box as in BC-IBP, every later neuron gets SMT-optimal
  firing-time planes (``voltage_plane``) on its interval box, and the output
  differences are back-substituted to the first-hidden box.

Root domains only; no branching.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from snnverify.experiments.audits import if_affine as A
from snnverify.experiments.audits.voltage_plane import fit_plane, if_problem
from snnverify.verification.if_affine import IFTimeDomain, verify_if_affine
from snnverify.verification.if_bounds import ibp_prove_robust_multilayer

Affine = tuple[dict[int, Fraction], Fraction]


def neuron_planes(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray, interval: tuple[int, int],
                  terminal: int, timeout: float, stats: dict[str, float]) -> tuple[Affine, Affine]:
    constant: tuple[Affine, Affine] = (({}, Fraction(interval[0])), ({}, Fraction(interval[1])))
    if interval[0] == interval[1]:
        stats["fixed"] += 1
        return constant
    problem, graph = if_problem(weights, lower, upper, threshold=float(A.threshold), terminal=terminal)
    if not problem.options:
        stats["fixed"] += 1
        return constant
    planes = []
    for upper_side in (False, True):
        try:
            plane = fit_plane(problem, upper_side=upper_side, timeout=timeout)
            stats["fits"] += 1
            stats["fit_seconds"] += plane.stats.seconds
            stats["sloped"] += any(plane.coefficients)
            planes.append(({i: a for i, a in zip(graph.active, plane.coefficients) if a}, plane.intercept))
        except TimeoutError:
            stats["fit_timeouts"] += 1
            planes.append(constant[upper_side])
    return planes[0], planes[1]


def minimum(form: Affine, lower: np.ndarray, upper: np.ndarray) -> Fraction:
    return form[1] + sum(a * int(lower[i] if a > 0 else upper[i]) for i, a in form[0].items())


def split_margins(weights: tuple[np.ndarray, ...], trace: list[tuple[np.ndarray, np.ndarray]], prediction: int,
                  terminal: int, timeout: float, stats: dict[str, float]) -> dict[int, list[Fraction]]:
    """Lower bounds of t_k - t_prediction: interval, then after each back-substitution step."""
    # planes[l][j]: neuron j of layer l+1 (0-based weights index l >= 1) over the box of layer l.
    planes = {l: [neuron_planes(weights[l][j], trace[l - 1][0], trace[l - 1][1],
                                (int(trace[l][0][j]), int(trace[l][1][j])), terminal, timeout, stats)
                  for j in range(weights[l].shape[0])] for l in range(1, len(weights))}
    last = len(weights) - 1
    o_lo, o_hi = trace[-1]
    margins: dict[int, list[Fraction]] = {}
    for k in range(weights[-1].shape[0]):
        if k == prediction:
            continue
        values = [Fraction(int(o_lo[k]) - int(o_hi[prediction]))]
        coefficients = dict(planes[last][k][0][0])
        for j, a in planes[last][prediction][1][0].items():
            coefficients[j] = coefficients.get(j, Fraction(0)) - a
        form: Affine = (coefficients, planes[last][k][0][1] - planes[last][prediction][1][1])
        values.append(minimum(form, *trace[last - 1]))
        for l in range(last - 1, 0, -1):
            back: dict[int, Fraction] = {}
            intercept = form[1]
            for j, c in form[0].items():
                if not c:
                    continue
                slopes, constant = planes[l][j][0] if c > 0 else planes[l][j][1]
                intercept += c * constant
                for i, a in slopes.items():
                    back[i] = back.get(i, Fraction(0)) + c * a
            form = (back, intercept)
            values.append(minimum(form, *trace[l - 1]))
        margins[k] = values
    return margins


def needed(k: int, prediction: int) -> int:
    return 1 if k < prediction else 0  # the decoder takes the lowest-index earliest output


def evaluate(fixture: A.Fixture, timeout: float, existing_crown: bool) -> dict[str, object]:
    config, reference = A.reference_config(fixture)
    terminal = fixture.steps - 1
    center = np.asarray(fixture.center)
    prediction = int(A.forward(config, reference, center.reshape(1, -1)))
    domain = IFTimeDomain(fixture.center, fixture.budget, terminal)
    # Exhaustive oracle.
    points = A.admissible_inputs(domain)
    outputs = {}
    for point in points:
        layers: list[np.ndarray] = []
        label = int(A.forward(config, reference, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers))
        outputs[point] = (label, np.asarray(layers[-1]).ravel().astype(int))
    oracle = all(label == prediction for label, _ in outputs.values())
    row: dict[str, object] = {"name": fixture.name, "family": str(fixture.family), "width": len(fixture.center),
                              "hidden_layers": len(fixture.weights) - 1, "budget": fixture.budget,
                              "candidates": len(points), "oracle_robust": oracle}
    remaining = np.asarray([(0, index) for index in range(len(center))], dtype=int)
    # BC-IBP root, with the boxes it used.
    started = time.perf_counter()
    traces, bc = [], []
    for negative in range(fixture.budget + 1):
        trace: list[tuple[np.ndarray, np.ndarray]] = []
        bc.append(bool(ibp_prove_robust_multilayer(center.reshape(1, -1), remaining, negative,
                                                   fixture.budget - negative, reference, fixture.steps,
                                                   A.threshold, prediction, fixture.weights[-1].shape[0],
                                                   layer_bounds_return=trace)))
        traces.append(trace)
    row["bc_ibp"] = all(bc)
    row["bc_ibp_seconds"] = time.perf_counter() - started
    if existing_crown:
        started = time.perf_counter()
        row["crown_existing"] = bool(verify_if_affine(fixture.weights, domain, prediction,
                                                      threshold=float(A.threshold)).proved)
        row["crown_existing_seconds"] = time.perf_counter() - started
    # SMT-CROWN root.
    stats = dict.fromkeys(("fixed", "fits", "fit_seconds", "sloped", "fit_timeouts"), 0.)
    started = time.perf_counter()
    split_ok, split_gain, all_margins = [], [], []
    for negative, trace in enumerate(traces):
        if len(trace) < len(fixture.weights):  # an empty intermediate box: the split is vacuous
            split_ok.append(True)
            all_margins.append(None)
            continue
        margins = split_margins(fixture.weights, trace, prediction, terminal, timeout, stats)
        all_margins.append(margins)
        split_ok.append(all(math.ceil(max(values)) >= needed(k, prediction) for k, values in margins.items()))
        split_gain.append(float(min(max(values) - values[0] for values in margins.values())) if margins else 0.)
    row["smt_crown"] = all(ok or b for ok, b in zip(split_ok, bc))
    row["smt_crown_alone"] = all(split_ok)
    row["smt_crown_seconds"] = time.perf_counter() - started
    row["margin_gain_over_interval"] = max(split_gain, default=0.)
    row["fit_statistics"] = stats
    # Soundness replay of every margin against every admissible input of its split.
    violations = checks = 0
    for point, (_, times) in outputs.items():
        negative = sum(max(c - p, 0) for c, p in zip(fixture.center, point))
        positive = sum(max(p - c, 0) for c, p in zip(fixture.center, point))
        for split, margins in enumerate(all_margins):
            if margins is None or negative > split or positive > fixture.budget - split:
                continue
            for k, values in margins.items():
                checks += 1
                violations += int(times[k]) - int(times[prediction]) < math.ceil(max(values))
    row.update(replay_checks=checks, replay_violations=violations)
    for key in ("bc_ibp", "crown_existing", "smt_crown"):
        if row.get(key) and not oracle:
            raise AssertionError(f"{fixture.name}: {key} certified a non-robust case")
    return row


def wide_fixtures(depths: tuple[int, ...], models: int, budgets: tuple[int, ...], width: int, seed: int) -> list[A.Fixture]:
    """The deep generator's two signed families, without its fan-in limit."""
    center = tuple(1 + (2 * index) % 7 for index in range(width))
    steps = max(depths) + 1 + max(center) + max(budgets) + 3
    result = []
    for family_index, family in enumerate((A.FixtureFamily.RANDOM_SIGNED, A.FixtureFamily.ACTIVE_SIGNED)):
        for model_index in range(models):
            rng = np.random.default_rng(np.random.SeedSequence([seed, model_index, family_index, width]))
            hidden = tuple(A._deep_matrix(rng, width, width, family) for _ in range(max(depths)))
            readout = A._deep_matrix(rng, width, 2, family)
            for depth in depths:
                for budget in budgets:
                    result.append(A.Fixture(f"{family.value}_w{width}_m{model_index:02d}_h{depth}_d{budget}",
                                            hidden[:depth] + (readout,), center, budget, steps, family, model_index))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--hidden-depths", type=int, nargs="+", default=[1, 3, 7, 15])
    parser.add_argument("--models", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-timeout", type=float, default=30.)
    args = parser.parse_args()
    depths, budgets = tuple(args.hidden_depths), tuple(args.budgets)
    recorded = args.width == 3
    cases = (A.deep_fixtures(depths, args.models, budgets, 3, args.seed) if recorded
             else wide_fixtures(depths, args.models, budgets, args.width, args.seed))
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for fixture in cases:
        row = evaluate(fixture, args.fit_timeout, existing_crown=args.width <= 4)
        rows.append(row)
        stats = row["fit_statistics"]
        assert isinstance(stats, dict)
        print(f"{row['name']}: oracle {int(bool(row['oracle_robust']))} bc_ibp {int(bool(row['bc_ibp']))} "
              f"crown_old {row.get('crown_existing', '-')} smt_crown {int(bool(row['smt_crown']))} "
              f"(alone {int(bool(row['smt_crown_alone']))}) gain {row['margin_gain_over_interval']:.3f} | "
              f"bc {row['bc_ibp_seconds']:.3f}s smt {row['smt_crown_seconds']:.1f}s fits {int(stats['fits'])} "
              f"timeouts {int(stats['fit_timeouts'])} | replay {row['replay_checks']} checks "
              f"{row['replay_violations']} violations", flush=True)
        (args.output / "summary.json").write_text(json.dumps(rows, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
