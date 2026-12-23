"""Measure certified incremental IF bounds at increasing work budgets.

Small cases use complete canonical-forward replay and a separate Gurobi LP
oracle. Optional MNIST cases measure only the first neuron's local box;
they are not full-network robustness experiments.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
from itertools import product
from math import prod
import json
from pathlib import Path
import struct
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from snnverify.experiments.audits.if_affine import Fixture, admissible_inputs, deep_fixtures, fixtures, reference_config
from snnverify.models.if_numpy import forward
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import FloatAffineForm, IFTimeDomain
from snnverify.verification.if_incremental import (
    IFIncrementalOptimizer, IFIncrementalVerifier, IFMidpointWitness, find_if_midpoint_minimum,
)


@dataclass(frozen=True)
class LocalCase:
    name: str
    weights: tuple[float, ...]
    lower: tuple[int, ...]
    upper: tuple[int, ...]
    reference: tuple[int, ...] | None = None


def _value(form: FloatAffineForm, point: tuple[int, ...]) -> Fraction:
    return Fraction.from_float(form.intercept) + sum(
        (Fraction.from_float(a) * x for a, x in zip(form.coefficients, point)), Fraction(0))


def _oracle(points: tuple[tuple[int, ...], ...], targets: tuple[int, ...],
            midpoint: tuple[Fraction, ...]) -> tuple[float, float]:
    """Separate full-graph LP, used only as a small-case comparison oracle."""
    results = []
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.start()
        for sign in (1, -1):
            with gp.Model(env=env) as model:
                model.Params.Threads = 1
                a = model.addVars(len(midpoint), lb=-GRB.INFINITY)
                b = model.addVar(lb=-GRB.INFINITY)
                for point, target in zip(points, targets):
                    model.addConstr(gp.quicksum(a[i] * point[i] for i in range(len(point))) + b <= sign * target)
                model.setObjective(gp.quicksum(a[i] * float(midpoint[i]) for i in range(len(midpoint))) + b,
                                   GRB.MAXIMIZE)
                model.optimize()
                if model.Status != GRB.OPTIMAL:
                    raise RuntimeError(f"small graph oracle status {model.Status}")
                results.append(sign * float(model.ObjVal))
    return results[0], results[1]


def local_audit(case: LocalCase, budgets: tuple[int, ...], seed: int
                ) -> tuple[list[dict[str, object]], IFMidpointWitness | None]:
    count = prod(hi - lo + 1 for lo, hi in zip(case.lower, case.upper))
    exhaustive = count <= 625
    if exhaustive:
        points = tuple(product(*(range(lo, hi + 1) for lo, hi in zip(case.lower, case.upper))))
    else:
        rng = np.random.default_rng(seed)
        points = tuple(tuple(int(v) for v in rng.integers(case.lower, np.asarray(case.upper) + 1)) for _ in range(128))
    fixture = Fixture(case.name, (np.asarray([case.weights]),), case.lower, 0, steps=5)
    cfg, matrices = reference_config(fixture)
    witness = find_if_midpoint_minimum(case.weights, case.lower, case.upper)
    if witness is not None:
        if tuple(a + b for a, b in zip(witness.first, witness.second)) != tuple(
                a + b for a, b in zip(case.lower, case.upper)):
            raise AssertionError('incorrect midpoint witness average')
        for point in (witness.first, witness.second):
            witness_layers: list[np.ndarray] = []
            forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=witness_layers)
            if int(witness_layers[0][0]) != witness.firing_time:
                raise AssertionError('midpoint witness failed canonical replay')
    targets = []
    for point in points:
        layers: list[np.ndarray] = []
        forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers)
        targets.append(int(layers[0][0]))
    midpoint = tuple(Fraction(lo + hi, 2) for lo, hi in zip(case.lower, case.upper))
    optimal = _oracle(points, tuple(targets), midpoint) if exhaustive else None
    optimizer = IFIncrementalOptimizer()
    rows: list[dict[str, object]] = []
    cumulative = 0.
    best_lower, best_upper = -float('inf'), float('inf')
    try:
        for budget in budgets:
            optimizer.rounds = budget
            started = time.perf_counter()
            bounds = optimizer.fit(case.weights, case.lower, case.upper, threshold=100., terminal=4,
                                    reference=case.reference if budget > 2 else None)
            seconds = time.perf_counter() - started
            cumulative += seconds
            if not isinstance(bounds.lower, FloatAffineForm) or not isinstance(bounds.upper, FloatAffineForm):
                raise TypeError("incremental bounds must be float64 forms")
            for point, target in zip(points, targets):
                if not _value(bounds.lower, point) <= target <= _value(bounds.upper, point):
                    raise AssertionError((case.name, budget, point, target, bounds))
            low, high = bounds.lower.evaluate(midpoint), bounds.upper.evaluate(midpoint)
            best_lower, best_upper = max(best_lower, low), min(best_upper, high)
            reference = case.reference if case.reference is not None else midpoint
            rows.append({
                'name': case.name, 'fan_in': len(case.weights), 'refinement_rounds': budget,
                'lower_midpoint': best_lower, 'upper_midpoint': best_upper,
                'selected_lower_midpoint': low, 'selected_upper_midpoint': high,
                'lower_reference': bounds.lower.evaluate(reference), 'upper_reference': bounds.upper.evaluate(reference),
                'nonzero_lower_coefficients': sum(value != 0 for value in bounds.lower.coefficients),
                'nonzero_upper_coefficients': sum(value != 0 for value in bounds.upper.coefficients),
                'midpoint_lower_optimum_from_pair': witness.firing_time if witness is not None else None,
                'oracle_lower': optimal[0] if optimal is not None else None,
                'oracle_upper': optimal[1] if optimal is not None else None,
                'seconds': seconds, 'cumulative_seconds': cumulative,
                'checked_inputs': len(points), 'exhaustive_checks': bool(exhaustive),
                'statistics': asdict(optimizer.statistics), 'timing': asdict(optimizer.timing),
                'size': asdict(optimizer.size),
            })
    finally:
        optimizer.close()
    return rows, witness


def network_audit(fixture: Fixture, budgets: tuple[int, ...], max_plane_trials: int = 128) -> list[dict[str, object]]:
    cfg, matrices = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, fixture.budget, fixture.steps - 1)
    baseline_layers: list[np.ndarray] = []
    prediction = forward(cfg, matrices, np.asarray(domain.center).reshape(1, -1),
                         layers_firing_time_return=baseline_layers)
    executions = []
    for point in admissible_inputs(domain):
        layers: list[np.ndarray] = []
        actual = forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers)
        executions.append((point, actual, tuple(int(v) for v in layers[-1])))
    verifier = IFIncrementalVerifier(fixture.weights, domain, prediction, max_plane_trials=max_plane_trials)
    rows: list[dict[str, object]] = []
    try:
        for budget in budgets:
            result = verifier.refine(budget)
            if result.error is not None:
                raise RuntimeError(result.error)
            certificate = result.certificate
            for point, _, output in executions:
                for other, form in enumerate(certificate.competitor_lower_forms):
                    if not isinstance(form, FloatAffineForm):
                        raise TypeError('incremental CROWN must return float64 forms')
                    if _value(form, point) > output[other] - output[prediction]:
                        raise AssertionError((fixture.name, budget, point, other))
            robust = all(actual == prediction for _, actual, _ in executions)
            if certificate.proved and not robust:
                raise AssertionError((fixture.name, 'false robust certificate'))
            rows.append({
                'name': fixture.name, 'dimensions': [len(fixture.center)] + [w.shape[0] for w in fixture.weights],
                'refinement_rounds': budget, 'input_l1_budget': fixture.budget,
                'prediction': prediction, 'oracle_robust': robust,
                'proved': certificate.proved, 'margins': list(certificate.competitor_lower_differences),
                'baseline_output_times': [int(v) for v in baseline_layers[-1]],
                'baseline_all_terminal': bool(np.all(baseline_layers[-1] == domain.terminal)),
                'seconds': result.seconds, 'checked_inputs': len(executions),
                'statistics': asdict(result.statistics), 'timing': asdict(result.timing), 'size': asdict(result.size),
                'plane_selection_trials': result.plane_selection_trials,
                'plane_selection_improvements': result.plane_selection_improvements,
            })
    finally:
        verifier.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--random-cases', type=int, default=24)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rounds', type=int, nargs='+', default=[0, 1, 2, 4, 8])
    parser.add_argument('--mnist-data', type=Path, help='existing MNIST raw directory; no download')
    parser.add_argument('--deep-depths', type=int, nargs='+', default=[], help='additional hidden depths, width three, L1 budget one')
    parser.add_argument('--plane-trials', type=int, default=128, help='maximum final-margin plane trials per refinement call')
    args = parser.parse_args()
    budgets = tuple(args.rounds)
    if args.random_cases < 0 or not budgets or budgets[0] != 0 or any(a >= b for a, b in zip(budgets, budgets[1:])):
        parser.error('rounds must start at zero and increase; random case count must be nonnegative')
    if any(depth < 1 for depth in args.deep_depths) or args.plane_trials < 0:
        parser.error('deep depths must be positive')
    rng = np.random.default_rng(args.seed)
    cases = [LocalCase('signed_reference', (200., -200.), (0, 0), (4, 4))]
    choices = np.asarray([-200., -150., -100., -50., 0., 50., 100., 150., 200., 250.])
    for index in range(args.random_cases):
        dimension = 2 + index % 3
        w = tuple(float(v) for v in rng.choice(choices, dimension))
        lo = tuple(int(v) for v in rng.integers(0, 3, dimension))
        hi = tuple(int(v) for v in rng.integers(np.asarray(lo), 5))
        cases.append(LocalCase(f'random_local_{index:03}', w, lo, hi))
    if args.mnist_data is not None:
        path = args.mnist_data / 't10k-images-idx3-ubyte'
        matrix = np.load(PROJECT_ROOT / 'models/if/5_784_100_100_10/weights_0.npy').reshape(100, 784)
        with path.open('rb') as stream:
            if struct.unpack('>IIII', stream.read(16)) != (2051, 10000, 28, 28):
                raise ValueError('unexpected MNIST test image header')
            for sample in (6252, 1731, 6340, 576, 6363):
                stream.seek(16 + sample * 784)
                image = np.frombuffer(stream.read(784), dtype=np.uint8).astype(np.int64)
                center = (255 - image) * 4 // 255
                cases.append(LocalCase(f'mnist_s{sample}_first_neuron_linf3', tuple(float(v) for v in matrix[0]),
                                       tuple(int(v) for v in np.maximum(center - 3, 0)),
                                       tuple(int(v) for v in np.minimum(center + 3, 4)), tuple(int(v) for v in center)))
    local_rows = []
    midpoint_witnesses = {}
    for case in cases:
        rows, witness = local_audit(case, budgets, args.seed)
        local_rows.extend(rows)
        if witness is not None:
            midpoint_witnesses[case.name] = asdict(witness)
        print(f'Local {case.name}: {len(local_rows)} observations', flush=True)
    network_rows = []
    network_cases = fixtures(args.random_cases, args.seed)
    if args.deep_depths:
        network_cases.extend(deep_fixtures(tuple(args.deep_depths), 1, (1,), 3, args.seed))
    for fixture in network_cases:
        network_rows.extend(network_audit(fixture, budgets, args.plane_trials))
    payload = {
        'config': {'refinement_rounds': budgets, 'seed': args.seed, 'random_cases': args.random_cases,
                   'deep_depths': args.deep_depths,
                   'max_plane_trials': args.plane_trials,
                   'solver': 'Gurobi continuous LP; exact dyadic dual residual repair',
                   'smt_queries': 0, 'gurobi_version': gp.gurobi.version(), 'numpy_version': np.__version__,
                   'mnist_scope': 'first-layer first neuron only; not full-network verification'},
        'local_cases': [asdict(case) for case in cases],
        'midpoint_witnesses': midpoint_witnesses,
        'network_cases': [{'name': case.name, 'weights': [w.tolist() for w in case.weights],
                           'center': case.center, 'budget': case.budget, 'steps': case.steps}
                          for case in network_cases],
        'local_rows': local_rows, 'network_rows': network_rows,
        'source_sha256': {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (PROJECT_ROOT / 'code/snnverify/verification/if_incremental.py',
                                       PROJECT_ROOT / 'code/snnverify/verification/if_affine.py', Path(__file__))},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Saved {len(local_rows)} local and {len(network_rows)} network observations to {args.output}', flush=True)


if __name__ == '__main__':
    main()
