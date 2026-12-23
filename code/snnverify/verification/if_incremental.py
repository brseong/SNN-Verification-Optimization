"""Persistent Gurobi LP relaxations and incremental, certified IF planes.

Arrival indicators, their shared input time, threshold states and prefix OR
are kept in one polyhedron. Binary threshold cover inequalities strengthen
it without enumerating input orders or querying an SMT solver. Every LP
dual is repaired into an affine certificate using exact dyadic arithmetic;
an unfinished solve cannot replace an already valid plane.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from enum import Enum, auto
from fractions import Fraction
from math import ceil, isfinite
import time
from typing import Sequence

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from snnverify.verification.if_affine import (
    AffineBoundSide, FloatAffineForm, FloatAffineLayer, IFAffineCertificate, IFAffineLPError, IFAffineRelaxation,
    IFAffineTimeout, IFLayerTimeInterval, IFLPStatistics, IFNeuronAffineBounds, IFTimeDomain, IFTimeNorm,
    _FloatPlanes, _backward_float, _float_support, _if_voltage_data, fit_if_neuron_affine, verify_if_affine,
)


def _rounded(value: Fraction, upward: bool) -> float:
    result = float(value)
    if not isfinite(result):
        raise ArithmeticError("nonfinite IF relaxation coefficient")
    if (upward and Fraction.from_float(result) < value):
        result = float(np.nextafter(result, np.inf))
    if (not upward and Fraction.from_float(result) > value):
        result = float(np.nextafter(result, -np.inf))
    return result


@dataclass(frozen=True)
class IFMidpointWitness:
    """Two genuine executions averaging to the box midpoint, both attaining
    the universal earliest time. This proves a matching local lower optimum.
    """
    first: tuple[int, ...]
    second: tuple[int, ...]
    firing_time: int


def find_if_midpoint_minimum(
    weights: Sequence[float], lower: Sequence[int], upper: Sequence[int], *,
    threshold: float = 100., terminal: int = 4, delay: int = 1,
) -> IFMidpointWitness | None:
    """A cheap constructive optimality test, not a complete decision method.

    Both executions are certified using exact voltage sums and the shared
    float64 enclosure. Failure to construct a pair says nothing about optimum.
    """
    fit_if_neuron_affine(weights, lower, upper, threshold=threshold, terminal=terminal,
                        delay=delay, relaxation=IFAffineRelaxation.TIME_GRID)
    lo, hi = tuple(int(v) for v in lower), tuple(int(v) for v in upper)
    w, error = _if_voltage_data(tuple(float(v) for v in weights), lo, terminal, delay)
    first = [(a + b) // 2 for a, b in zip(lo, hi)]
    second = [a + b - value for a, b, value in zip(lo, hi, first)]
    positive = [a for value, a in zip(w, lo) if value > 0]
    if not positive:
        return IFMidpointWitness(tuple(first), tuple(second), terminal)
    instant = min(positive)
    candidates = []
    voltage = [Fraction(0), Fraction(0)]
    for index, (value, a, b) in enumerate(zip(w, lo, hi)):
        if not value:
            continue
        if value > 0 and a + b <= 2 * instant:
            first[index] = min(b, instant)
            second[index] = a + b - first[index]
            voltage[0] += value
            voltage[1] += value
        elif value < 0 and a + b >= 2 * (instant + 1):
            first[index] = max(a, instant + 1)
            second[index] = a + b - first[index]
        elif a <= instant < b:
            candidates.append(index)
        elif b <= instant:
            voltage[0] += value
            voltage[1] += value
    for index in sorted(candidates, key=lambda i: abs(w[i]), reverse=True):
        target = int(voltage[0] > voltage[1]) if w[index] > 0 else int(voltage[0] < voltage[1])
        first[index], second[index] = ((lo[index], hi[index]) if target == 0 else (hi[index], lo[index]))
        voltage[target] += w[index]
    theta = Fraction.from_float(float(threshold))
    for point in (first, second):
        exact = sum((value for value, arrival in zip(w, point) if arrival <= instant), Fraction(0))
        if exact - error <= theta:
            return None
    return IFMidpointWitness(tuple(first), tuple(second), min(terminal, instant + delay))


class _CrossingCondition(Enum):
    EITHER = auto()
    CROSSING = auto()
    NONCROSSING = auto()


class _LPQueryKind(Enum):
    POINT = auto()
    RESIDUAL = auto()


@dataclass(frozen=True)
class _Gate:
    crossing: int | None
    arrivals: tuple[int, ...]
    weights: tuple[Fraction, ...]
    minimum: Fraction
    maximum: Fraction
    threshold_lower: Fraction
    threshold_upper: Fraction
    scale: int | None = None
    condition: _CrossingCondition = _CrossingCondition.EITHER


def _cover_sufficient(gate: _Gate, condition: _CrossingCondition, weight: Fraction) -> bool:
    return (gate.maximum - weight <= gate.threshold_lower if condition is _CrossingCondition.CROSSING
            else gate.minimum + weight > gate.threshold_upper)


@dataclass(frozen=True)
class _Row:
    terms: tuple[tuple[int, float], ...]
    rhs: float


class _IFRelaxation:
    """A bounded, continuous outer relaxation of one integer IF neuron."""

    def __init__(self, env: gp.Env, weights: tuple[float, ...], lower: tuple[int, ...],
                 upper: tuple[int, ...], threshold: float, terminal: int, delay: int,
                 input_domain: IFTimeDomain | None) -> None:
        self.model = gp.Model(env=env)
        self.model.Params.Method = 1  # Reuse the simplex basis after adding cuts.
        self.model.Params.Threads = 1
        self.model.Params.FeasibilityTol = 1e-9
        self.model.Params.OptimalityTol = 1e-9
        self.variables: list[gp.Var] = []
        self.bounds: list[tuple[Fraction, Fraction]] = []
        self.rows: list[_Row] = []
        self.constraints: list[gp.Constr] = []
        self.known_rows: set[_Row] = set()
        self.anchors: list[tuple[int, int, tuple[int, ...], gp.Constr]] = []
        self.input_variables: dict[int, int] = {}
        self.dimension = len(weights)
        self.lower, self.upper = lower, upper
        self.gates: list[_Gate] = []
        self.prefix: list[int] = []
        self.domain_rows: list[_Row] = []
        self.domain_added = False
        self.components: list[tuple[int, dict[int, int]]] = []
        self.voltages: list[tuple[Fraction, tuple[tuple[int, float], ...]]] = []
        self.terminal = terminal
        self.completed_rounds = 0
        self.exhausted = False
        self.first_event_added = False
        self.reference: tuple[Fraction, ...] | None = None
        self.solves = 0
        self.solver_seconds = 0.
        self.certificate_seconds = 0.
        fractions, error = _if_voltage_data(weights, lower, terminal, delay)
        theta = Fraction.from_float(float(threshold))
        self.threshold_lower, self.threshold_upper = theta - error, theta + error
        arrivals: dict[tuple[int, int], int] = {}
        for index, (weight, lo, hi) in enumerate(zip(fractions, lower, upper)):
            if not weight or lo == hi or lo >= terminal - delay:
                continue
            indices = tuple(self._variable(0, 1) for _ in range(lo, hi))
            for instant, variable in zip(range(lo, hi), indices):
                arrivals[index, instant] = variable
            for first, second in zip(indices, indices[1:]):
                self._row({first: 1., second: -1.}, 0.)
            # For integer s, sum_{t=lo}^{hi-1} 1[s<=t] = hi-s.
            input_variable = self._variable(lo, hi)
            self.input_variables[index] = input_variable
            constraint = self.model.addConstr(
                gp.quicksum(self.variables[j] for j in indices) + self.variables[input_variable] == hi)
            self.anchors.append((index, hi, indices, constraint))
        if input_domain is not None and input_domain.norm is IFTimeNorm.L1:
            # For a genuine integer arrival, this is exactly |s_i-center_i|:
            # |hi-center_i| + sum_t (|t-center_i|-|t+1-center_i|) q_i,t.
            # Unlike |mean(s_i)-center_i|, it charges mixtures of early and
            # late arrivals even when their mean is the baseline input time.
            cost: dict[int, float] = {}
            constant = 0
            for index, hi, indices, _ in self.anchors:
                center = input_domain.center[index]
                constant += abs(hi - center)
                for instant, variable in zip(range(lower[index], hi), indices):
                    cost[variable] = float(abs(instant - center) - abs(instant + 1 - center))
            rhs = float(input_domain.remaining_budget - constant)
            self.domain_rows.append(_Row(tuple(sorted(cost.items())), rhs))
            # A sparse set of guaranteed input time gaps. Select up to four
            # influential coordinates per baseline time level; the validity
            # check is exact and independent of this heuristic selection.
            groups: dict[int, list[int]] = {}
            for index, _, _, _ in self.anchors:
                groups.setdefault(input_domain.center[index], []).append(index)
            selected = [i for group in groups.values()
                        for i in sorted(group, key=lambda i: abs(fractions[i]), reverse=True)[:4]]

            def arrival(index: int, instant: int) -> tuple[int | None, int]:
                if instant < lower[index]:
                    return None, 0
                if instant >= upper[index]:
                    return None, 1
                return arrivals[index, instant], 0

            for early in selected:
                for late in selected:
                    if early == late:
                        continue
                    gap = input_domain.minimum_time_gap(late, early)
                    if gap < 0:
                        continue
                    for instant in range(terminal):
                        late_variable, first_constant = arrival(late, instant)
                        early_variable, second_constant = arrival(early, instant - gap)
                        terms: dict[int, float] = {}
                        if late_variable is not None:
                            terms[late_variable] = 1.
                        if early_variable is not None:
                            terms[early_variable] = terms.get(early_variable, 0.) - 1.
                        rhs = float(second_constant - first_constant)
                        if terms or rhs < 0:
                            self.domain_rows.append(_Row(tuple(sorted(terms.items())), rhs))
        for instant in range(max(0, terminal - delay)):
            fixed = sum((weight for weight, hi in zip(fractions, upper) if hi <= instant), Fraction(0))
            uncertain = [(arrivals[index, instant], weight)
                         for index, (weight, lo, hi) in enumerate(zip(fractions, lower, upper))
                         if weight and lo <= instant < hi]
            self.voltages.append((fixed, tuple((j, float(w)) for j, w in uncertain)))
            minimum = fixed + sum((min(weight, Fraction(0)) for _, weight in uncertain), Fraction(0))
            maximum = fixed + sum((max(weight, Fraction(0)) for _, weight in uncertain), Fraction(0))
            low_theta, high_theta = theta - error, theta + error
            stable_zero = maximum <= low_theta
            stable_one = minimum > high_theta
            crossing = self._variable(int(stable_one), int(not stable_zero))
            if not stable_zero and not stable_one:
                # Outward rounding weakens each inequality in its safe direction.
                big_m = _rounded(max(maximum - high_theta, Fraction(0)), True)
                terms = {j: float(w) for j, w in uncertain}
                terms[crossing] = -big_m
                self._row(terms, _rounded(high_theta - fixed, True))
                big_m = _rounded(max(low_theta - minimum, Fraction(0)), False)
                terms = {j: -float(w) for j, w in uncertain}
                terms[crossing] = big_m
                self._row(terms, _rounded(fixed - minimum, True))
                self.gates.append(_Gate(crossing, tuple(j for j, _ in uncertain),
                                        tuple(w for _, w in uncertain), minimum, maximum,
                                        low_theta, high_theta))
            prefix = self._variable(0, 1)
            self._row({crossing: 1., prefix: -1.}, 0.)
            if self.prefix:
                previous = self.prefix[-1]
                self._row({previous: 1., prefix: -1.}, 0.)
                self._row({prefix: 1., previous: -1., crossing: -1.}, 0.)
            else:
                self._row({prefix: 1., crossing: -1.}, 0.)
            self.prefix.append(prefix)
            # A first crossing by t requires enough positive inputs to have
            # arrived by t. Inhibition arriving after that crossing cannot
            # revoke it. Conversely, a sufficient current positive cover
            # still guarantees a past crossing under worst-case inhibition.
            positive = [(arrivals[index, instant], weight)
                        for index, (weight, lo, hi) in enumerate(zip(fractions, lower, upper))
                        if weight > 0 and lo <= instant < hi]
            prefix_minimum = sum((weight for weight, lo, hi in zip(fractions, lower, upper)
                                  if (weight > 0 and hi <= instant) or (weight < 0 and lo <= instant)), Fraction(0))
            prefix_maximum = sum((weight for weight, lo, hi in zip(fractions, lower, upper)
                                  if (weight > 0 and lo <= instant) or (weight < 0 and hi == 0)), Fraction(0))
            self.gates.append(_Gate(prefix, tuple(j for j, _ in positive),
                                    tuple(w for _, w in positive), prefix_minimum, prefix_maximum,
                                    low_theta, high_theta))

    def add_first_event_relaxation(self) -> int:
        """Couple all arrival times with the first crossing, using continuous
        disaggregation over the fixed set of output bins. This enumerates
        neither input assignments nor input orders and introduces no integers.
        """
        if self.first_event_added:
            return 0
        before = len(self.rows)
        choices = tuple(self._variable(0, 1) for _ in range(len(self.prefix) + 1))
        self._equality({j: 1. for j in choices}, 1.)
        cloned: list[dict[int, int]] = []
        for choice in choices:
            copies: dict[int, int] = {}
            for _, _, indices, _ in self.anchors:
                chain = []
                for original in indices:
                    copy = self._variable(0, 1)
                    copies[original] = copy
                    chain.append(copy)
                    self._row({copy: 1., choice: -1.}, 0.)
                for first, second in zip(chain, chain[1:]):
                    self._row({first: 1., second: -1.}, 0.)
            cloned.append(copies)
            self.components.append((choice, copies))
            if self.domain_added:
                self._component_domain_rows(choice, copies)
        for _, _, indices, _ in self.anchors:
            for original in indices:
                terms = {copies[original]: -1. for copies in cloned}
                terms[original] = 1.
                self._equality(terms, 0.)
        for instant, prefix in enumerate(self.prefix):
            terms = {j: -1. for j in choices[:instant + 1]}
            terms[prefix] = 1.
            self._equality(terms, 0.)
        for first, (choice, copies) in enumerate(zip(choices, cloned)):
            for instant, (constant, voltage) in enumerate(self.voltages):
                if instant > first:
                    break
                if instant < first:
                    terms = {copies[j]: value for j, value in voltage}
                    terms[choice] = -_rounded(self.threshold_upper - constant, True)
                else:
                    terms = {copies[j]: -value for j, value in voltage}
                    terms[choice] = _rounded(self.threshold_lower - constant, False)
                self._row(terms, 0.)
                # Apply the same binary-arrival covers within this first-event
                # component, scaled by its continuous mixture weight. Global
                # covers alone need not constrain a component's fractional
                # arrivals. The convex combination of valid scaled inequalities
                # remains valid for every original execution.
                weights = tuple(Fraction.from_float(value) for _, value in voltage)
                minimum = constant + sum((min(w, Fraction(0)) for w in weights), Fraction(0))
                maximum = constant + sum((max(w, Fraction(0)) for w in weights), Fraction(0))
                condition = (_CrossingCondition.NONCROSSING if instant < first else _CrossingCondition.CROSSING)
                self.gates.append(_Gate(choice if condition is _CrossingCondition.CROSSING else None,
                                        tuple(copies[j] for j, _ in voltage), weights,
                                        minimum, maximum, self.threshold_lower, self.threshold_upper,
                                        choice, condition))
        self.first_event_added = True
        self.exhausted = False
        return len(self.rows) - before

    def _component_domain_rows(self, choice: int, copies: dict[int, int]) -> None:
        for row in self.domain_rows:
            terms = {copies[j]: value for j, value in row.terms}
            terms[choice] = -row.rhs
            self._row(terms, 0.)

    def add_input_domain(self) -> int:
        if self.domain_added:
            return 0
        before = len(self.rows)
        for row in self.domain_rows:
            self._row(dict(row.terms), row.rhs)
        for choice, copies in self.components:
            self._component_domain_rows(choice, copies)
        self.domain_added = True
        self.exhausted = False
        return len(self.rows) - before

    def _equality(self, terms: dict[int, float], rhs: float) -> None:
        self._row(terms, rhs)
        self._row({j: -value for j, value in terms.items()}, -rhs)

    def _variable(self, lower: int, upper: int) -> int:
        index = len(self.variables)
        self.variables.append(self.model.addVar(lb=lower, ub=upper))
        self.bounds.append((Fraction(lower), Fraction(upper)))
        return index

    def _row(self, terms: dict[int, float], rhs: float) -> bool:
        row = _Row(tuple(sorted((j, value) for j, value in terms.items() if value)), rhs)
        if row in self.known_rows:
            return False
        self.known_rows.add(row)
        self.rows.append(row)
        self.constraints.append(self.model.addConstr(
            gp.LinExpr([v for _, v in row.terms], [self.variables[j] for j, _ in row.terms]) <= rhs))
        return True

    def solve(self, output_scale: int, reference: tuple[Fraction, ...] | None, deadline: float | None,
              template: tuple[float, ...] | None = None,
              *, kind: _LPQueryKind = _LPQueryKind.POINT,
              ) -> tuple[FloatAffineForm, tuple[float, ...]] | None:
        if (kind is _LPQueryKind.POINT) != (reference is not None):
            raise ValueError("point queries require a reference; residual queries release it")
        remaining = float('inf') if deadline is None else deadline - time.perf_counter()
        if remaining <= 0:
            return None
        self.model.Params.TimeLimit = remaining
        for index, variable in self.input_variables.items():
            self.variables[variable].LB = self.lower[index] if reference is None else float(reference[index])
            self.variables[variable].UB = self.upper[index] if reference is None else float(reference[index])
        # y = terminal - sum(prefix), preserving the first crossing after inhibition.
        costs = {j: Fraction(-output_scale) for j in self.prefix}
        constant = Fraction(output_scale * self.terminal)
        if kind is _LPQueryKind.RESIDUAL:
            template = template if template is not None else (0.,) * self.dimension
            for index, value in enumerate(template):
                if value:
                    if index in self.input_variables:
                        costs[self.input_variables[index]] = -output_scale * Fraction.from_float(value)
                    elif self.lower[index] == self.upper[index]:
                        constant -= output_scale * Fraction.from_float(value) * self.lower[index]
                    else:
                        raise ValueError("template uses an unrepresented variable input")
        self.model.setObjective(float(constant) + gp.LinExpr(
            [float(v) for v in costs.values()], [self.variables[j] for j in costs]), GRB.MINIMIZE)
        started = time.perf_counter()
        try:
            self.model.optimize()
        except gp.GurobiError as error:
            raise IFAffineLPError(f"incremental IF solver error: {error}") from error
        self.solves += 1
        self.solver_seconds += time.perf_counter() - started
        if self.model.Status in (GRB.TIME_LIMIT, GRB.INTERRUPTED, GRB.ITERATION_LIMIT):
            return None
        if self.model.Status != GRB.OPTIMAL:
            raise IFAffineLPError(f"incremental IF relaxation status {self.model.Status}")
        started = time.perf_counter()
        # Any nonpositive inequality multipliers and free equality multipliers
        # yield a valid dual bound after minimizing the stationarity residual
        # over the explicit variable box. No solver feasibility tolerance is
        # trusted for certificate validity.
        residual = [costs.get(j, Fraction(0)) for j in range(len(self.variables))]
        intercept = constant
        coefficients = list(template) if template is not None else [0.] * self.dimension
        for row, constraint in zip(self.rows, self.constraints):
            dual = float(constraint.Pi)
            if not isfinite(dual):
                raise ArithmeticError("nonfinite IF relaxation dual")
            multiplier = Fraction.from_float(min(0., dual))
            if not multiplier:
                continue
            intercept += multiplier * Fraction.from_float(row.rhs)
            for j, value in row.terms:
                residual[j] -= multiplier * Fraction.from_float(value)
        for index, hi, indices, constraint in self.anchors:
            dual = float(constraint.Pi)
            if not isfinite(dual):
                raise ArithmeticError("nonfinite IF arrival dual")
            multiplier = Fraction.from_float(dual)
            if kind is _LPQueryKind.POINT:
                coefficients[index] = -dual
            else:
                residual[self.input_variables[index]] -= multiplier
            intercept += multiplier * hi
            for j in indices:
                residual[j] -= multiplier
        intercept += sum((min(value * lo, value * hi)
                          for value, (lo, hi) in zip(residual, self.bounds)), Fraction(0))
        lower = FloatAffineForm(tuple(coefficients), _rounded(intercept, False))
        if kind is _LPQueryKind.RESIDUAL:
            result = lower if output_scale > 0 else FloatAffineForm(lower.coefficients, -lower.intercept)
        else:
            result = lower if output_scale > 0 else FloatAffineForm(
                tuple(-a for a in lower.coefficients), -lower.intercept)
        values = tuple(float(variable.X) for variable in self.variables)
        self.certificate_seconds += time.perf_counter() - started
        return result, values

    def strengthen(self, values: tuple[float, ...]) -> int:
        """Greedy, exactly checked covers, also within first-event components."""
        added = 0
        for gate in self.gates:
            scale = 1. if gate.scale is None else values[gate.scale]
            favorable = [values[j] if w > 0 else scale - values[j]
                         for j, w in zip(gate.arrivals, gate.weights)]
            conditions = ((_CrossingCondition.CROSSING, _CrossingCondition.NONCROSSING)
                          if gate.condition is _CrossingCondition.EITHER else (gate.condition,))
            for condition in conditions:
                crossing_case = condition is _CrossingCondition.CROSSING
                costs = favorable if crossing_case else [scale - value for value in favorable]
                order = sorted(range(len(costs)), key=lambda i: costs[i] / float(abs(gate.weights[i])))
                subset: list[int] = []
                removed = Fraction(0)
                if not _cover_sufficient(gate, condition, removed):
                    for index in order:
                        subset.append(index)
                        removed += abs(gate.weights[index])
                        if _cover_sufficient(gate, condition, removed):
                            break
                    else:
                        continue
                kept = set(subset)
                for index in sorted(subset, key=lambda i: costs[i], reverse=True):
                    if _cover_sufficient(gate, condition, removed - abs(gate.weights[index])):
                        kept.remove(index)
                        removed -= abs(gate.weights[index])
                subset = [index for index in subset if index in kept]
                # A cover's validity depends only on exact weights and the
                # conservative crossing band, never on this fractional point.
                sign = -1. if crossing_case else 1.
                terms = {gate.arrivals[i]: sign if gate.weights[i] > 0 else -sign for i in subset}
                negative = sum(gate.weights[i] < 0 for i in subset)
                if gate.crossing is not None:
                    terms[gate.crossing] = terms.get(gate.crossing, 0.) - sign
                rhs = float(negative if crossing_case else len(subset) - 1 - negative)
                if gate.scale is not None:
                    terms[gate.scale] = terms.get(gate.scale, 0.) - rhs
                    rhs = 0.
                if sum(v * values[j] for j, v in terms.items()) > rhs + 1e-8:
                    added += self._row(terms, rhs)
        return added

    def close(self) -> None:
        self.model.dispose()


@dataclass
class _NeuronState:
    lower: list[FloatAffineForm]
    upper: list[FloatAffineForm]
    reference: tuple[Fraction, ...]
    relaxation: _IFRelaxation | None = None


@dataclass
class IFIncrementalTiming:
    model_seconds: float = 0.
    solver_seconds: float = 0.
    certificate_seconds: float = 0.
    cut_seconds: float = 0.
    selection_seconds: float = 0.


@dataclass(frozen=True)
class IFIncrementalSize:
    models: int
    variables: int
    constraints: int
    planes: int


class IFIncrementalOptimizer:
    """Certified plane pools and one persistent continuous LP per input box.

    rounds=0 returns the existing analytical TIME_GRID certificate. Later
    rounds solve the joint relaxation and add threshold covers. When those
    stop producing cuts, a continuous first-output-bin disaggregation couples
    the whole history more tightly. The pool is
    retained; fit selects each side at the same box midpoint as DIRECT_LP.
    Use IFIncrementalVerifier to retain the best final CROWN margins as well.
    """

    def __init__(self, *, rounds: int = 0, deadline: float | None = None, cache_size: int = 32,
                 input_domain: IFTimeDomain | None = None) -> None:
        if rounds < 0 or cache_size < 1:
            raise ValueError("invalid incremental IF configuration")
        self.rounds = rounds
        self.deadline = deadline
        self.cache_size = cache_size
        self.statistics = IFLPStatistics()
        self.timing = IFIncrementalTiming()
        self.expired = False
        self._input_domain = input_domain
        self._states: OrderedDict[tuple[tuple[float, ...], tuple[int, ...], tuple[int, ...], float, int, int, IFTimeDomain | None], _NeuronState] = OrderedDict()
        self._env: gp.Env | None = None
        self.reference_inputs: tuple[tuple[float, ...], ...] | None = None

    def fit(self, weights: Sequence[float], lower: Sequence[int | Fraction], upper: Sequence[int | Fraction], *,
            threshold: float, terminal: int, delay: int = 1, layer: int = 0, neuron: int = 0,
            reference: Sequence[float | Fraction] | None = None) -> IFNeuronAffineBounds:
        w = tuple(float(value) for value in weights)
        lo, hi = tuple(int(value) for value in lower), tuple(int(value) for value in upper)
        if (any(value != source for value, source in zip(lo, lower))
                or any(value != source for value, source in zip(hi, upper))):
            raise ValueError("incremental IF requires an integer input box")
        context = self._input_domain if layer == 1 else None
        if context is not None and len(context.center) != len(w):
            raise ValueError("optimizer input domain dimension mismatch")
        key = (w, lo, hi, float(threshold), terminal, delay, context)
        state = self._states.get(key)
        if state is None:
            baseline = fit_if_neuron_affine(w, lo, hi, threshold=threshold, terminal=terminal,
                                            delay=delay, relaxation=IFAffineRelaxation.TIME_GRID)
            if not isinstance(baseline.lower, FloatAffineForm) or not isinstance(baseline.upper, FloatAffineForm):
                raise TypeError("time-grid baseline must return float64 affine forms")
            state = _NeuronState([baseline.lower], [baseline.upper], tuple(Fraction(a + b, 2) for a, b in zip(lo, hi)))
            self._states[key] = state
            self.statistics.certified_neurons += 1
        else:
            self.statistics.cache_hits += 1
        self._states.move_to_end(key)
        point = state.reference
        if reference is not None:
            if len(reference) != len(w) or any(not isfinite(float(v)) or v < a or v > b
                                                for v, a, b in zip(reference, lo, hi)):
                raise ValueError("reference must lie inside the local input box")
            point = tuple(Fraction(v) for v in reference)
        elif self.reference_inputs is not None and 1 <= layer <= len(self.reference_inputs):
            values = self.reference_inputs[layer - 1]
            if len(values) != len(w):
                raise ValueError("reference input dimension mismatch")
            point = tuple(Fraction.from_float(float(np.clip(v, a, b))) for v, a, b in zip(values, lo, hi))
        elif context is not None and context.norm is IFTimeNorm.L1 and self.rounds > 2:
            point = tuple(Fraction(max(a, min(b, v))) for v, a, b in zip(context.representative, lo, hi))
        while len(self._states) > self.cache_size:
            _, evicted = self._states.popitem(last=False)
            if evicted.relaxation is not None:
                evicted.relaxation.close()
        if self.rounds and state.relaxation is None and (self.deadline is None or time.perf_counter() < self.deadline):
            started = time.perf_counter()
            if self._env is None:
                self._env = gp.Env(empty=True)
                self._env.setParam('OutputFlag', 0)
                self._env.start()
            state.relaxation = _IFRelaxation(self._env, w, lo, hi, threshold, terminal, delay, context)
            self.timing.model_seconds += time.perf_counter() - started
        problem = state.relaxation
        if problem is not None:
            if self.rounds > 2 and not problem.domain_added and problem.domain_rows:
                started = time.perf_counter()
                self.statistics.added_constraints += problem.add_input_domain()
                self.timing.model_seconds += time.perf_counter() - started
            if problem.reference != point:
                problem.reference = point
                problem.exhausted = False
            while problem.completed_rounds < self.rounds:
                if problem.exhausted:
                    if problem.first_event_added:
                        break
                    if self.deadline is not None and time.perf_counter() >= self.deadline:
                        self.expired = True
                        return self._selected(state, point)
                    started = time.perf_counter()
                    self.statistics.added_constraints += problem.add_first_event_relaxation()
                    self.timing.model_seconds += time.perf_counter() - started
                added = 0
                queries: list[tuple[int, list[FloatAffineForm], tuple[Fraction, ...] | None,
                                    tuple[float, ...] | None, _LPQueryKind]] = [
                    (1, state.lower, point, None, _LPQueryKind.POINT),
                    (-1, state.upper, point, None, _LPQueryKind.POINT)]
                if problem.domain_added:
                    templates = [(0.,) * len(w)]
                    positive = [i for i in problem.input_variables if w[i] > 0]
                    if positive:
                        dominant = max(positive, key=lambda i: w[i])
                        axis = tuple(float(i == dominant) for i in range(len(w)))
                        templates.append(axis)
                    for slope_template in templates:
                        queries.extend(((1, state.lower, None, slope_template, _LPQueryKind.RESIDUAL),
                                        (-1, state.upper, None, slope_template, _LPQueryKind.RESIDUAL)))
                for output_scale, pool, query_point, query_template, query_kind in queries:
                    started = time.perf_counter()
                    solves, solver_seconds, certificate_seconds = problem.solves, problem.solver_seconds, problem.certificate_seconds
                    result = problem.solve(output_scale, query_point, self.deadline, query_template, kind=query_kind)
                    self.statistics.lp_seconds += time.perf_counter() - started
                    self.statistics.lp_solves += problem.solves - solves
                    self.timing.solver_seconds += problem.solver_seconds - solver_seconds
                    self.timing.certificate_seconds += problem.certificate_seconds - certificate_seconds
                    if result is None:
                        self.expired = True
                        return self._selected(state, point)
                    plane, values = result
                    pool.append(plane)
                    started = time.perf_counter()
                    count = problem.strengthen(values)
                    self.timing.cut_seconds += time.perf_counter() - started
                    self.statistics.added_constraints += count
                    added += count
                problem.completed_rounds += 1
                problem.exhausted = added == 0
        elif self.rounds:
            self.expired = True
        return self._selected(state, point)

    @staticmethod
    def _selected(state: _NeuronState, reference: tuple[Fraction, ...]) -> IFNeuronAffineBounds:
        return IFNeuronAffineBounds(max(state.lower, key=lambda form: form.evaluate(reference)),
                                   min(state.upper, key=lambda form: form.evaluate(reference)), 0, 0)

    def plane_pool(self, weights: Sequence[float], lower: Sequence[int], upper: Sequence[int], *,
                   threshold: float, terminal: int, layer: int
                   ) -> tuple[tuple[FloatAffineForm, ...], tuple[FloatAffineForm, ...]]:
        """Only return planes certified for this exact box and domain context."""
        key = (tuple(float(v) for v in weights), tuple(int(v) for v in lower),
               tuple(int(v) for v in upper), float(threshold), terminal, 1,
               self._input_domain if layer == 1 else None)
        state = self._states.get(key)
        return (tuple(state.lower), tuple(state.upper)) if state is not None else ((), ())

    def close(self) -> None:
        for state in self._states.values():
            if state.relaxation is not None:
                state.relaxation.close()
        self._states.clear()
        if self._env is not None:
            self._env.dispose()
            self._env = None

    @property
    def input_domain(self) -> IFTimeDomain | None:
        return self._input_domain

    @property
    def relaxation(self) -> IFAffineRelaxation:
        return IFAffineRelaxation.INCREMENTAL

    def record_fixed_neuron(self) -> None:
        self.statistics.fixed_neurons += 1

    @property
    def size(self) -> IFIncrementalSize:
        problems = [state.relaxation for state in self._states.values() if state.relaxation is not None]
        return IFIncrementalSize(len(problems), sum(len(problem.variables) for problem in problems),
                                 sum(len(problem.rows) + len(problem.anchors) for problem in problems),
                                 sum(len(state.lower) + len(state.upper) for state in self._states.values()))


@dataclass(frozen=True)
class IFIncrementalResult:
    certificate: IFAffineCertificate
    requested_rounds: int
    expired: bool
    seconds: float
    statistics: IFLPStatistics
    timing: IFIncrementalTiming
    size: IFIncrementalSize
    error: str | None
    plane_selection_trials: int
    plane_selection_improvements: int


class IFIncrementalVerifier:
    """One fixed network/domain; retain every valid class-margin improvement.

    layer_intervals, when given, must enclose every layer's firing times on
    this same domain (for example the BC-IBP union over budget splits). They
    replace the weaker intervals CROWN would derive from its own planes.
    """

    def __init__(self, weights: Sequence[np.ndarray], domain: IFTimeDomain, prediction: int, *,
                 threshold: float = 100., cache_size: int = 1024, max_plane_trials: int = 128,
                 layer_intervals: Sequence[IFLayerTimeInterval] | None = None) -> None:
        if max_plane_trials < 0:
            raise ValueError("plane-selection budget must be nonnegative")
        self.weights = tuple(np.array(row, dtype=np.float64, copy=True) for row in weights)
        for matrix in self.weights:
            matrix.setflags(write=False)
        self.domain = domain
        self.prediction = prediction
        self.threshold = threshold
        self.optimizer = IFIncrementalOptimizer(cache_size=cache_size, input_domain=domain)
        self.certificate: IFAffineCertificate | None = None
        self.max_plane_trials = max_plane_trials
        self.layer_intervals = layer_intervals
        self.plane_selection_trials = 0
        self.plane_selection_improvements = 0

    def refine(self, rounds: int, *, timeout: float | None = None) -> IFIncrementalResult:
        if rounds < self.optimizer.rounds or (timeout is not None and (not isfinite(timeout) or timeout <= 0)):
            raise ValueError("round budget must not decrease; timeout must be positive")
        started = time.perf_counter()
        # Establish the incumbent before any optional expensive work.
        if self.certificate is None:
            self.certificate = verify_if_affine(self.weights, self.domain, self.prediction,
                                                threshold=self.threshold, relaxation=IFAffineRelaxation.INCREMENTAL,
                                                layer_intervals=self.layer_intervals, optimizer=self.optimizer)
        self.optimizer.rounds = rounds
        # First establish useful midpoint planes. With further work, seek
        # supports near an input minimizing the current weakest class margin;
        # a locally optimal midpoint plane can be globally unhelpful to CROWN.
        self.optimizer.reference_inputs = self._margin_references() if rounds > 2 else None
        self.optimizer.deadline = None if timeout is None else time.perf_counter() + timeout
        self.optimizer.expired = False
        error_message = None
        try:
            candidate = verify_if_affine(self.weights, self.domain, self.prediction, threshold=self.threshold,
                                         relaxation=IFAffineRelaxation.INCREMENTAL, layer_intervals=self.layer_intervals,
                                         deadline=self.optimizer.deadline, optimizer=self.optimizer)
            if rounds > 2:
                candidate = self._select_for_margins(candidate)
        except IFAffineTimeout:
            self.optimizer.expired = True
        except (IFAffineLPError, gp.GurobiError) as error:
            error_message = str(error)
        else:
            previous = self.certificate
            selected = [new > old for new, old in zip(candidate.competitor_lower_differences,
                                                     previous.competitor_lower_differences)]
            differences = tuple(new if keep else old for keep, new, old in zip(
                selected, candidate.competitor_lower_differences, previous.competitor_lower_differences))
            forms = tuple(new if keep else old for keep, new, old in zip(
                selected, candidate.competitor_lower_forms, previous.competitor_lower_forms))
            integers = tuple(ceil(value) for value in differences)
            proved = all(i == self.prediction or value >= int(i < self.prediction)
                         for i, value in enumerate(integers))
            self.certificate = replace(candidate, proved=proved, competitor_lower_differences=differences,
                                       integer_competitor_lower_differences=integers, competitor_lower_forms=forms)
        return IFIncrementalResult(self.certificate, rounds, self.optimizer.expired,
                                   time.perf_counter() - started, replace(self.optimizer.statistics),
                                   replace(self.optimizer.timing), self.optimizer.size, error_message,
                                   self.plane_selection_trials, self.plane_selection_improvements)

    def _select_for_margins(self, certificate: IFAffineCertificate) -> IFAffineCertificate:
        """Bounded coordinate search over certified planes, scoring each
        trial through the common CROWN backward pass and guarded input support.
        No local midpoint tie rule determines the final class-margin choice.
        """
        started = time.perf_counter()
        layers = []
        for layer in certificate.layers:
            if not isinstance(layer, FloatAffineLayer):
                raise TypeError("incremental selection requires float64 CROWN layers")
            layers.append(layer)
        history = [layer.local for layer in layers]
        differences = list(certificate.competitor_lower_differences)
        forms = list(certificate.competitor_lower_forms)
        trials = 0
        competitors = sorted((i for i in range(len(forms)) if i != self.prediction),
                             key=lambda i: differences[i] - int(i < self.prediction))
        for other in competitors:
            specification = np.zeros((1, len(forms)))
            specification[0, other], specification[0, self.prediction] = 1., -1.
            ranking = []
            for index, layer in enumerate(layers):
                incoming = _backward_float(history[index + 1:], specification, AffineBoundSide.LOWER, None)
                for neuron, coefficient in enumerate(incoming.coefficients[0]):
                    width = layer.maximum_time[neuron] - layer.minimum_time[neuron]
                    if coefficient and width:
                        ranking.append((abs(coefficient) * width, index, neuron))
            for _, index, neuron in sorted(ranking, reverse=True):
                lo = tuple(int(v) for v in self.domain.lower) if index == 0 else layers[index - 1].minimum_time
                hi = tuple(int(v) for v in self.domain.upper) if index == 0 else layers[index - 1].maximum_time
                low_pool, high_pool = self.optimizer.plane_pool(self.weights[index][neuron], lo, hi,
                                                                threshold=self.threshold, terminal=self.domain.terminal,
                                                                layer=index + 1)
                incoming = _backward_float(history[index + 1:], specification, AffineBoundSide.LOWER, None)
                side = AffineBoundSide.LOWER if incoming.coefficients[0, neuron] > 0 else AffineBoundSide.UPPER
                pool = low_pool if side is AffineBoundSide.LOWER else high_pool
                for plane in reversed(tuple(dict.fromkeys(pool))):
                    if self.optimizer.deadline is not None and time.perf_counter() >= self.optimizer.deadline:
                        self.optimizer.expired = True
                        break
                    if trials >= self.max_plane_trials:
                        break
                    local = history[index]
                    selected = local.lower if side is AffineBoundSide.LOWER else local.upper
                    if tuple(selected.coefficients[neuron]) == plane.coefficients and selected.intercepts[neuron] == plane.intercept:
                        continue
                    coefficients, intercepts = selected.coefficients.copy(), selected.intercepts.copy()
                    coefficients[neuron], intercepts[neuron] = plane.coefficients, plane.intercept
                    updated = _FloatPlanes(coefficients, intercepts)
                    trial_history = history.copy()
                    trial_history[index] = (replace(local, lower=updated) if side is AffineBoundSide.LOWER
                                            else replace(local, upper=updated))
                    margin = _backward_float(trial_history, specification, AffineBoundSide.LOWER, None)
                    value = float(_float_support(self.domain, margin, AffineBoundSide.LOWER)[0])
                    trials += 1
                    if value > differences[other] + 1e-12:
                        differences[other] = value
                        forms[other] = margin.forms()[0]
                        history = trial_history
                        self.plane_selection_improvements += 1
                if trials >= self.max_plane_trials or self.optimizer.expired:
                    break
            if trials >= self.max_plane_trials or self.optimizer.expired:
                break
        self.plane_selection_trials += trials
        self.optimizer.timing.selection_seconds += time.perf_counter() - started
        integers = tuple(ceil(value) for value in differences)
        proved = all(i == self.prediction or value >= int(i < self.prediction)
                     for i, value in enumerate(integers))
        return replace(certificate, proved=proved, competitor_lower_differences=tuple(differences),
                       integer_competitor_lower_differences=integers, competitor_lower_forms=tuple(forms))

    def _margin_references(self) -> tuple[tuple[float, ...], ...]:
        if self.certificate is None:
            raise RuntimeError("reference selection requires an incumbent")
        certificate = self.certificate
        competitors = [i for i in range(len(certificate.competitor_lower_forms)) if i != self.prediction]
        point = self.domain.representative
        if competitors:
            other = min(competitors, key=lambda i: certificate.competitor_lower_differences[i] - int(i < self.prediction))
            form = certificate.competitor_lower_forms[other]
            if any(form.coefficients):
                point = self.domain.extremal_point(form, AffineBoundSide.LOWER)
        references = [tuple(float(v) for v in point)]
        for layer in certificate.layers[:-1]:
            if not isinstance(layer, FloatAffineLayer):
                raise TypeError("incremental references require the common float64 CROWN path")
            lower = layer.lower_planes.coefficients @ np.asarray(point) + layer.lower_planes.intercepts
            upper = layer.upper_planes.coefficients @ np.asarray(point) + layer.upper_planes.intercepts
            # These are affine enclosure midpoints, not claimed exact forward
            # executions. Clipping merely chooses another LP reference point;
            # certificate validity does not depend on heuristic accuracy.
            middle = np.clip((lower + upper) / 2, layer.minimum_time, layer.maximum_time)
            references.append(tuple(float(v) for v in middle))
        return tuple(references)

    def close(self) -> None:
        self.optimizer.close()
