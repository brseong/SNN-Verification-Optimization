"""SMT-only optimal IF planes: quantifier elimination, then exact optimization.

An exact two-point midpoint certificate first handles provably constant optima
among all affine planes. Otherwise the unknowns are every slope and the intercept. Bounded integer input times
are universally quantified over the shared IF graph. Z3 eliminates these
quantifiers and optimizes the resulting linear-arithmetic formula. Independent
SMT checks prove graph validity and exclude every strictly better plane.
No external LP call or outer counterexample-generation loop is used. Quantifier
elimination can nevertheless expand exponentially; this is not a scalability
or enumeration-free guarantee.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from enum import StrEnum
from fractions import Fraction
import math
import time
from typing import Callable, Sequence

import numpy as np
import z3  # type: ignore[import-untyped]

from snnverify.verification.if_affine import (
    AffineBoundSide, AffineForm, FloatAffineForm, IFAffineRelaxation, IFAffineSolverError,
    IFNeuronAffineBounds, _IFIntegerGraph, _IFIntegerKey, _check_deadline,
    _integer_if_problem,
)


class IFAffineSMTError(IFAffineSolverError):
    """SMT did not establish an optimal valid plane."""


@dataclass
class IFSMTStatistics:
    qe_calls: int = 0
    qe_seconds: float = 0.0
    quantifier_free_nodes: int = 0
    solver_checks: int = 0
    optimization_seconds: float = 0.0
    validation_seconds: float = 0.0
    solver_max_memory_mb: float = 0.0
    certified_neurons: int = 0
    cache_hits: int = 0
    fixed_neurons: int = 0
    constant_optima: int = 0
    midpoint_obstructions: int = 0


class IFSMTProofKind(StrEnum):
    CONSTANT_MIDPOINT = "constant_midpoint_certificate"
    QUANTIFIER_ELIMINATION = "quantifier_elimination"


class IFSMTStage(StrEnum):
    MIDPOINT = "midpoint_certificate"
    QUANTIFIER_ELIMINATION = "quantifier_elimination"
    OPTIMIZATION = "optimization"
    OPTIMALITY = "optimality_check"
    VALIDITY = "validity_check"
    CERTIFIED = "certified"
    CACHE = "cache"


@dataclass(frozen=True)
class IFSMTProgress:
    stage: IFSMTStage
    layer: int
    neuron: int
    side: AffineBoundSide
    active_inputs: int
    statistics: IFSMTStatistics


@dataclass(frozen=True)
class IFSMTPlaneCertificate:
    side: AffineBoundSide
    form: AffineForm
    midpoint_value: Fraction
    active_inputs: tuple[int, ...]
    quantifier_free_nodes: int
    validity_proved: bool
    no_better_plane_proved: bool
    proof_kind: IFSMTProofKind
    midpoint_witness: tuple[tuple[int, ...], tuple[int, ...]] | None = None


@dataclass(frozen=True)
class IFSMTNeuronCertificate:
    lower: IFSMTPlaneCertificate
    upper: IFSMTPlaneCertificate

    @property
    def bounds(self) -> IFNeuronAffineBounds:
        return IFNeuronAffineBounds(self.lower.form, self.upper.form, 0, 0)


def _real(value: Fraction) -> z3.ArithRef:
    return z3.RealVal(f"{value.numerator}/{value.denominator}")


def _bounded_product(coefficient: z3.ArithRef, value: z3.ArithRef,
                     lower: int, upper: int) -> z3.ArithRef:
    """coefficient * bounded integer, without a variable-variable product."""
    return lower * coefficient + z3.Sum([
        z3.If(value >= step, coefficient, 0) for step in range(lower + 1, upper + 1)
    ])


def _fraction(value: z3.ArithRef) -> Fraction:
    if isinstance(value, z3.RatNumRef):
        return Fraction(value.numerator_as_long(), value.denominator_as_long())
    if isinstance(value, z3.IntNumRef):
        return Fraction(value.as_long())
    raise IFAffineSMTError(f"SMT returned a non-rational value: {value}")


def _node_count(expression: z3.ExprRef) -> int:
    pending, seen = [expression], set()
    while pending:
        current = pending.pop()
        if current.get_id() in seen:
            continue
        seen.add(current.get_id())
        if z3.is_quantifier(current):
            raise IFAffineSMTError("Z3 quantifier elimination left a quantified formula")
        pending.extend(current.children())
    return len(seen)


def _to_float(form: AffineForm, lower: Sequence[int], upper: Sequence[int],
              side: AffineBoundSide) -> FloatAffineForm:
    """Enclose rational coefficients over the whole box after conversion."""
    coefficients = tuple(float(value) for value in form.coefficients)
    if not np.isfinite(coefficients).all():
        raise IFAffineSMTError("SMT coefficients overflow float64")
    shifts = tuple(Fraction.from_float(converted) - exact
                   for converted, exact in zip(coefficients, form.coefficients))
    extrema = max if side is AffineBoundSide.LOWER else min
    correction = sum((extrema(shift * lo, shift * hi)
                      for shift, lo, hi in zip(shifts, lower, upper)), Fraction(0))
    target = form.intercept - correction
    intercept = float(target)
    if not math.isfinite(intercept):
        raise IFAffineSMTError("SMT intercept overflows float64")
    rounded = Fraction.from_float(intercept)
    if side is AffineBoundSide.LOWER and rounded > target:
        intercept = float(np.nextafter(intercept, -np.inf))
    elif side is AffineBoundSide.UPPER and rounded < target:
        intercept = float(np.nextafter(intercept, np.inf))
    if not math.isfinite(intercept):
        raise IFAffineSMTError("outward SMT intercept conversion overflows float64")
    return FloatAffineForm(coefficients, intercept)


class IFSMTOptimizer:
    """Free slopes and intercepts with exact local midpoint optimality.

    The graph is the canonical DIRECT_LP graph, including its float64 crossing
    band. Optimality refers to that relation and the local box midpoint, not
    joint optimization of all CROWN layers. Irrelevant coordinates are removed
    by the shared graph; zero slopes lift an optimum back to the full box.
    """

    relaxation = IFAffineRelaxation.DIRECT_SMT

    def __init__(self, *, deadline: float | None = None, cache_size: int = 1024,
                 on_progress: Callable[[IFSMTProgress], None] | None = None) -> None:
        if cache_size < 0:
            raise ValueError("invalid SMT cache size")
        self.deadline = deadline
        self.cache_size = cache_size
        self.statistics = IFSMTStatistics()
        self.on_progress = on_progress
        self.last_progress: IFSMTProgress | None = None
        self._layer = self._neuron = 0
        self._cache: OrderedDict[_IFIntegerKey, IFSMTNeuronCertificate] = OrderedDict()

    def record_fixed_neuron(self) -> None:
        self.statistics.fixed_neurons += 1

    def _report(self, stage: IFSMTStage, side: AffineBoundSide, active_inputs: int) -> None:
        progress = IFSMTProgress(stage, self._layer, self._neuron, side, active_inputs, replace(self.statistics))
        self.last_progress = progress
        if self.on_progress is not None:
            self.on_progress(progress)

    def fit_certificate(self, weights: Sequence[float], lower: Sequence[int | Fraction],
                        upper: Sequence[int | Fraction], *, threshold: float,
                        terminal: int, delay: int = 1, layer: int = 0,
                        neuron: int = 0) -> IFSMTNeuronCertificate:
        _check_deadline(self.deadline)
        self._layer, self._neuron = layer, neuron
        key = _integer_if_problem(weights, lower, upper, threshold, terminal, delay)
        if key in self._cache:
            self._cache.move_to_end(key)
            self.statistics.cache_hits += 1
            self._report(IFSMTStage.CACHE, AffineBoundSide.LOWER, len(self._cache[key].lower.active_inputs))
            return self._cache[key]
        w, lo, hi, _, _, _ = key
        graph = _IFIntegerGraph(w, lo, hi, threshold, terminal, delay)
        result = IFSMTNeuronCertificate(self._solve_side(graph, AffineBoundSide.LOWER),
                                        self._solve_side(graph, AffineBoundSide.UPPER))
        self.statistics.certified_neurons += 1
        if self.cache_size:
            self._cache[key] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def fit(self, weights: Sequence[float], lower: Sequence[int | Fraction],
            upper: Sequence[int | Fraction], *, threshold: float, terminal: int,
            delay: int = 1, layer: int = 0, neuron: int = 0) -> IFNeuronAffineBounds:
        certificate = self.fit_certificate(weights, lower, upper, threshold=threshold,
                                           terminal=terminal, delay=delay, layer=layer, neuron=neuron)
        lo, hi = tuple(map(int, lower)), tuple(map(int, upper))
        return IFNeuronAffineBounds(
            _to_float(certificate.lower.form, lo, hi, AffineBoundSide.LOWER),
            _to_float(certificate.upper.form, lo, hi, AffineBoundSide.UPPER), 0, 0,
        )

    def _timeout_ms(self) -> int | None:
        _check_deadline(self.deadline)
        return (max(1, math.ceil(1000 * (self.deadline - time.perf_counter())))
                if self.deadline is not None else None)

    def _check(self, solver: z3.Solver | z3.Optimize) -> z3.CheckSatResult:
        timeout = self._timeout_ms()
        if timeout is not None:
            solver.set(timeout=timeout)
        started = time.perf_counter()
        outcome = solver.check()
        elapsed = time.perf_counter() - started
        self.statistics.solver_checks += 1
        if isinstance(solver, z3.Optimize):
            self.statistics.optimization_seconds += elapsed
        else:
            self.statistics.validation_seconds += elapsed
        native = solver.statistics()
        if "max memory" in native.keys():
            memory = native.get_key_value("max memory")
            if isinstance(memory, (float, int)):
                self.statistics.solver_max_memory_mb = max(self.statistics.solver_max_memory_mb, float(memory))
        _check_deadline(self.deadline)
        return outcome

    def _require_unsat(self, solver: z3.Solver, purpose: str) -> None:
        outcome = self._check(solver)
        if outcome != z3.unsat:
            reason = solver.reason_unknown() if outcome == z3.unknown else "a counterexample exists"
            raise IFAffineSMTError(f"IF SMT {purpose} not proved: {reason}")

    def _prove_validity(self, graph: _IFIntegerGraph, coefficients: Sequence[Fraction],
                        intercept: Fraction, sign: int) -> None:
        self._report(IFSMTStage.VALIDITY, AffineBoundSide.LOWER if sign > 0 else AffineBoundSide.UPPER,
                     len(graph.active))
        scale = math.lcm(intercept.denominator, *(a.denominator for a in coefficients))
        integer_line = int(intercept * scale) + z3.Sum([
            int(a * scale) * variable for a, variable in zip(coefficients, graph.variables)
        ])
        validity = z3.SolverFor("QF_LIA")
        validity.add(z3.Or(*[
            z3.And(graph.constraints_for_firing(graph.variables, firing), integer_line > sign * firing * scale)
            for firing in graph.solvers
        ]))
        self._require_unsat(validity, "whole-graph validity")

    def _constant_optimum(self, graph: _IFIntegerGraph,
                          side: AffineBoundSide) -> IFSMTPlaneCertificate | None:
        """Two graph points can certify a constant optimum among ALL affine planes.

        Their mean input is the midpoint and both outputs equal an already
        valid constant bound. Every affine plane's midpoint value equals the
        mean of its values at these points, so no better affine plane exists.
        UNSAT only rejects this sufficient certificate; QE then handles the
        general free-slope problem. No unproved plane is returned.
        """
        sign = 1 if side is AffineBoundSide.LOWER else -1
        self._report(IFSMTStage.MIDPOINT, side, len(graph.active))
        value = graph.constant_lower if side is AffineBoundSide.LOWER else graph.constant_upper
        # Redundant aggregate constraints can disprove this sufficient witness
        # without forcing SMT to discover the sum of many weighted ITEs itself.
        instants = range(max(0, graph.terminal - graph.delay))
        before = len(instants) if value == graph.terminal else value - graph.delay
        obstructed = any(graph.paired_voltage_range(t)[0] > 2 * graph.high_threshold
                         for t in range(before))
        if value < graph.terminal:
            obstructed |= graph.paired_voltage_range(value - graph.delay)[1] < 2 * (graph.low_threshold + 1)
        if obstructed:
            self.statistics.midpoint_obstructions += 1
            return None
        reflected = tuple(lo + hi - variable for lo, hi, variable
                          in zip(graph.lo_active, graph.hi_active, graph.variables))
        solver = z3.SolverFor("QF_LIA")
        solver.add(graph.constraints_for_firing(graph.variables, value),
                   graph.constraints_for_firing(reflected, value))
        outcome = self._check(solver)
        if outcome == z3.unsat:
            return None
        if outcome != z3.sat:
            raise IFAffineSMTError(f"IF SMT midpoint certificate not proved: {solver.reason_unknown()}")
        model = solver.model()
        first = tuple(int(_fraction(model.eval(v, model_completion=True))) for v in graph.variables)
        second = tuple(lo + hi - v for lo, hi, v in zip(graph.lo_active, graph.hi_active, first))
        for point in (first, second):
            fixed = tuple(z3.IntVal(v) for v in point)
            if not z3.is_true(z3.simplify(graph.constraints_for_firing(fixed, value))):
                raise IFAffineSMTError("invalid SMT midpoint witness")
        self._prove_validity(graph, (Fraction(0),) * len(graph.active), Fraction(sign * value), sign)
        form = AffineForm((Fraction(0),) * len(graph.weights), Fraction(value))
        self.statistics.constant_optima += 1
        self._report(IFSMTStage.CERTIFIED, side, len(graph.active))
        return IFSMTPlaneCertificate(side, form, Fraction(value), graph.active, 0, True, True,
                                     IFSMTProofKind.CONSTANT_MIDPOINT, (first, second))

    def _solve_side(self, graph: _IFIntegerGraph,
                    side: AffineBoundSide) -> IFSMTPlaneCertificate:
        _check_deadline(self.deadline)
        constant = self._constant_optimum(graph, side)
        if constant is not None:
            return constant
        sign = 1 if side is AffineBoundSide.LOWER else -1
        coefficients = tuple(z3.FreshReal("if_smt_a") for _ in graph.active)
        intercept = z3.FreshReal("if_smt_b")
        midpoint = tuple(Fraction(lo + hi, 2) for lo, hi in zip(graph.lo_active, graph.hi_active))
        objective = intercept + z3.Sum([a * _real(m) for a, m in zip(coefficients, midpoint)])
        line = intercept + z3.Sum([
            _bounded_product(a, s, lo, hi)
            for a, s, lo, hi in zip(coefficients, graph.variables, graph.lo_active, graph.hi_active)
        ])
        conditions = z3.And(*[
            z3.Implies(graph.constraints_for_firing(graph.variables, firing), line <= sign * firing)
            for firing in graph.solvers
        ])
        goal = z3.Goal()
        goal.add(z3.ForAll(graph.variables, conditions) if graph.variables else conditions)
        self._report(IFSMTStage.QUANTIFIER_ELIMINATION, side, len(graph.active))
        timeout = self._timeout_ms()
        tactic = z3.Tactic("qe2")
        if timeout is not None:
            tactic = z3.TryFor(tactic, timeout)
        started = time.perf_counter()
        try:
            reduced = tactic(goal).as_expr()
        except z3.Z3Exception as error:
            _check_deadline(self.deadline)
            raise IFAffineSMTError(f"IF SMT quantifier elimination failed: {error}") from error
        finally:
            self.statistics.qe_calls += 1
            self.statistics.qe_seconds += time.perf_counter() - started
        _check_deadline(self.deadline)
        nodes = _node_count(reduced)
        self.statistics.quantifier_free_nodes += nodes
        optimizer = z3.Optimize()
        optimizer.add(reduced)
        handle = optimizer.maximize(objective)
        self._report(IFSMTStage.OPTIMIZATION, side, len(graph.active))
        outcome = self._check(optimizer)
        if outcome != z3.sat:
            reason = optimizer.reason_unknown() if outcome == z3.unknown else "no valid plane"
            raise IFAffineSMTError(f"IF SMT optimum not established: {reason}")
        optimum = _fraction(optimizer.lower(handle))
        if optimum != _fraction(optimizer.upper(handle)):
            raise IFAffineSMTError("SMT objective bounds do not establish an exact optimum")
        model = optimizer.model()
        if _fraction(model.eval(objective, model_completion=True)) != optimum:
            raise IFAffineSMTError("SMT model does not attain its claimed optimum")
        signed_coefficients = tuple(_fraction(model.eval(a, model_completion=True)) for a in coefficients)
        signed_intercept = _fraction(model.eval(intercept, model_completion=True))
        # Independently refute the existence of ANY better free-slope plane.
        better = z3.Solver()
        better.add(reduced, objective > _real(optimum))
        self._report(IFSMTStage.OPTIMALITY, side, len(graph.active))
        self._require_unsat(better, "strictly better plane exclusion")
        # Check the extracted rational plane against the original IF relation,
        # independently of quantifier elimination and the Optimize model.
        self._prove_validity(graph, signed_coefficients, signed_intercept, sign)
        full = [Fraction(0)] * len(graph.weights)
        for index, coefficient in zip(graph.active, signed_coefficients):
            full[index] = sign * coefficient
        form = AffineForm(tuple(full), sign * signed_intercept)
        self._report(IFSMTStage.CERTIFIED, side, len(graph.active))
        return IFSMTPlaneCertificate(side, form, sign * optimum, graph.active, nodes, True, True,
                                     IFSMTProofKind.QUANTIFIER_ELIMINATION)
