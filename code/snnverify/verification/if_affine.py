"""Affine bounds and backward CROWN for historical cumulative IF.

DIRECT_LP fits planes of the whole integer IF firing-time graph, using LP
constraint generation and exact separation. DIRECT_SMT uses quantified graph
constraints and SMT-only optimization of every coefficient. TIME_GRID is an explicit
analytical baseline. INCREMENTAL accepts certified planes from a persistent relaxation
optimizer. TIME_SHIFT solves translating arrival lines at the threshold. ORDER_CELLS retains the small-fan-in continuous reference.
All paths preserve the historical strict threshold, unit delay and clamp.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from collections import OrderedDict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement
from math import ceil, floor
from typing import Callable, Iterator, Protocol, Sequence, overload
import time
import warnings

import numpy as np
# SciPy does not ship typing information. Its result is validated inside _lp_slopes.
from scipy.optimize import linprog, OptimizeWarning  # type: ignore[import-untyped]
# Z3 represents the exact integer/rational graph; numerical crossing uncertainty
# is explicitly enclosed, never delegated to solver floating tolerances.
import z3  # type: ignore[import-untyped]
from snnverify.verification.if_bounds import if_voltage_roundoff_bounds


def highs_linprog(objective: np.ndarray, rows: np.ndarray, targets: np.ndarray, *,
                  method: str = "highs", time_limit: float | None = None):
    """Solve a free-variable LP with HiGHS, always single-threaded.

    HiGHS keeps one process-wide task scheduler. Once a solve starts it with
    the default thread count, a later solve asking for ``threads=1`` fails with
    status "Not Set". Every LP in the process must therefore use the same
    thread setting.
    """
    options: dict[str, float | int] = {"threads": 1}
    if time_limit is not None:
        options["time_limit"] = time_limit
    # SciPy forwards this native HiGHS option but warns because its Python
    # option registry does not list it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads.*", category=OptimizeWarning)
        return linprog(objective, A_ub=rows, b_ub=targets,
                       bounds=[(None, None)] * len(objective), method=method, options=options)


@dataclass(frozen=True)
class AffineForm:
    coefficients: tuple[Fraction, ...]
    intercept: Fraction = Fraction(0)

    def evaluate(self, times: Sequence[int | Fraction]) -> Fraction:
        if len(times) != len(self.coefficients):
            raise ValueError("affine input dimension mismatch")
        return self.intercept + sum(
            (weight * value for weight, value in zip(self.coefficients, times) if weight), Fraction(0)
        )

    def scaled(self, scale: Fraction) -> AffineForm:
        if not scale:
            return AffineForm((Fraction(0),) * len(self.coefficients))
        if scale == 1:
            return self
        return AffineForm(tuple(scale * value if value else value for value in self.coefficients), scale * self.intercept)

    def __add__(self, other: AffineForm) -> AffineForm:
        if len(self.coefficients) != len(other.coefficients):
            raise ValueError("affine dimensions differ")
        return AffineForm(tuple(a + b if a and b else a or b
                                for a, b in zip(self.coefficients, other.coefficients)),
                          self.intercept + other.intercept)

    def __sub__(self, other: AffineForm | FloatAffineForm) -> AffineForm | FloatAffineForm:
        if isinstance(other, FloatAffineForm):
            return FloatAffineForm(tuple(float(a) - b for a, b in zip(self.coefficients, other.coefficients)),
                                   float(self.intercept) - other.intercept)
        return self + other.scaled(Fraction(-1))


class IFTimeNorm(StrEnum):
    L1 = "l1"
    LINF = "linf"


@dataclass(frozen=True)
class IFTimeDomain:
    center: tuple[int, ...]
    budget: int
    terminal: int
    fixed_prefix: tuple[int, ...] = ()
    norm: IFTimeNorm = IFTimeNorm.L1

    def __post_init__(self) -> None:
        if (not isinstance(self.norm, IFTimeNorm) or not self.center
                or self.budget < 0 or self.terminal < 1):
            raise ValueError("invalid integer spike-time domain")
        if any(value < 0 or value > self.terminal for value in self.center):
            raise ValueError("baseline time outside horizon")
        if len(self.fixed_prefix) > len(self.center) or any(
            value < 0 or value > self.terminal for value in self.fixed_prefix
        ):
            raise ValueError("invalid fixed input prefix")
        if self.remaining_budget < 0:
            raise ValueError("fixed input prefix exceeds the total budget")
        if self.norm is IFTimeNorm.LINF and any(
                abs(value - origin) > self.budget
                for value, origin in zip(self.fixed_prefix, self.center)):
            raise ValueError("fixed input prefix exceeds the coordinate radius")

    @property
    def remaining_budget(self) -> int:
        if self.norm is IFTimeNorm.LINF:
            return self.budget
        return self.budget - sum(abs(value - origin)
                                 for value, origin in zip(self.fixed_prefix, self.center))

    def contains(self, point: Sequence[int]) -> bool:
        if (len(point) != len(self.center) or any(value != int(value) for value in point)
                or tuple(point[:len(self.fixed_prefix)]) != self.fixed_prefix
                or any(value < 0 or value > self.terminal for value in point)):
            return False
        shifts = tuple(abs(value - origin) for value, origin in zip(point, self.center))
        return (max(shifts) if self.norm is IFTimeNorm.LINF else sum(shifts)) <= self.budget

    @property
    def representative(self) -> tuple[int, ...]:
        return self.fixed_prefix + self.center[len(self.fixed_prefix):]

    @property
    def lower(self) -> tuple[Fraction, ...]:
        budget = self.remaining_budget
        return tuple(Fraction(value) for value in self.fixed_prefix) + tuple(
            Fraction(max(0, value - budget))
            for value in self.center[len(self.fixed_prefix):]
        )

    @property
    def upper(self) -> tuple[Fraction, ...]:
        budget = self.remaining_budget
        return tuple(Fraction(value) for value in self.fixed_prefix) + tuple(
            Fraction(min(self.terminal, value + budget))
            for value in self.center[len(self.fixed_prefix):]
        )

    @overload
    def maximum(self, form: AffineForm) -> Fraction: ...
    @overload
    def maximum(self, form: FloatAffineForm) -> float: ...
    def maximum(self, form: AffineForm | FloatAffineForm) -> Fraction | float:
        """Exact linear optimization: each integer time shift has unit cost.

        A coordinate has constant gain per unit displacement. Spending the
        remaining budget in decreasing absolute coefficient order is exact.
        This does not enumerate network executions or allocate budgets anew
        to hidden neurons.
        """
        if isinstance(form, FloatAffineForm):
            return float(_float_support(self, _FloatPlanes(np.asarray([form.coefficients]),
                                                          np.asarray([form.intercept])), AffineBoundSide.UPPER)[0])
        if len(form.coefficients) != len(self.center):
            raise ValueError("domain and affine dimensions differ")
        if self.norm is IFTimeNorm.LINF:
            return form.evaluate(tuple(hi if coefficient >= 0 else lo for coefficient, lo, hi
                                       in zip(form.coefficients, self.lower, self.upper)))
        value = form.evaluate(self.representative)
        remaining = self.remaining_budget
        for index in sorted(range(len(self.fixed_prefix), len(self.center)),
                            key=lambda i: abs(form.coefficients[i]), reverse=True):
            coefficient = form.coefficients[index]
            capacity = self.terminal - self.center[index] if coefficient >= 0 else self.center[index]
            used = min(capacity, remaining)
            value += abs(coefficient) * used
            remaining -= used
            if remaining == 0:
                break
        return value

    def extremal_point(self, form: AffineForm | FloatAffineForm, side: AffineBoundSide) -> tuple[int, ...]:
        """An admissible integer point minimizing or maximizing a linear form.

        Float64 bound values still use outward-rounded batched support; this
        point is also useful as a refinement heuristic without another solver.
        """
        if len(form.coefficients) != len(self.center):
            raise ValueError("domain and affine dimensions differ")
        if not isinstance(side, AffineBoundSide):
            raise ValueError("invalid affine bound side")
        coefficients: tuple[float | Fraction, ...] = form.coefficients
        sign = 1 if side is AffineBoundSide.UPPER else -1
        if self.norm is IFTimeNorm.LINF:
            return tuple(int(hi if sign * coefficient >= 0 else lo) for coefficient, lo, hi
                         in zip(coefficients, self.lower, self.upper))
        point = list(self.representative)
        remaining = self.remaining_budget

        def magnitude(index: int) -> Fraction:
            value = coefficients[index]
            return abs(value) if isinstance(value, Fraction) else abs(Fraction.from_float(value))

        for index in sorted(range(len(self.fixed_prefix), len(self.center)),
                            key=magnitude, reverse=True):
            coefficient = sign * coefficients[index]
            capacity = self.terminal - self.center[index] if coefficient >= 0 else self.center[index]
            used = min(capacity, remaining)
            point[index] += used if coefficient >= 0 else -used
            remaining -= used
            if remaining == 0:
                break
        return tuple(point)

    def minimum_time_gap(self, first: int, second: int) -> int:
        """Exact minimum of s[first]-s[second], including a fixed prefix."""
        if not (0 <= first < len(self.center) and 0 <= second < len(self.center)):
            raise ValueError("time-gap coordinate outside the input domain")
        if first == second:
            return 0
        if self.norm is IFTimeNorm.LINF:
            return int(self.lower[first] - self.upper[second])
        point = self.representative
        down = point[first] if first >= len(self.fixed_prefix) else 0
        up = self.terminal - point[second] if second >= len(self.fixed_prefix) else 0
        return point[first] - point[second] - min(self.remaining_budget, down + up)

    @overload
    def minimum(self, form: AffineForm) -> Fraction: ...
    @overload
    def minimum(self, form: FloatAffineForm) -> float: ...
    def minimum(self, form: AffineForm | FloatAffineForm) -> Fraction | float:
        if isinstance(form, FloatAffineForm):
            return float(_float_support(self, _FloatPlanes(np.asarray([form.coefficients]),
                                                          np.asarray([form.intercept])), AffineBoundSide.LOWER)[0])
        return -self.maximum(form.scaled(Fraction(-1)))


@dataclass(frozen=True)
class IFNeuronAffineBounds:
    lower: AffineForm | FloatAffineForm
    upper: AffineForm | FloatAffineForm
    regions: int
    constraint_points: int


@dataclass(frozen=True)
class IFAffineLayer:
    lower: tuple[AffineForm | FloatAffineForm, ...]
    upper: tuple[AffineForm | FloatAffineForm, ...]
    minimum_time: tuple[int, ...]
    maximum_time: tuple[int, ...]
    local_bounds: tuple[IFNeuronAffineBounds, ...]


@dataclass(frozen=True)
class IFAffineCertificate:
    proved: bool
    prediction: int
    competitor_lower_differences: tuple[Fraction | float, ...]
    integer_competitor_lower_differences: tuple[int, ...]
    layers: tuple[IFAffineLayer | FloatAffineLayer, ...]
    competitor_lower_forms: tuple[AffineForm | FloatAffineForm, ...]


class AffineBoundSide(StrEnum):
    LOWER = "lower"
    UPPER = "upper"


class IFAffineRelaxation(StrEnum):
    ORDER_CELLS = "order_cells"
    TIME_GRID = "time_grid"
    TIME_SHIFT = "time_shift"
    DIRECT_LP = "direct_lp"
    DIRECT_SMT = "direct_smt"
    INCREMENTAL = "incremental"


class IFAffineTimeout(TimeoutError):
    """The search deadline expired during an affine certificate query."""


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise IFAffineTimeout("IF affine certificate deadline exceeded")


@dataclass(frozen=True)
class IFLayerTimeInterval:
    minimum_time: tuple[int, ...]
    maximum_time: tuple[int, ...]


@lru_cache(maxsize=8)
def ordered_partitions(size: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
    partitions: list[tuple[tuple[int, ...], ...]] = [()]
    for index in range(size):
        updated = []
        for groups in partitions:
            for position in range(len(groups)):
                updated.append(groups[:position] + (groups[position] + (index,),) + groups[position + 1:])
            for position in range(len(groups) + 1):
                updated.append(groups[:position] + ((index,),) + groups[position:])
        partitions = updated
    return tuple(partitions)


def _cell_points(
    groups: tuple[tuple[int, ...], ...],
    lower: tuple[Fraction, ...],
    upper: tuple[Fraction, ...],
    clamp_time: Fraction,
) -> Iterator[tuple[Fraction, ...]]:
    """Contain every vertex of the order-cell closure and its clamp split.

    A vertex of bounded ordered block times consists of equality-connected
    plateaus, each anchored at an input bound or the clamp split. Enumerating
    nondecreasing tuples from those breakpoints includes every such vertex;
    additional feasible points add only redundant constraints.
    """
    lows = tuple(max(lower[i] for i in group) for group in groups)
    highs = tuple(min(upper[i] for i in group) for group in groups)
    if any(lo > hi for lo, hi in zip(lows, highs)):
        return
    # Strictly increasing block times exist iff L_i < U_j for every i < j.
    # With finite bounds, a sufficiently small common positive gap then works.
    if any(lows[i] >= highs[j] for j in range(len(groups)) for i in range(j)):
        return
    breakpoints = sorted(set(lows + highs + (clamp_time,)))
    for block_times in combinations_with_replacement(breakpoints, len(groups)):
        if any(time < lo or time > hi for time, lo, hi in zip(block_times, lows, highs)):
            continue
        point = [Fraction(0)] * len(lower)
        for group, time in zip(groups, block_times):
            for index in group:
                point[index] = time
        yield tuple(point)


def _lp_slopes(
    points: tuple[tuple[Fraction, ...], ...],
    targets: tuple[Fraction, ...],
    objective: np.ndarray,
) -> tuple[Fraction, ...]:
    rows = np.asarray([[float(value) for value in point] + [1.0] for point in points])
    values = np.asarray([float(value) for value in targets])
    result = highs_linprog(objective, rows, values)
    if not result.success:
        raise RuntimeError(f"IF affine LP failed: {result.message}")
    candidate = np.asarray(result.x, dtype=np.float64)
    if candidate.shape != (rows.shape[1],) or not np.isfinite(candidate).all():
        raise RuntimeError("IF affine LP returned invalid coefficients")
    return tuple(Fraction.from_float(float(value)) for value in candidate[:-1])


@lru_cache(maxsize=4096)
def _fit_neuron(
    weights: tuple[Fraction, ...],
    lower: tuple[Fraction, ...],
    upper: tuple[Fraction, ...],
    threshold: Fraction,
    terminal: Fraction,
    delay: Fraction,
) -> IFNeuronAffineBounds:
    if not 1 <= len(weights) <= 4:
        raise ValueError("order-cell reference bounds support fan-in 1 through 4")
    if len(lower) != len(weights) or len(upper) != len(weights):
        raise ValueError("weight and time dimensions differ")
    if any(lo < 0 or lo > hi or hi > terminal for lo, hi in zip(lower, upper)):
        raise ValueError("invalid input box")
    targets: dict[tuple[Fraction, ...], tuple[Fraction, Fraction]] = {}
    exact_branches: set[AffineForm] = set()
    regions = 0
    for groups in ordered_partitions(len(weights)):
        points = tuple(_cell_points(groups, lower, upper, terminal - delay))
        if not points:
            continue
        regions += 1
        cumulative = Fraction(0)
        firing: int | None = None
        for group in groups:
            cumulative += sum((weights[index] for index in group), Fraction(0))
            if cumulative > threshold:
                firing = group[0]
                break
        if firing is None or lower[firing] + delay >= terminal:
            exact_branches.add(AffineForm((Fraction(0),) * len(weights), terminal))
        elif upper[firing] + delay <= terminal:
            exact_branches.add(AffineForm(tuple(Fraction(int(i == firing)) for i in range(len(weights))), delay))
        else:
            # A clamped coordinate is split by _cell_points; no exact affine shortcut.
            exact_branches.add(AffineForm((Fraction(0),) * len(weights), terminal))
            exact_branches.add(AffineForm(tuple(Fraction(int(i == firing)) for i in range(len(weights))), delay))
        for point in points:
            value = terminal if firing is None else min(point[firing] + delay, terminal)
            previous = targets.get(point, (value, value))
            targets[point] = (min(previous[0], value), max(previous[1], value))
    if not targets:
        raise ValueError("empty IF input box")
    if len(exact_branches) == 1:
        exact = next(iter(exact_branches))
        return IFNeuronAffineBounds(exact, exact, regions, len(targets))
    points = tuple(targets)
    low_targets = tuple(targets[point][0] for point in points)
    high_targets = tuple(targets[point][1] for point in points)
    reference = tuple((lo + hi) / 2 for lo, hi in zip(lower, upper))
    objective = np.asarray([float(value) for value in reference] + [1.0])
    low_slopes = _lp_slopes(points, low_targets, -objective)
    # Upper affine bound is the negative of a lower bound for the negative function.
    neg_upper_slopes = _lp_slopes(points, tuple(-value for value in high_targets), -objective)
    high_slopes = tuple(-value for value in neg_upper_slopes)
    low_intercept = min(target - sum((a * x for a, x in zip(low_slopes, point)), Fraction(0))
                        for point, target in zip(points, low_targets))
    high_intercept = max(target - sum((a * x for a, x in zip(high_slopes, point)), Fraction(0))
                         for point, target in zip(points, high_targets))
    low_form = AffineForm(low_slopes, low_intercept)
    high_form = AffineForm(high_slopes, high_intercept)
    if any(low_form.evaluate(point) > targets[point][0]
           or high_form.evaluate(point) < targets[point][1] for point in points):
        raise ArithmeticError("rational IF affine certificate failed")
    return IFNeuronAffineBounds(low_form, high_form, regions, len(targets))


@dataclass(frozen=True)
class FloatAffineForm:
    """Float64 coefficients; the intercept already includes enclosure error."""
    coefficients: tuple[float, ...]
    intercept: float = 0.0

    def evaluate(self, times: Sequence[int | Fraction]) -> float:
        if len(times) != len(self.coefficients):
            raise ValueError("affine input dimension mismatch")
        return float(np.dot(self.coefficients, np.asarray(times, dtype=np.float64)) + self.intercept)

    def scaled(self, scale: Fraction) -> FloatAffineForm:
        return FloatAffineForm(tuple(float(scale) * x for x in self.coefficients), float(scale) * self.intercept)

    def __sub__(self, other: FloatAffineForm | AffineForm) -> FloatAffineForm:
        values = (tuple(map(float, other.coefficients)) if isinstance(other, AffineForm) else other.coefficients)
        return FloatAffineForm(tuple(a - b for a, b in zip(self.coefficients, values)),
                               self.intercept - float(other.intercept))


@dataclass(frozen=True)
class _FloatPlanes:
    coefficients: np.ndarray
    intercepts: np.ndarray

    def forms(self) -> tuple[FloatAffineForm, ...]:
        return tuple(FloatAffineForm(tuple(map(float, row)), float(b))
                     for row, b in zip(self.coefficients, self.intercepts))


@dataclass(frozen=True)
class _FloatLayer:
    lower: _FloatPlanes
    upper: _FloatPlanes
    input_upper: np.ndarray


@dataclass(frozen=True)
class FloatAffineLayer:
    """Store batches directly; materialize scalar forms only for inspection."""
    lower_planes: _FloatPlanes
    upper_planes: _FloatPlanes
    minimum_time: tuple[int, ...]
    maximum_time: tuple[int, ...]
    local: _FloatLayer

    @property
    def lower(self) -> tuple[FloatAffineForm, ...]:
        return self.lower_planes.forms()

    @property
    def upper(self) -> tuple[FloatAffineForm, ...]:
        return self.upper_planes.forms()

    @property
    def local_bounds(self) -> tuple[IFNeuronAffineBounds, ...]:
        return tuple(IFNeuronAffineBounds(lo, hi, 0, 0)
                     for lo, hi in zip(self.local.lower.forms(), self.local.upper.forms()))


def _float_error(magnitude: np.ndarray, operations: int) -> np.ndarray:
    """Absolute gamma bound, inflated for its own positive reductions.

    Each caller bounds products/sums by a sum of absolute operands. Eight
    times the operation count covers evaluation of that magnitude and the
    final intercept correction as well. Binary64, finite nonoverflowing
    operands and ordinary correctly rounded BLAS arithmetic are assumed.
    """
    count = 8 * (operations + 2)
    unit = np.finfo(np.float64).eps / 2
    if count * unit >= 1 or not np.isfinite(magnitude).all():
        raise ArithmeticError("unsupported float64 affine magnitude")
    factor = np.nextafter(count * unit / (1 - count * unit), np.inf)
    return np.nextafter(magnitude * factor + count * np.nextafter(0., 1.), np.inf)


def _float_correct(planes: _FloatPlanes, magnitude: np.ndarray, operations: int,
                   side: AffineBoundSide) -> _FloatPlanes:
    error = _float_error(magnitude, operations)
    direction = -np.inf if side is AffineBoundSide.LOWER else np.inf
    signed = -error if side is AffineBoundSide.LOWER else error
    intercepts = np.nextafter(planes.intercepts + signed, direction)
    if not np.isfinite(planes.coefficients).all() or not np.isfinite(intercepts).all():
        raise ArithmeticError("float64 affine overflow")
    return _FloatPlanes(planes.coefficients, intercepts)


def _float_add(first: _FloatPlanes, second: _FloatPlanes, scale: float, terminal: int,
               side: AffineBoundSide) -> _FloatPlanes:
    coefficients = first.coefficients + scale * second.coefficients
    intercepts = first.intercepts + scale * second.intercepts
    magnitude = terminal * np.sum(np.abs(first.coefficients) + abs(scale) * np.abs(second.coefficients), axis=1)
    magnitude += np.abs(first.intercepts) + abs(scale) * np.abs(second.intercepts)
    return _float_correct(_FloatPlanes(coefficients, intercepts), magnitude,
                          first.coefficients.shape[1] + 4, side)


def _float_choose(mask: np.ndarray, first: _FloatPlanes, second: _FloatPlanes) -> _FloatPlanes:
    return _FloatPlanes(np.where(mask[:, None], first.coefficients, second.coefficients),
                        np.where(mask, first.intercepts, second.intercepts))


class IFLPStage(StrEnum):
    LP = "lp"
    SEPARATION = "separation"
    CERTIFIED = "certified"
    CACHE = "cache"


@dataclass
class IFLPStatistics:
    lp_solves: int = 0
    separation_checks: int = 0
    added_constraints: int = 0
    certified_neurons: int = 0
    cache_hits: int = 0
    fixed_neurons: int = 0
    lp_seconds: float = 0.0
    separation_seconds: float = 0.0


@dataclass(frozen=True)
class IFLPProgress:
    stage: IFLPStage
    layer: int
    neuron: int
    side: AffineBoundSide
    iteration: int
    variables: int
    constraints: int
    statistics: IFLPStatistics


class IFAffineSolverError(RuntimeError):
    """A local-bound solver failed; no candidate may be used."""


class IFAffineLPError(IFAffineSolverError):
    """LP fitting or exact separation failed; no bound may be used."""


@dataclass(frozen=True)
class IFLPFailure:
    layer: int
    neuron: int
    side: AffineBoundSide
    iteration: int
    status: int
    message: str
    objective: np.ndarray
    constraint_matrix: np.ndarray
    constraint_values: np.ndarray


class IFNeuronAffineOptimizer(Protocol):
    @property
    def relaxation(self) -> IFAffineRelaxation: ...

    def fit(self, weights: Sequence[float], lower: Sequence[int | Fraction],
            upper: Sequence[int | Fraction], *, threshold: float, terminal: int,
            delay: int = 1, layer: int = 0, neuron: int = 0) -> IFNeuronAffineBounds: ...

    def record_fixed_neuron(self) -> None: ...


_IFIntegerKey = tuple[tuple[float, ...], tuple[int, ...], tuple[int, ...], float, int, int]


def _integer_if_problem(weights: Sequence[float], lower: Sequence[int | Fraction],
                        upper: Sequence[int | Fraction], threshold: float,
                        terminal: int, delay: int) -> _IFIntegerKey:
    """Validate and normalize the same discrete domain for both optimizers."""
    w = tuple(float(value) for value in weights)
    lo, hi = tuple(int(value) for value in lower), tuple(int(value) for value in upper)
    if (not w or len(w) != len(lo) or len(lo) != len(hi) or not np.isfinite(w).all()
            or not np.isfinite(threshold) or threshold <= 0 or terminal < 1 or delay < 0
            or any(a != source for a, source in zip(lo, lower))
            or any(b != source for b, source in zip(hi, upper))
            or any(a < 0 or a > b or b > terminal for a, b in zip(lo, hi))):
        raise ValueError("direct IF optimization requires finite weights and an integer input box")
    late = tuple(a >= terminal - delay for a in lo)
    lo = tuple(terminal if flag else a for flag, a in zip(late, lo))
    hi = tuple(terminal if flag else b for flag, b in zip(late, hi))
    return w, lo, hi, float(threshold), terminal, delay


class IFDirectLPOptimizer:
    """LP planes of the integer IF firing-time graph, with exact separation.

    The master LP optimizes a plane at the box midpoint. Exact integer
    arithmetic checks the whole graph and supplies missing constraints.
    Canonical float64 threshold crossings are enclosed by a voltage-error
    band; exact dyadic sums use zero slack when their precision permits it.
    No arrival/threshold affine relaxation supplies these neuron planes.
    """

    relaxation = IFAffineRelaxation.DIRECT_LP

    def __init__(self, *, deadline: float | None = None,
                 on_progress: Callable[[IFLPProgress], None] | None = None,
                 on_failure: Callable[[IFLPFailure], None] | None = None,
                 cache_size: int = 1024, cuts_per_round: int = 8) -> None:
        if cache_size < 0 or cuts_per_round < 1:
            raise ValueError("invalid direct IF LP configuration")
        self.deadline = deadline
        self.on_progress = on_progress
        self.on_failure = on_failure
        self.cache_size = cache_size
        self.cuts_per_round = cuts_per_round
        self.statistics = IFLPStatistics()
        self._cache: OrderedDict[tuple[tuple[float, ...], tuple[int, ...], tuple[int, ...], float, int, int], IFNeuronAffineBounds] = OrderedDict()

    def _progress(self, stage: IFLPStage, layer: int, neuron: int, side: AffineBoundSide,
                  iteration: int, variables: int, constraints: int) -> None:
        if self.on_progress is not None:
            self.on_progress(IFLPProgress(stage, layer, neuron, side, iteration, variables,
                                          constraints, replace(self.statistics)))

    def fit(self, weights: Sequence[float], lower: Sequence[int | Fraction], upper: Sequence[int | Fraction], *,
            threshold: float, terminal: int, delay: int = 1,
            layer: int = 0, neuron: int = 0) -> IFNeuronAffineBounds:
        _check_deadline(self.deadline)
        key = _integer_if_problem(weights, lower, upper, threshold, terminal, delay)
        w, lo, hi, _, _, _ = key
        if key in self._cache:
            self._cache.move_to_end(key)
            self.statistics.cache_hits += 1
            self._progress(IFLPStage.CACHE, layer, neuron, AffineBoundSide.LOWER, 0, 0, 0)
            return self._cache[key]
        graph = _IFIntegerGraph(w, lo, hi, threshold, terminal, delay)
        lower_form, n_low = self._fit_side(graph, 1, layer, neuron)
        negative_upper, n_high = self._fit_side(graph, -1, layer, neuron)
        upper_form = FloatAffineForm(tuple(-a for a in negative_upper.coefficients), -negative_upper.intercept)
        result = IFNeuronAffineBounds(lower_form, upper_form, 0, n_low + n_high)
        self.statistics.certified_neurons += 1
        if self.cache_size:
            self._cache[key] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def record_fixed_neuron(self) -> None:
        self.statistics.fixed_neurons += 1

    def _solve_master_lp(
        self, objective: np.ndarray, rows: np.ndarray, targets: np.ndarray, *,
        layer: int, neuron: int, side: AffineBoundSide, iteration: int,
    ) -> np.ndarray:
        """Solve one midpoint LP; keep failures observable and never certify them."""
        time_limit = None
        if self.deadline is not None:
            time_limit = max(1e-4, self.deadline - time.perf_counter())
        started = time.perf_counter()
        fitted = highs_linprog(objective, rows, targets, method="highs-ipm", time_limit=time_limit)
        self.statistics.lp_seconds += time.perf_counter() - started
        self.statistics.lp_solves += 1
        _check_deadline(self.deadline)
        if not fitted.success:
            if self.on_failure is not None:
                self.on_failure(IFLPFailure(layer, neuron, side, iteration, int(fitted.status),
                                            str(fitted.message), objective.copy(), rows.copy(), targets.copy()))
            if self.deadline is not None and fitted.status == 1:
                raise IFAffineTimeout("direct IF master LP deadline exceeded")
            raise IFAffineLPError(f"direct IF master LP failed: {fitted.message}")
        solution = np.asarray(fitted.x, dtype=np.float64)
        if solution.shape != objective.shape or not np.isfinite(solution).all():
            raise IFAffineLPError("direct IF LP returned invalid coefficients")
        return solution

    def _fit_side(self, graph: _IFIntegerGraph, output_scale: int, layer: int,
                  neuron: int) -> tuple[FloatAffineForm, int]:
        # Upper fitting is lower fitting of the negative firing time.
        side = AffineBoundSide.LOWER if output_scale > 0 else AffineBoundSide.UPPER
        points: dict[tuple[int, ...], int] = {}
        for point in graph.seed_points():
            limits = graph.time_range(point)
            points[point] = limits[0] if output_scale > 0 else -limits[1]
        objective = np.zeros(len(graph.variables) + 1)
        objective[-1] = -1.
        reference = (np.asarray(graph.lo_active) + np.asarray(graph.hi_active)) / 2
        iteration = 0
        while True:
            _check_deadline(self.deadline)
            iteration += 1
            self._progress(IFLPStage.LP, layer, neuron, side, iteration, len(reference), len(points))
            x = np.asarray(tuple(points), dtype=np.float64).reshape(len(points), len(reference))
            targets = np.asarray(tuple(points.values()), dtype=np.float64)
            rows = np.column_stack((x - reference, np.ones(len(points))))
            solution = self._solve_master_lp(objective, rows, targets, layer=layer, neuron=neuron,
                                              side=side, iteration=iteration)
            coefficients = solution[:-1]
            # Select the zero-slope optimum when a valid constant attains the
            # master objective. This changes only the optimizer's tie choice;
            # the exact graph check is still required below.
            constant = graph.constant_lower if output_scale > 0 else -graph.constant_upper
            if abs(float(solution[-1]) - constant) <= 1e-9:
                coefficients = np.zeros_like(coefficients)
            # Correct the intercept against all current constraints, accounting
            # for both dot/subtraction and the correction's own roundoff.
            residual = targets - x @ coefficients
            magnitude = graph.terminal * np.sum(np.abs(coefficients)) + max(abs(targets)) + 1
            padding = float(_float_error(np.asarray([magnitude]), len(reference) + 4)[0])
            intercept = float(np.nextafter(np.min(residual) - padding, -np.inf))
            self._progress(IFLPStage.SEPARATION, layer, neuron, side, iteration, len(reference), len(points))
            new_points = graph.violations(coefficients, intercept, output_scale, self)
            if not new_points:
                full = [0.] * len(graph.weights)
                for index, coefficient in zip(graph.active, coefficients):
                    full[index] = float(coefficient)
                self._progress(IFLPStage.CERTIFIED, layer, neuron, side, iteration, len(reference), len(points))
                return FloatAffineForm(tuple(full), intercept), len(points)
            for point in new_points:
                limits = graph.time_range(point)
                target = limits[0] if output_scale > 0 else -limits[1]
                if point in points:
                    raise IFAffineLPError("a previously constrained point violates the corrected LP plane")
                points[point] = target
                self.statistics.added_constraints += 1


def _if_voltage_data(weights: tuple[float, ...], lower: tuple[int, ...], terminal: int,
                     delay: int) -> tuple[tuple[Fraction, ...], Fraction]:
    """Shared dyadic weights and canonical-forward voltage error enclosure."""
    fractions = tuple(Fraction.from_float(w) if lo < terminal - delay else Fraction(0)
                      for w, lo in zip(weights, lower))
    denominator = max(value.denominator for value in fractions)
    exact_sums = sum(abs(value.numerator * (denominator // value.denominator))
                     for value in fractions) < 2**53
    if exact_sums:
        return fractions, Fraction(0)
    margin = if_voltage_roundoff_bounds((np.asarray([weights]),), terminal + 1)[0][0]
    return fractions, Fraction.from_float(float(margin))


class _IFIntegerGraph:
    """Exact discrete graph constraints, with a conservative FP crossing band."""

    def __init__(self, weights: tuple[float, ...], lower: tuple[int, ...], upper: tuple[int, ...],
                 threshold: float, terminal: int, delay: int) -> None:
        self.weights, self.lower, self.upper = weights, lower, upper
        self.terminal, self.delay = terminal, delay
        self.active = tuple(i for i, (w, lo, hi) in enumerate(zip(weights, lower, upper))
                            if w and lo < hi and lo < terminal - delay)
        self.lo_active = tuple(lower[i] for i in self.active)
        self.hi_active = tuple(upper[i] for i in self.active)
        fractions, error = _if_voltage_data(weights, lower, terminal, delay)
        denominator = max(value.denominator for value in fractions)
        theta = Fraction.from_float(float(threshold))
        scale = max(denominator, theta.denominator, error.denominator)
        self.scaled_weights = tuple(value.numerator * (scale // value.denominator) for value in fractions)
        self.low_threshold = int((theta - error) * scale)
        self.high_threshold = int((theta + error) * scale)
        self.variables = tuple(z3.Int(f"s_{i}") for i in self.active)
        indexed = dict(zip(self.active, self.variables))
        voltages = []
        self.constant_lower = self.constant_upper = terminal
        for instant in range(max(0, terminal - delay)):
            constant = sum(w for w, hi in zip(self.scaled_weights, upper) if hi <= instant)
            uncertain = [(i, self.scaled_weights[i]) for i in self.active
                         if lower[i] <= instant < upper[i]]
            voltage = constant + z3.Sum([w * z3.If(indexed[i] <= instant, 1, 0) for i, w in uncertain])
            minimum = constant + sum(min(w, 0) for _, w in uncertain)
            maximum = constant + sum(max(w, 0) for _, w in uncertain)
            if maximum > self.low_threshold and self.constant_lower == terminal:
                self.constant_lower = min(terminal, instant + delay)
            if minimum > self.high_threshold and self.constant_upper == terminal:
                self.constant_upper = min(terminal, instant + delay)
            voltages.append(voltage)
        # Split only by the output bin, not by the factorial number of input
        # orders. Every stratum states no earlier crossing and its first crossing.
        self.solvers: dict[int, z3.Solver] = {}
        for firing in range(min(delay, terminal), terminal + 1):
            solver = z3.SolverFor("QF_LIA")
            for variable, lo, hi in zip(self.variables, self.lo_active, self.hi_active):
                solver.add(variable >= lo, variable <= hi)
            before = len(voltages) if firing == terminal else firing - delay
            for voltage in voltages[:before]:
                solver.add(voltage <= self.high_threshold)
            if firing < terminal:
                solver.add(voltages[firing - delay] > self.low_threshold)
            self.solvers[firing] = solver

    def constraints_for_firing(self, inputs: Sequence[z3.ArithRef], firing: int) -> z3.BoolRef:
        """Share the exact graph with coefficient synthesis, without enumerating inputs."""
        if len(inputs) != len(self.variables):
            raise ValueError("IF graph input dimensions differ")
        expression = z3.And(*self.solvers[firing].assertions())
        return z3.substitute(expression, *zip(self.variables, inputs))

    def paired_voltage_range(self, instant: int) -> tuple[int, int]:
        """Exact extrema of V(s)+V(lo+hi-s) at a fixed integer instant.

        Coordinates are independent for this sum. Only each coordinate's
        finite scalar domain is inspected, never the Cartesian input box.
        Values use the same integer scaling as the graph constraints.
        """
        minimum = maximum = 0
        for weight, lo, hi in zip(self.scaled_weights, self.lower, self.upper):
            contributions = tuple(weight * (int(value <= instant) + int(lo + hi - value <= instant))
                                  for value in range(lo, hi + 1))
            minimum += min(contributions)
            maximum += max(contributions)
        return minimum, maximum

    def time_range(self, point: tuple[int, ...]) -> tuple[int, int]:
        full = list(self.lower)
        for i, value in zip(self.active, point):
            full[i] = value
        earliest = latest = self.terminal
        for instant in range(max(0, self.terminal - self.delay)):
            voltage = sum(w for w, time_value in zip(self.scaled_weights, full) if time_value <= instant)
            if voltage > self.low_threshold and earliest == self.terminal:
                earliest = min(self.terminal, instant + self.delay)
            if voltage > self.high_threshold and latest == self.terminal:
                latest = min(self.terminal, instant + self.delay)
        return earliest, latest

    def seed_points(self) -> Iterator[tuple[int, ...]]:
        reference = tuple((lo + hi) // 2 for lo, hi in zip(self.lo_active, self.hi_active))
        yield self.lo_active
        yield self.hi_active
        yield reference
        # Each complementary corner pair averages to the LP objective point.
        # They often certify a constant optimum without listing input orders.
        for bit in range(min(8, max(0, len(self.active).bit_length()))):
            corner = tuple(hi if (index >> bit) & 1 else lo
                           for index, (lo, hi) in enumerate(zip(self.lo_active, self.hi_active)))
            yield corner
            yield tuple(lo + hi - value for lo, hi, value in zip(self.lo_active, self.hi_active, corner))
        axes = sorted(range(len(self.active)), key=lambda j: abs(self.weights[self.active[j]]), reverse=True)[:32]
        for index in axes:
            lo, hi = self.lo_active[index], self.hi_active[index]
            for value in (lo, hi):
                point = list(reference)
                point[index] = value
                yield tuple(point)

    def violations(self, coefficients: np.ndarray, intercept: float, output_scale: int,
                   optimizer: IFDirectLPOptimizer) -> list[tuple[int, ...]]:
        values = tuple(Fraction.from_float(float(value)) for value in coefficients) + (Fraction.from_float(intercept),)
        denominator = max(value.denominator for value in values)
        scaled = tuple(value.numerator * (denominator // value.denominator) for value in values)
        expression = z3.Sum([a * variable for a, variable in zip(scaled[:-1], self.variables) if a]) + scaled[-1]
        points: list[tuple[int, ...]] = []
        maximum = scaled[-1] + sum(a * (hi if a >= 0 else lo)
                                   for a, lo, hi in zip(scaled[:-1], self.lo_active, self.hi_active))
        order = sorted(self.solvers, key=lambda t: maximum - output_scale * denominator * t, reverse=True)
        for solver in self.solvers.values():
            solver.push()
        try:
            for firing in order:
                solver = self.solvers[firing]
                solver.add(expression > output_scale * denominator * firing)
                while len(points) < optimizer.cuts_per_round:
                    _check_deadline(optimizer.deadline)
                    if optimizer.deadline is not None:
                        solver.set(timeout=max(1, ceil(1000 * (optimizer.deadline - time.perf_counter()))))
                    started = time.perf_counter()
                    outcome = solver.check()
                    optimizer.statistics.separation_seconds += time.perf_counter() - started
                    optimizer.statistics.separation_checks += 1
                    _check_deadline(optimizer.deadline)
                    if outcome == z3.unsat:
                        break
                    if outcome != z3.sat:
                        raise IFAffineLPError(f"IF plane separation is not proved: {solver.reason_unknown()}")
                    model = solver.model()
                    point = tuple(model.eval(variable, model_completion=True).as_long() for variable in self.variables)
                    points.append(point)
                    block = z3.Or([variable != value for variable, value in zip(self.variables, point)])
                    for target in self.solvers.values():
                        target.add(block)
                if len(points) == optimizer.cuts_per_round:
                    break
        finally:
            for solver in self.solvers.values():
                solver.pop()
        return points


def _fit_optimized_batch(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray, threshold: float,
                         terminal: int, optimizer: IFNeuronAffineOptimizer, layer: int,
                         interval: IFLayerTimeInterval | None) -> _FloatLayer:
    rows, columns = weights.shape
    low_a, high_a = np.zeros_like(weights), np.zeros_like(weights)
    low_b, high_b = np.zeros(rows), np.zeros(rows)
    for index, row in enumerate(weights):
        if interval is not None and interval.minimum_time[index] == interval.maximum_time[index]:
            low_b[index] = high_b[index] = interval.minimum_time[index]
            optimizer.record_fixed_neuron()
            continue
        bound = optimizer.fit(tuple(map(float, row)), tuple(map(int, lower)), tuple(map(int, upper)),
                              threshold=threshold, terminal=terminal, layer=layer, neuron=index)
        if not isinstance(bound.lower, FloatAffineForm) or not isinstance(bound.upper, FloatAffineForm):
            raise IFAffineSolverError("direct IF optimization returned non-float affine forms")
        low_a[index], high_a[index] = bound.lower.coefficients, bound.upper.coefficients
        low_b[index], high_b[index] = bound.lower.intercept, bound.upper.intercept
    return _FloatLayer(_FloatPlanes(low_a, low_b), _FloatPlanes(high_a, high_b), upper)


def _fit_time_grid_batch(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                          threshold: float, terminal: int, delay: int = 1) -> _FloatLayer:
    """Vectorized arrival/crossing/prefix-OR planes, with outward error guards."""
    weights = np.asarray(weights, dtype=np.float64)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if (weights.ndim != 2 or not weights.size or weights.shape[1] != len(lower)
            or lower.shape != upper.shape or not np.isfinite(weights).all()
            or not np.isfinite(threshold) or threshold <= 0 or terminal < 1 or delay < 0):
        raise ValueError("invalid IF time-grid parameters")
    if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower != np.floor(lower)) or np.any(upper != np.floor(upper))
            or np.any(lower < 0) or np.any(lower > upper) or np.any(upper > terminal)):
        raise ValueError("time-grid bounds require an integer spike-time box")
    # Late arrivals cannot influence a pre-terminal crossing.
    late = lower >= terminal - delay
    lo, hi = np.where(late, terminal, lower), np.where(late, terminal, upper)
    reference = np.floor((lo + hi) / 2)
    rows, columns = weights.shape
    zero = _FloatPlanes(np.zeros_like(weights), np.zeros(rows))
    one = _FloatPlanes(np.zeros_like(weights), np.ones(rows))
    constant = _FloatPlanes(np.zeros_like(weights), np.full(rows, float(terminal)))
    low_time = high_time = constant
    prefix_low = prefix_high = zero
    absolute_weights = np.sum(np.abs(weights), axis=1)
    # Covers the canonical voltage dot and temporal accumulation, including
    # subnormals, and the voltage-box reductions below.
    voltage_error = _float_error(absolute_weights, columns + terminal + 2)
    for instant in range(max(0, terminal - delay)):
        stable_one, unstable = hi <= instant, (lo <= instant) & (hi > instant)
        low_a, high_a = np.zeros(columns), np.zeros(columns)
        low_b, high_b = stable_one.astype(float), stable_one.astype(float)
        low_a[unstable] = -1 / (instant + 1 - lo[unstable])
        low_b[unstable] = (instant + 1) / (instant + 1 - lo[unstable])
        high_a[unstable] = -1 / (hi[unstable] - instant)
        high_b[unstable] = hi[unstable] / (hi[unstable] - instant)
        low_keep = low_a * reference + low_b > 0
        high_keep = high_a * reference + high_b < 1
        low_a, low_b = np.where(low_keep, low_a, 0.), np.where(low_keep, low_b, 0.)
        high_a, high_b = np.where(high_keep, high_a, 0.), np.where(high_keep, high_b, 1.)
        positive = weights >= 0
        voltage_low = _FloatPlanes(weights * np.where(positive, low_a, high_a),
                                   np.sum(weights * np.where(positive, low_b, high_b), axis=1))
        voltage_high = _FloatPlanes(weights * np.where(positive, high_a, low_a),
                                    np.sum(weights * np.where(positive, high_b, low_b), axis=1))
        # Arrival divisions, products, their affine evaluation and reductions.
        arrival_size = terminal * (np.abs(low_a) + np.abs(high_a)) + np.abs(low_b) + np.abs(high_b)
        magnitude = np.sum(np.abs(weights) * arrival_size, axis=1)
        voltage_low = _float_correct(voltage_low, magnitude, columns + 8, AffineBoundSide.LOWER)
        voltage_high = _float_correct(voltage_high, magnitude, columns + 8, AffineBoundSide.UPPER)
        box_min = np.sum(weights * stable_one + np.minimum(weights, 0) * unstable, axis=1) - voltage_error
        box_max = np.sum(weights * stable_one + np.maximum(weights, 0) * unstable, axis=1) + voltage_error
        voltage_ref = weights @ (reference <= instant).astype(float)
        crossings = []
        for side, voltage, theta in (
            (AffineBoundSide.LOWER, voltage_low, np.nextafter(threshold + voltage_error, np.inf)),
            (AffineBoundSide.UPPER, voltage_high, np.nextafter(threshold - voltage_error, -np.inf)),
        ):
            certain_zero, certain_one = box_max <= theta, box_min > theta
            uncertain = ~(certain_zero | certain_one)
            slope, bias = np.zeros(rows), certain_one.astype(float)
            if side is AffineBoundSide.LOWER:
                selected = uncertain & (voltage_ref > theta)
                denominator = np.nextafter(box_max[selected] - theta[selected], np.inf)
                slope[selected] = np.nextafter(1 / denominator, 0.)
                bias[selected] = -theta[selected] * slope[selected]
            else:
                bias[uncertain] = 1.
                selected = uncertain & (voltage_ref < theta) & (box_min < theta)
                denominator = np.nextafter(theta[selected] - box_min[selected], np.inf)
                slope[selected] = np.nextafter(1 / denominator, 0.)
                bias[selected] = 1 - theta[selected] * slope[selected]
            plane = _FloatPlanes(voltage.coefficients * slope[:, None], voltage.intercepts * slope + bias)
            magnitude = slope * (terminal * np.sum(np.abs(voltage.coefficients), axis=1)
                                 + np.abs(voltage.intercepts) + np.abs(theta)) + 1
            plane = _float_correct(plane, magnitude, columns + 10, side)
            # Stable indicator constants have no arithmetic error.
            stable = ~uncertain
            plane = _float_choose(stable, _FloatPlanes(np.zeros_like(weights), certain_one.astype(float)), plane)
            crossings.append(plane)
        crossing_low, crossing_high = crossings
        prefix_low = _float_choose(crossing_low.coefficients @ reference + crossing_low.intercepts
                                   > prefix_low.coefficients @ reference + prefix_low.intercepts,
                                   crossing_low, prefix_low)
        summed = _float_add(prefix_high, crossing_high, 1., terminal, AffineBoundSide.UPPER)
        prefix_high = _float_choose(summed.coefficients @ reference + summed.intercepts < 1., summed, one)
        low_time = _float_add(low_time, prefix_high, -1., terminal, AffineBoundSide.LOWER)
        high_time = _float_add(high_time, prefix_low, -1., terminal, AffineBoundSide.UPPER)
    earliest = _FloatPlanes(np.zeros_like(weights), np.full(rows, float(min(terminal, np.min(lower) + delay))))
    low_time = _float_choose(low_time.coefficients @ reference + low_time.intercepts < earliest.intercepts,
                             earliest, low_time)
    high_time = _float_choose(high_time.coefficients @ reference + high_time.intercepts > terminal,
                              constant, high_time)
    return _FloatLayer(low_time, high_time, upper)


def _time_shift_window(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray, drift: np.ndarray,
                       theta_low: np.ndarray, theta_high: np.ndarray, voltage_error: np.ndarray,
                       terminal: int, delay: int, strict: bool) -> tuple[np.ndarray, np.ndarray]:
    """Box interval of each firing time: earliest possible and latest certain crossing."""
    rows = len(weights)
    first, last = np.full(rows, float(terminal)), np.full(rows, float(terminal))
    for instant in range(max(0, terminal - delay)):
        stable, unstable = upper <= instant, (lower <= instant) & (upper > instant)
        ramp = (instant + 1) * drift
        box_max = np.sum(weights * stable + np.maximum(weights, 0) * unstable, axis=1) + ramp + voltage_error
        box_min = np.sum(weights * stable + np.minimum(weights, 0) * unstable, axis=1) + ramp - voltage_error
        possible = box_max > theta_low if strict else box_max >= theta_low
        certain = box_min > theta_high if strict else box_min >= theta_high
        first = np.where((first == terminal) & possible, min(terminal, instant + delay), first)
        last = np.where((last == terminal) & certain, min(terminal, instant + delay), last)
    return first, last


def time_shift_box(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray, threshold: float, terminal: int,
                   delay: int = 1, *, bias: np.ndarray | None = None, strict: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Interval propagation through one layer with the time-shift rounding guards."""
    weights = np.asarray(weights, dtype=np.float64)
    rows, columns = weights.shape
    drift = np.zeros(rows) if bias is None else np.asarray(bias, dtype=np.float64)
    voltage_size = np.sum(np.abs(weights), axis=1) + (terminal + 1) * np.abs(drift)
    voltage_error = _float_error(voltage_size, columns + terminal + 4)
    return _time_shift_window(weights, np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64), drift,
                              np.nextafter(threshold - voltage_error, -np.inf),
                              np.nextafter(threshold + voltage_error, np.inf), voltage_error, terminal, delay, strict)


def _fit_time_shift_batch(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                           threshold: float, terminal: int, delay: int = 1,
                           window: tuple[np.ndarray, np.ndarray] | None = None, *,
                           bias: np.ndarray | None = None, strict: bool = True) -> _FloatLayer:
    """Translating arrival lines solved at the threshold, one plane per side.

    ``bias`` is a current added at every instant, so the voltage at instant
    ``t`` also holds ``(t + 1) * bias``; it joins the slope in the instant.
    ``strict=False`` fires on reaching the threshold instead of exceeding it.

    Inside a neuron's firing window every undetermined arrival step is bounded
    by a line in ``instant - input_time`` with a fixed slope, so the voltage
    bound is jointly linear in the instant and the input times. Its threshold
    crossing gives the firing-time plane; one chord per side repairs the
    clamp at the window ends. Slopes are rounded toward zero, which keeps every
    line valid in real arithmetic; the remaining float error moves intercepts
    outward.
    """
    weights = np.asarray(weights, dtype=np.float64)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if (weights.ndim != 2 or not weights.size or weights.shape[1] != len(lower)
            or lower.shape != upper.shape or not np.isfinite(weights).all()
            or not np.isfinite(threshold) or threshold <= 0 or terminal < 1 or delay < 0):
        raise ValueError("invalid IF time-shift parameters")
    if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower != np.floor(lower)) or np.any(upper != np.floor(upper))
            or np.any(lower < 0) or np.any(lower > upper) or np.any(upper > terminal)):
        raise ValueError("time-shift bounds require an integer spike-time box")
    rows, columns = weights.shape
    drift = np.zeros(rows) if bias is None else np.asarray(bias, dtype=np.float64)
    if drift.shape != (rows,) or not np.isfinite(drift).all():
        raise ValueError("invalid IF time-shift bias")
    reference = np.floor((lower + upper) / 2)
    absolute = np.abs(weights)
    voltage_size = np.sum(absolute, axis=1) + (terminal + 1) * np.abs(drift)
    voltage_error = _float_error(voltage_size, columns + terminal + 4)
    theta_low = np.nextafter(threshold - voltage_error, -np.inf)   # firing implies real V above this
    theta_high = np.nextafter(threshold + voltage_error, np.inf)   # real V above this implies firing
    first, last = _time_shift_window(weights, lower, upper, drift, theta_low, theta_high, voltage_error,
                                     terminal, delay, strict)
    if window is not None:
        first = np.maximum(first, np.asarray(window[0], dtype=np.float64))
        last = np.minimum(last, np.asarray(window[1], dtype=np.float64))
    if np.any(first > last):
        raise ArithmeticError("inconsistent IF firing window")
    tau_low = first - delay
    tau_high = np.minimum(last - delay, terminal - delay - 1)
    kappa = last - delay - 1
    width = last - first
    # Inputs with a known time are not relaxed one by one: their summed
    # contribution is a known function of the instant, bounded by one line.
    known_input = lower == upper
    grid = np.arange(max(1, terminal - delay), dtype=np.float64)
    known = weights[:, known_input] @ (lower[known_input][:, None] <= grid[None, :]).astype(np.float64)
    first_index, second_index = np.triu_indices(len(grid), 1)
    known_slopes = np.concatenate([np.zeros((rows, 1)), (known[:, second_index] - known[:, first_index])
                                   / (grid[second_index] - grid[first_index])[None, :]], axis=1)
    allowed = np.concatenate([np.ones((rows, 1), dtype=bool),
                              (grid[first_index][None, :] >= tau_low[:, None])
                              & (grid[second_index][None, :] <= tau_high[:, None])], axis=1)
    inside = (grid[None, :] >= tau_low[:, None]) & (grid[None, :] <= tau_high[:, None])
    residual = known[:, None, :] - known_slopes[:, :, None] * grid[None, None, :]
    known_above = np.max(np.where(inside[:, None, :], residual, -np.inf), axis=2, initial=-np.inf)
    known_below = np.min(np.where(inside[:, None, :], residual, np.inf), axis=2, initial=np.inf)
    arrived = (upper[None, :] <= tau_low[:, None]) & ~known_input[None, :]
    undetermined = (~arrived & ~known_input[None, :] & (lower[None, :] <= tau_high[:, None])
                    & (weights != 0) & (width > 0)[:, None])
    positive = weights > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        slope_up = np.where(undetermined, np.nextafter(weights / (upper[None, :] - tau_low[:, None]), 0.), 0.)
        slope_low = np.where(undetermined,
                             np.nextafter(weights / (tau_high[:, None] - lower[None, :] + 1), 0.), 0.)
    base = np.sum(np.where(arrived, weights, 0.), axis=1) + drift
    tiny = np.nextafter(0., 1.)
    row_index = np.arange(rows)

    def solve(side: AffineBoundSide) -> _FloatPlanes:
        lower_side = side is AffineBoundSide.LOWER
        # Lines through the arrived level w keep a constant w; lines through
        # zero keep only their slope. Which sign uses which is mirrored.
        through_weight = positive if lower_side else ~positive
        slopes_all = np.where(through_weight, slope_up, slope_low)
        fixed = base + np.sum(np.where(undetermined & through_weight, weights, 0.), axis=1)
        anchor = tau_low if lower_side else kappa
        theta = theta_low if lower_side else theta_high
        edge = first if lower_side else last
        sign = 1. if lower_side else -1.
        known_levels = known_above if lower_side else known_below
        live = allowed & (width > 0)[:, None] & np.isfinite(known_levels)
        constant = _FloatPlanes(np.zeros_like(weights), edge.copy())
        best, best_value = constant, edge.copy()
        selected = undetermined & positive
        target = (tau_low + tau_high) / 2
        chosen = np.full(rows, -1)
        for _ in range(5):
            slopes = np.where(selected, slopes_all, 0.)
            shift = np.sum(np.where(selected & ~through_weight, slopes, 0.), axis=1)
            # Known-time line: the candidate whose plane is best at the reference input.
            rest_total = np.sum(slopes, axis=1) + drift
            side_slopes = sign * slopes
            reach = np.sum(np.maximum(side_slopes * lower[None, :], side_slopes * upper[None, :]), axis=1)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                totals = rest_total[:, None] + known_slopes
                levels = (fixed + shift)[:, None] + known_levels + totals * anchor[:, None]
                gaps = sign * (theta[:, None] - levels)
                steep = totals > 1e-9 * (np.abs(rest_total)[:, None] + np.abs(known_slopes))
                largest = gaps + reach[:, None]
                factor = np.where(largest > 0, width[:, None] / largest, 0.)
                factor = np.where(steep, np.minimum(1 / totals, factor), 0.)
                gains = factor * (gaps + (side_slopes @ reference)[:, None])
                scores = np.where(live & steep & np.isfinite(gains), -gains, np.inf)
            fallback = ~np.any(np.isfinite(scores), axis=1)
            scores[fallback, 0] = 0.
            picked = np.argmin(scores, axis=1)
            has_line = live[row_index, picked]
            known_slope = np.where(has_line, known_slopes[row_index, picked], 0.)
            known_level = np.where(has_line, known_levels[row_index, picked], 0.)
            magnitude_a = np.sum(np.abs(slopes), axis=1) + np.abs(drift) + np.abs(known_slope)
            total = rest_total + known_slope
            error_a = _float_error(magnitude_a, columns + 6)
            # Voltage line at the anchor instant, as  level - slopes @ s.
            level = fixed + shift + known_level + total * anchor
            error_level = _float_error(2 * voltage_size + (np.abs(anchor) + terminal + 2) * magnitude_a + np.abs(theta),
                                       2 * columns + terminal + 16)
            # gap(s) = sign * (theta - V(anchor; s)) is underestimated; the plane is edge + sigma * sign * gap.
            gap_slopes = sign * slopes
            gap_zero = sign * (theta - level) - error_level
            products = np.maximum(gap_slopes * lower[None, :], gap_slopes * upper[None, :])
            gap_max = gap_zero + 2 * error_level + np.sum(products, axis=1)
            gap_max = gap_max + _float_error(np.sum(np.abs(products), axis=1) + np.abs(gap_zero), columns + 6)
            sloped = (total - error_a > 0) & (total > 1e-9 * magnitude_a)
            usable = (width > 0) & (gap_max > 0) & sloped
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                by_width = np.nextafter(width / np.nextafter(gap_max, np.inf), 0.)
                by_slope = np.nextafter(1 / np.nextafter(total + error_a, np.inf), 0.)
                sigma = np.minimum(by_slope, by_width)
            sigma = np.where(usable, sigma, 0.)
            plane = _FloatPlanes(sign * sigma[:, None] * gap_slopes, edge + sign * sigma * gap_zero)
            magnitude = sigma * (terminal * magnitude_a + np.abs(gap_zero)) + terminal + 1
            plane = _float_correct(plane, magnitude, columns + 10, side)
            value = plane.coefficients @ reference + plane.intercepts
            better = usable & (value > best_value if lower_side else value < best_value)
            best = _float_choose(better, plane, best)
            best_value = np.where(better, value, best_value)
            # Re-pick each line at the reference crossing: lowest voltage for
            # the lower plane, highest voltage for the upper plane.
            with np.errstate(divide="ignore", invalid="ignore"):
                crossing = anchor + sign * (gap_zero + gap_slopes @ reference) / np.where(total > tiny, total, 1.)
            target = np.clip(np.where(usable & sloped, crossing, target), tau_low, tau_high)
            before = target[:, None] < reference[None, :]          # input not yet arrived at the crossing
            after = target[:, None] - reference[None, :] + 1 > 0
            pick = np.where(through_weight, before, after)
            updated = undetermined & pick
            if not np.any(updated != selected) and np.array_equal(picked, chosen):
                break
            selected, chosen = updated, picked
        return best

    return _FloatLayer(solve(AffineBoundSide.LOWER), solve(AffineBoundSide.UPPER), upper)


def _backward_float(local_layers: Sequence[_FloatLayer], specifications: np.ndarray,
                    side: AffineBoundSide, deadline: float | None) -> _FloatPlanes:
    coefficients = np.asarray(specifications, dtype=np.float64)
    intercepts = np.zeros(len(coefficients))
    for layer in reversed(local_layers):
        _check_deadline(deadline)
        positive, negative = np.maximum(coefficients, 0), np.minimum(coefficients, 0)
        low, high = (layer.lower, layer.upper) if side is AffineBoundSide.LOWER else (layer.upper, layer.lower)
        next_coefficients = positive @ low.coefficients + negative @ high.coefficients
        next_intercepts = intercepts + positive @ low.intercepts + negative @ high.intercepts
        # Sum absolute contributions before cancellation; coefficient roundoff
        # is converted into a scalar intercept error using the input box.
        local_size_low = np.abs(low.coefficients) @ layer.input_upper + np.abs(low.intercepts)
        local_size_high = np.abs(high.coefficients) @ layer.input_upper + np.abs(high.intercepts)
        magnitude = np.abs(intercepts) + positive @ local_size_low - negative @ local_size_high
        corrected = _float_correct(_FloatPlanes(next_coefficients, next_intercepts), magnitude,
                                    2 * coefficients.shape[1] + 4, side)
        coefficients, intercepts = corrected.coefficients, corrected.intercepts
    return _FloatPlanes(coefficients, intercepts)


def _float_support(domain: IFTimeDomain, planes: _FloatPlanes, side: AffineBoundSide) -> np.ndarray:
    coefficients = planes.coefficients if side is AffineBoundSide.UPPER else -planes.coefficients
    intercepts = planes.intercepts if side is AffineBoundSide.UPPER else -planes.intercepts
    if domain.norm is IFTimeNorm.LINF:
        lower, upper = np.asarray(domain.lower, dtype=float), np.asarray(domain.upper, dtype=float)
        endpoints = np.where(coefficients >= 0, upper, lower)
        products = coefficients * endpoints
        values = np.sum(products, axis=1) + intercepts
        magnitude = np.sum(np.abs(products), axis=1) + np.abs(intercepts)
        values = np.nextafter(values + _float_error(magnitude, coefficients.shape[1] + 4), np.inf)
        return values if side is AffineBoundSide.UPPER else -values
    point = np.asarray(domain.representative, dtype=np.float64)
    values = coefficients @ point + intercepts
    depth = len(domain.fixed_prefix)
    order = np.argsort(-np.abs(coefficients[:, depth:]), axis=1, kind="stable")
    sorted_coefficients = np.take_along_axis(coefficients[:, depth:], order, axis=1)
    centers = np.broadcast_to(np.asarray(domain.center[depth:]), sorted_coefficients.shape)
    centers = np.take_along_axis(centers, order, axis=1)
    capacities = np.where(sorted_coefficients >= 0, domain.terminal - centers, centers)
    spent_before = np.cumsum(capacities, axis=1) - capacities
    used = np.minimum(capacities, np.maximum(0, domain.remaining_budget - spent_before))
    gains = np.sum(np.abs(sorted_coefficients) * used, axis=1)
    values += gains
    magnitude = np.abs(coefficients) @ point + np.abs(intercepts) + gains
    values = np.nextafter(values + _float_error(magnitude, coefficients.shape[1] + 4), np.inf)
    return values if side is AffineBoundSide.UPPER else -values


def _verify_float_affine(weights: Sequence[np.ndarray], domain: IFTimeDomain, prediction: int,
                         threshold: float, intervals: Sequence[IFLayerTimeInterval] | None,
                         deadline: float | None, relaxation: IFAffineRelaxation,
                         optimizer: IFNeuronAffineOptimizer | None) -> IFAffineCertificate:
    lower = np.maximum(0, np.asarray(domain.center, dtype=np.float64) - domain.remaining_budget)
    upper = np.minimum(domain.terminal, np.asarray(domain.center, dtype=np.float64) + domain.remaining_budget)
    depth = len(domain.fixed_prefix)
    lower[:depth] = upper[:depth] = domain.fixed_prefix
    history: list[_FloatLayer] = []
    layers: list[FloatAffineLayer] = []
    for index, matrix in enumerate(weights, 1):
        _check_deadline(deadline)
        values = np.asarray(matrix, dtype=np.float64)
        interval = intervals[index - 1] if intervals is not None else None
        if values.ndim != 2 or values.shape[1] != len(lower):
            raise ValueError("invalid IF weight shape")
        if interval is not None and (
                len(interval.minimum_time) != len(values) or len(interval.maximum_time) != len(values)
                or any(lo < min(index, domain.terminal) or lo > hi or hi > domain.terminal
                       for lo, hi in zip(interval.minimum_time, interval.maximum_time))):
            raise ValueError("invalid precomputed IF time interval")
        if relaxation in (IFAffineRelaxation.DIRECT_LP, IFAffineRelaxation.DIRECT_SMT, IFAffineRelaxation.INCREMENTAL):
            if optimizer is None:
                raise ValueError("optimized IF bounds require their optimizer")
            local = _fit_optimized_batch(values, lower, upper, threshold, domain.terminal, optimizer, index, interval)
        elif relaxation is IFAffineRelaxation.TIME_SHIFT:
            given = (None if interval is None else
                     (np.asarray(interval.minimum_time, dtype=np.float64),
                      np.asarray(interval.maximum_time, dtype=np.float64)))
            local = _fit_time_shift_batch(values, lower, upper, threshold, domain.terminal, window=given)
            if interval is None:
                # One refit: back-substituted integer bounds shrink each firing window.
                trial = history + [local]
                units = np.eye(len(values))
                refit_low = np.maximum(min(index, domain.terminal), np.ceil(_float_support(
                    domain, _backward_float(trial, units, AffineBoundSide.LOWER, deadline), AffineBoundSide.LOWER)))
                refit_high = np.minimum(domain.terminal, np.floor(_float_support(
                    domain, _backward_float(trial, units, AffineBoundSide.UPPER, deadline), AffineBoundSide.UPPER)))
                local = _fit_time_shift_batch(values, lower, upper, threshold, domain.terminal,
                                              window=(refit_low, refit_high))
        else:
            local = _fit_time_grid_batch(values, lower, upper, threshold, domain.terminal)
        if interval is not None:
            minima, maxima = interval.minimum_time, interval.maximum_time
            fixed = np.asarray(minima) == maxima
            constants = _FloatPlanes(np.zeros_like(values), np.asarray(minima, dtype=np.float64))
            local = _FloatLayer(_float_choose(fixed, constants, local.lower),
                                _float_choose(fixed, constants, local.upper), upper)
        history.append(local)
        if interval is None:
            units = np.eye(len(values))
            low_planes = _backward_float(history, units, AffineBoundSide.LOWER, deadline)
            high_planes = _backward_float(history, units, AffineBoundSide.UPPER, deadline)
            minima = tuple(map(int, np.maximum(min(index, domain.terminal),
                                               np.ceil(_float_support(domain, low_planes, AffineBoundSide.LOWER)))))
            maxima = tuple(map(int, np.minimum(domain.terminal,
                                               np.floor(_float_support(domain, high_planes, AffineBoundSide.UPPER)))))
            if relaxation in (IFAffineRelaxation.TIME_GRID, IFAffineRelaxation.TIME_SHIFT):
                # Never looser than interval propagation: intersect with the box of this layer's inputs.
                box_low, box_high = time_shift_box(values, lower, upper, threshold, domain.terminal)
                minima = tuple(int(max(a, b)) for a, b in zip(minima, box_low))
                maxima = tuple(int(min(a, b)) for a, b in zip(maxima, box_high))
        else:
            zeros = np.zeros((len(values), len(domain.center)))
            low_planes = _FloatPlanes(zeros, np.asarray(minima, dtype=np.float64))
            high_planes = _FloatPlanes(zeros, np.asarray(maxima, dtype=np.float64))
        if any(lo > hi for lo, hi in zip(minima, maxima)):
            raise ArithmeticError("inconsistent float64 affine output bounds")
        layers.append(FloatAffineLayer(low_planes, high_planes, minima, maxima, local))
        lower, upper = np.asarray(minima, dtype=np.float64), np.asarray(maxima, dtype=np.float64)
    count = len(weights[-1])
    if not 0 <= prediction < count:
        raise ValueError("invalid baseline prediction")
    specifications = np.eye(count)
    specifications[:, prediction] -= 1
    margins = _backward_float(history, specifications, AffineBoundSide.LOWER, deadline)
    differences = tuple(map(float, _float_support(domain, margins, AffineBoundSide.LOWER)))
    if relaxation in (IFAffineRelaxation.TIME_GRID, IFAffineRelaxation.TIME_SHIFT):
        # The interval gap is a valid margin too; keep whichever is larger.
        differences = tuple(max(value, float(lower[i] - upper[prediction])) if i != prediction else value
                            for i, value in enumerate(differences))
    integers = tuple(ceil(value) for value in differences)
    proved = all(i == prediction or value >= int(i < prediction) for i, value in enumerate(integers))
    _check_deadline(deadline)
    return IFAffineCertificate(proved, prediction, differences, integers, tuple(layers), margins.forms())


def fit_if_neuron_affine(
    weights: Sequence[float],
    lower: Sequence[int | Fraction],
    upper: Sequence[int | Fraction],
    *,
    threshold: float = 100.0,
    terminal: int = 5,
    delay: int = 1,
    relaxation: IFAffineRelaxation = IFAffineRelaxation.ORDER_CELLS,
    optimizer: IFNeuronAffineOptimizer | None = None,
) -> IFNeuronAffineBounds:
    if delay < 0 or terminal < 1 or threshold <= 0:
        raise ValueError("invalid IF dynamics")
    if not np.isfinite(weights).all() or not np.isfinite(threshold):
        raise ValueError("non-finite IF parameters")
    if not isinstance(relaxation, IFAffineRelaxation):
        raise ValueError("invalid IF affine relaxation")
    if relaxation is IFAffineRelaxation.INCREMENTAL:
        if optimizer is None:
            raise ValueError("incremental IF bounds require an explicit optimizer")
        return optimizer.fit(weights, lower, upper, threshold=threshold, terminal=terminal, delay=delay)
    if relaxation is IFAffineRelaxation.DIRECT_LP:
        return IFDirectLPOptimizer().fit(weights, lower, upper, threshold=threshold, terminal=terminal, delay=delay)
    if relaxation is IFAffineRelaxation.DIRECT_SMT:
        from snnverify.verification.if_smt import IFSMTOptimizer
        return IFSMTOptimizer().fit(weights, lower, upper, threshold=threshold, terminal=terminal, delay=delay)
    if relaxation is IFAffineRelaxation.TIME_SHIFT:
        layer = _fit_time_shift_batch(np.asarray([weights], dtype=np.float64),
                                      np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64),
                                      threshold, terminal, delay)
        return IFNeuronAffineBounds(layer.lower.forms()[0], layer.upper.forms()[0], 0, 0)
    if relaxation is IFAffineRelaxation.TIME_GRID:
        layer = _fit_time_grid_batch(np.asarray([weights], dtype=np.float64),
                                    np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64),
                                    threshold, terminal, delay)
        return IFNeuronAffineBounds(layer.lower.forms()[0], layer.upper.forms()[0], 0, 0)
    return _fit_neuron(tuple(Fraction.from_float(float(value)) for value in weights),
                       tuple(Fraction(value) for value in lower),
                       tuple(Fraction(value) for value in upper),
                       Fraction.from_float(threshold), Fraction(terminal), Fraction(delay))


def backward_if_affine(
    local_layers: Sequence[tuple[IFNeuronAffineBounds, ...]],
    specification: AffineForm,
    *, side: AffineBoundSide = AffineBoundSide.LOWER,
    deadline: float | None = None,
) -> AffineForm:
    """CROWN back-substitution for one linear specification on layer outputs.

    Coefficients are stored per graph node. All successors contribute to the
    same next_coefficients vector before any bound for that preceding layer
    is selected. Thus a zero aggregate coefficient never relaxes its node.
    """
    if not isinstance(side, AffineBoundSide):
        raise ValueError("invalid affine bound side")
    coefficients = specification.coefficients
    intercept = specification.intercept
    for local in reversed(local_layers):
        _check_deadline(deadline)
        if not local or len(coefficients) != len(local):
            raise ValueError("CROWN specification and layer dimensions differ")
        input_dimension = len(local[0].lower.coefficients)
        next_coefficients = [Fraction(0)] * input_dimension
        for coefficient, neuron in zip(coefficients, local):
            if coefficient == 0:
                continue
            _check_deadline(deadline)
            if side is AffineBoundSide.LOWER:
                selected = neuron.lower if coefficient > 0 else neuron.upper
            else:
                selected = neuron.upper if coefficient > 0 else neuron.lower
            if not isinstance(selected, AffineForm):
                raise ValueError("use batched back-substitution for float64 local planes")
            if len(selected.coefficients) != input_dimension:
                raise ValueError("inconsistent local affine dimensions")
            intercept += coefficient * selected.intercept
            for index, slope in enumerate(selected.coefficients):
                if slope:
                    contribution = slope if coefficient == 1 else coefficient * slope
                    next_coefficients[index] = (next_coefficients[index] + contribution
                                                if next_coefficients[index] else contribution)
        coefficients = tuple(next_coefficients)
    return AffineForm(coefficients, intercept)


def verify_if_affine(
    weights: Sequence[np.ndarray], domain: IFTimeDomain, prediction: int,
    *, threshold: float = 100.0,
    relaxation: IFAffineRelaxation = IFAffineRelaxation.ORDER_CELLS,
    layer_intervals: Sequence[IFLayerTimeInterval] | None = None,
    deadline: float | None = None,
    optimizer: IFNeuronAffineOptimizer | None = None,
) -> IFAffineCertificate:
    """Backward CROWN using IF affine relaxations and direct output gaps.

    Intermediate boxes come from unit back-substitution or supplied BC-IBP
    intervals enclosing this same domain. Supplied intervals avoid repeating
    neuron-wise backward queries on large networks. In either construction,
    each class margin starts afresh with e_competitor - e_prediction. There
    is no output-wise lower-minus-upper certification path.
    """
    if not weights:
        raise ValueError("empty IF network")
    _check_deadline(deadline)
    if layer_intervals is not None and len(layer_intervals) != len(weights):
        raise ValueError("precomputed IF interval count differs from the network")
    context = getattr(optimizer, "input_domain", None)
    if context is not None and (
            domain.center != context.center or domain.terminal != context.terminal
            or domain.norm is not context.norm or domain.budget > context.budget
            or domain.fixed_prefix[:len(context.fixed_prefix)] != context.fixed_prefix):
        raise ValueError("optimizer input domain does not contain the requested domain")
    if relaxation in (IFAffineRelaxation.TIME_GRID, IFAffineRelaxation.TIME_SHIFT, IFAffineRelaxation.DIRECT_LP,
                      IFAffineRelaxation.DIRECT_SMT, IFAffineRelaxation.INCREMENTAL):
        if relaxation is IFAffineRelaxation.INCREMENTAL and optimizer is None:
            raise ValueError("incremental IF bounds require an explicit optimizer")
        if optimizer is None:
            if relaxation is IFAffineRelaxation.DIRECT_LP:
                optimizer = IFDirectLPOptimizer(deadline=deadline)
            elif relaxation is IFAffineRelaxation.DIRECT_SMT:
                from snnverify.verification.if_smt import IFSMTOptimizer
                optimizer = IFSMTOptimizer(deadline=deadline)
        if optimizer is not None and optimizer.relaxation is not relaxation:
            raise ValueError("IF optimizer and requested relaxation differ")
        return _verify_float_affine(weights, domain, prediction, threshold, layer_intervals, deadline,
                                    relaxation, optimizer)
    input_lower, input_upper = domain.lower, domain.upper
    layers: list[IFAffineLayer] = []
    for layer_index, matrix in enumerate(weights, 1):
        _check_deadline(deadline)
        values = np.asarray(matrix, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(input_lower):
            raise ValueError("invalid IF weight shape")
        earliest_physical = min(layer_index, domain.terminal)
        interval = layer_intervals[layer_index - 1] if layer_intervals is not None else None
        if interval is not None and (
            len(interval.minimum_time) != len(values) or len(interval.maximum_time) != len(values) or any(
                lo < earliest_physical or lo > hi or hi > domain.terminal
                for lo, hi in zip(interval.minimum_time, interval.maximum_time)
            )
        ):
            raise ValueError("invalid precomputed IF time interval")
        local_bounds = []
        local_zeros = (Fraction(0),) * len(input_lower)
        for index, row in enumerate(values):
            _check_deadline(deadline)
            if interval is not None and interval.minimum_time[index] == interval.maximum_time[index]:
                # A BC-IBP certificate fixing this node on the current input
                # domain is an exact constant for CROWN on that same domain.
                constant = AffineForm(local_zeros, Fraction(interval.minimum_time[index]))
                local_bounds.append(IFNeuronAffineBounds(constant, constant, 0, 0))
            else:
                local_bounds.append(fit_if_neuron_affine(tuple(float(x) for x in row), input_lower, input_upper,
                                                        threshold=threshold, terminal=domain.terminal,
                                                        relaxation=relaxation))
        local = tuple(local_bounds)
        history = tuple(layer.local_bounds for layer in layers) + (local,)
        # Actual spike bins are integers: ceil/floor safely tighten the next local box.
        if layer_intervals is None:
            units = tuple(AffineForm(tuple(Fraction(int(index == other)) for other in range(len(local))))
                          for index in range(len(local)))
            lower_forms = tuple(backward_if_affine(history, unit, side=AffineBoundSide.LOWER, deadline=deadline)
                                for unit in units)
            upper_forms = tuple(backward_if_affine(history, unit, side=AffineBoundSide.UPPER, deadline=deadline)
                                for unit in units)
            minima = tuple(max(earliest_physical, ceil(domain.minimum(form))) for form in lower_forms)
            maxima = tuple(min(domain.terminal, floor(domain.maximum(form))) for form in upper_forms)
        else:
            assert interval is not None
            minima, maxima = interval.minimum_time, interval.maximum_time
            zeros = (Fraction(0),) * len(domain.center)
            lower_forms = tuple(AffineForm(zeros, Fraction(value)) for value in minima)
            upper_forms = tuple(AffineForm(zeros, Fraction(value)) for value in maxima)
        if any(lo > hi for lo, hi in zip(minima, maxima)):
            raise ArithmeticError("inconsistent affine output bounds")
        layers.append(IFAffineLayer(lower_forms, upper_forms, minima, maxima, local))
        input_lower = tuple(Fraction(value) for value in minima)
        input_upper = tuple(Fraction(value) for value in maxima)
    output_dimension = len(layers[-1].local_bounds)
    if not 0 <= prediction < output_dimension:
        raise ValueError("invalid baseline prediction")
    history = tuple(layer.local_bounds for layer in layers)
    specifications = tuple(AffineForm(tuple(Fraction(int(other == competitor) - int(other == prediction))
                                            for other in range(output_dimension)))
                           for competitor in range(output_dimension))
    margin_forms = tuple(backward_if_affine(history, specification, deadline=deadline) for specification in specifications)
    differences = tuple(domain.minimum(form) for form in margin_forms)
    integers = tuple(ceil(value) for value in differences)
    proved = all(index == prediction or integers[index] >= int(index < prediction)
                 for index in range(len(differences)))
    return IFAffineCertificate(proved, prediction, differences, integers, tuple(layers), margin_forms)
