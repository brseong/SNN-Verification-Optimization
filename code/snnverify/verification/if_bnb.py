"""Finite-domain search for historical cumulative IF with explicit affine bounds.

The affine audit and this search share IFTimeDomain and the canonical IF
forward. This supports arbitrary hidden depth; it is separate from ETTFS
and from the historical single-hidden-layer incremental command driver.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
import math
from typing import Callable, Sequence
import time

import numpy as np

from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import (
    AffineForm, FloatAffineForm, IFAffineRelaxation, IFAffineTimeout, IFAffineSolverError, IFNeuronAffineOptimizer,
    IFDirectLPOptimizer, IFLPFailure, IFLPProgress, IFLPStage, IFLPStatistics, IFLayerTimeInterval, IFTimeDomain, IFTimeNorm, verify_if_affine,
)
from snnverify.verification.if_bounds import ibp_prove_robust_multilayer, ibp_prove_robust_box, if_voltage_roundoff_bounds
from snnverify.verification.if_smt import IFSMTOptimizer, IFSMTProgress, IFSMTStatistics
from snnverify.verification.if_config import CFG
from snnverify.verification.if_types import threshold
from snnverify.verification.protocol import LIFVerdict


class IFBranchMethod(StrEnum):
    BC_IBP = "bc_ibp"
    BC_IBP_CROWN = "bc_ibp_crown"
    CROWN = "crown"
    IBP = "ibp"
    IBP_CROWN = "ibp_crown"

    @classmethod
    def for_norm(cls, norm: IFTimeNorm) -> tuple[IFBranchMethod, ...]:
        if norm is IFTimeNorm.LINF:
            return (cls.IBP, cls.IBP_CROWN, cls.CROWN)
        return (cls.BC_IBP, cls.BC_IBP_CROWN, cls.CROWN)


@dataclass(frozen=True)
class IFBranchNodeCheck:
    fixed_prefix: tuple[int, ...]
    remaining_budget: int
    bc_ibp_proved: bool
    crown_proved: bool | None
    crown_lower_forms: tuple[AffineForm | FloatAffineForm, ...] | None
    ibp_proved: bool | None = None


@dataclass
class IFBranchResult:
    method: IFBranchMethod
    prediction: int
    verdict: LIFVerdict = LIFVerdict.UNKNOWN
    seconds: float = 0.0
    nodes: int = 0
    branches: int = 0
    bc_ibp_calls: int = 0
    bc_ibp_split_calls: int = 0
    bc_ibp_prunes: int = 0
    crown_calls: int = 0
    crown_prunes: int = 0
    exact_forwards: int = 1
    exact_leaves: int = 0
    max_depth: int = 0
    bc_ibp_seconds: float = 0.0
    crown_seconds: float = 0.0
    crown_calls_by_depth: dict[int, int] = field(default_factory=dict)
    crown_prunes_by_depth: dict[int, int] = field(default_factory=dict)
    nodes_by_depth: dict[int, int] = field(default_factory=dict)
    witness: tuple[int, ...] | None = None
    witness_prediction: int | None = None
    node_checks: list[IFBranchNodeCheck] = field(default_factory=list)
    lp_statistics: IFLPStatistics | None = None
    smt_statistics: IFSMTStatistics | None = None
    smt_last_progress: IFSMTProgress | None = None
    error: str | None = None
    ibp_calls: int = 0
    ibp_prunes: int = 0
    ibp_seconds: float = 0.0


@dataclass(frozen=True)
class IFBranchProgress:
    method: IFBranchMethod
    elapsed_seconds: float
    nodes: int
    depth: int
    bc_ibp_prunes: int
    crown_calls: int
    crown_prunes: int
    lp: IFLPProgress | None
    ibp_prunes: int = 0
    smt: IFSMTProgress | None = None


def verify_if_branch_and_bound(
    config: CFG,
    weights: Sequence[np.ndarray],
    domain: IFTimeDomain,
    *,
    method: IFBranchMethod = IFBranchMethod.BC_IBP_CROWN,
    timeout: float | None = 30.0,
    record_nodes: bool = False,
    relaxation: IFAffineRelaxation = IFAffineRelaxation.ORDER_CELLS,
    guard_roundoff: bool = False,
    on_progress: Callable[[IFBranchProgress], None] | None = None,
    on_lp_failure: Callable[[IFLPFailure], None] | None = None,
    optimizer: IFNeuronAffineOptimizer | None = None,
) -> IFBranchResult:
    """Use the selected certificate(s) at every node of the same input DFS.

    CROWN alone uses no BC-IBP calls, intervals or fixed-node substitutions;
    its intermediate boxes are obtained by CROWN unit back-substitution.

    Children commit the next input time, in increasing displacement cost.
    Each selected method covers the same domain, under its configured norm.
    A failed certificate never implies non-robustness: only canonical forward
    replay supplies a witness. A fully discharged tree proves robustness.
    """
    if not isinstance(method, IFBranchMethod):
        raise ValueError("unsupported IF branching method")
    allowed = IFBranchMethod.for_norm(domain.norm)
    if method not in allowed:
        raise ValueError("IF interval method does not match the input norm")
    uses_crown = method not in (IFBranchMethod.BC_IBP, IFBranchMethod.IBP)
    if uses_crown and relaxation is IFAffineRelaxation.INCREMENTAL and optimizer is None:
        raise ValueError("incremental IF bounds require an explicit optimizer")
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    if len(weights) < 2:
        raise ValueError("the multi-layer BC-IBP search requires a hidden layer")
    if config.num_steps != domain.terminal + 1:
        raise ValueError("IF configuration and time domain horizons differ")
    dimensions = (len(domain.center),) + tuple(matrix.shape[0] for matrix in weights)
    dense = tuple(np.asarray(matrix, dtype=np.float64).reshape(matrix.shape[0], -1) for matrix in weights)
    if dimensions != tuple(config.n_layer_neurons) or any(
        matrix.shape[1] != incoming for matrix, incoming in zip(dense, dimensions)
    ):
        raise ValueError("IF configuration and weight dimensions differ")
    if (uses_crown and relaxation is IFAffineRelaxation.ORDER_CELLS
            and any(matrix.shape[1] > 4 for matrix in dense)):
        raise ValueError("order-cell CROWN supports fan-in at most four")
    reference_weights = [matrix.reshape((matrix.shape[0],) + config.layer_shapes[index])
                         for index, matrix in enumerate(dense)]
    input_shape = config.layer_shapes[0]
    if math.prod(input_shape) != len(domain.center):
        raise ValueError("IF input shape and domain dimensions differ")
    uses_bc = method in (IFBranchMethod.BC_IBP, IFBranchMethod.BC_IBP_CROWN)
    uses_box = method in (IFBranchMethod.IBP, IFBranchMethod.IBP_CROWN)
    voltage_errors = if_voltage_roundoff_bounds(dense, config.num_steps) if guard_roundoff and (uses_bc or uses_box) else None
    started = time.perf_counter()
    prediction = forward(config, reference_weights, np.asarray(domain.center).reshape(input_shape))
    result = IFBranchResult(method, prediction)
    depth = 0
    last_progress = started - 2.

    def emit_progress(lp: IFLPProgress | None = None, force: bool = False,
                      smt: IFSMTProgress | None = None) -> None:
        nonlocal last_progress
        now = time.perf_counter()
        entering_solver = lp is not None and lp.stage in (IFLPStage.LP, IFLPStage.SEPARATION)
        if smt is not None:
            result.smt_last_progress = smt
            entering_solver = True
        if on_progress is not None and (force or entering_solver or now - last_progress >= 1.):
            on_progress(IFBranchProgress(method, now - started, result.nodes, depth,
                                         result.bc_ibp_prunes, result.crown_calls,
                                         result.crown_prunes, lp, result.ibp_prunes, smt))
            last_progress = now

    def emit_smt_progress(progress: IFSMTProgress) -> None:
        emit_progress(smt=progress)

    if optimizer is not None:
        pass  # a caller-supplied optimizer keeps its own statistics and deadline
    elif uses_crown and relaxation is IFAffineRelaxation.DIRECT_LP:
        lp_optimizer = IFDirectLPOptimizer(deadline=started + timeout if timeout is not None else None,
                                           on_progress=emit_progress, on_failure=on_lp_failure)
        optimizer = lp_optimizer
        result.lp_statistics = lp_optimizer.statistics
    elif uses_crown and relaxation is IFAffineRelaxation.DIRECT_SMT:
        smt_optimizer = IFSMTOptimizer(deadline=started + timeout if timeout is not None else None,
                                       on_progress=emit_smt_progress)
        optimizer = smt_optimizer
        result.smt_statistics = smt_optimizer.statistics
    emit_progress(force=True)
    cache = {domain.center: prediction}
    stack = [domain]
    while stack:
        if timeout is not None and time.perf_counter() - started >= timeout:
            result.verdict = LIFVerdict.TIMEOUT
            break
        node = stack.pop()
        depth = len(node.fixed_prefix)
        result.nodes += 1
        result.nodes_by_depth[depth] = result.nodes_by_depth.get(depth, 0) + 1
        result.max_depth = max(result.max_depth, depth)
        if result.nodes % 128 == 0:
            emit_progress()
        point = node.representative
        image = np.asarray(point).reshape(input_shape)
        remaining = (np.asarray([np.unravel_index(index, input_shape)
                                 for index in range(depth, len(point))], dtype=int).reshape(-1, 2)
                     if uses_bc else np.empty((0, 2), dtype=int))
        bound_started = time.perf_counter()
        if uses_bc:
            result.bc_ibp_calls += 1
        bc_proved = uses_bc
        collect_intervals = method in (IFBranchMethod.BC_IBP_CROWN, IFBranchMethod.IBP_CROWN) and relaxation in (
            IFAffineRelaxation.TIME_GRID, IFAffineRelaxation.DIRECT_LP, IFAffineRelaxation.DIRECT_SMT,
            IFAffineRelaxation.INCREMENTAL)
        union_minima: list[np.ndarray] = []
        union_maxima: list[np.ndarray] = []
        for negative in range(node.remaining_budget + 1) if uses_bc else ():
            result.bc_ibp_split_calls += 1
            trace: list[tuple[np.ndarray, np.ndarray]] | None = [] if collect_intervals else None
            proved_split = ibp_prove_robust_multilayer(
                image, remaining, negative, node.remaining_budget - negative,
                reference_weights, config.num_steps, threshold, prediction, dimensions[-1],
                layer_bounds_return=trace,
                voltage_errors=voltage_errors,
            )
            if trace is not None:
                if not union_minima:
                    union_minima = [lo for lo, _ in trace]
                    union_maxima = [hi for _, hi in trace]
                else:
                    union_minima = [np.minimum(old, lo) for old, (lo, _) in zip(union_minima, trace)]
                    union_maxima = [np.maximum(old, hi) for old, (_, hi) in zip(union_maxima, trace)]
            if not proved_split:
                bc_proved = False
                if not collect_intervals:
                    break
        if uses_bc:
            result.bc_ibp_seconds += time.perf_counter() - bound_started
        box_proved = False
        if uses_box:
            result.ibp_calls += 1
            box_trace: list[tuple[np.ndarray, np.ndarray]] | None = [] if collect_intervals else None
            box_proved = ibp_prove_robust_box(
                np.asarray(node.lower, dtype=int), np.asarray(node.upper, dtype=int),
                reference_weights, config.num_steps, threshold, prediction,
                layer_bounds_return=box_trace, voltage_errors=voltage_errors,
            )
            result.ibp_seconds += time.perf_counter() - bound_started
            if box_trace is not None:
                union_minima = [lo for lo, _ in box_trace]
                union_maxima = [hi for _, hi in box_trace]
        crown_proved: bool | None = None
        crown_forms: tuple[AffineForm | FloatAffineForm, ...] | None = None
        if not (bc_proved or box_proved) and uses_crown:
            bound_started = time.perf_counter()
            result.crown_calls += 1
            result.crown_calls_by_depth[depth] = result.crown_calls_by_depth.get(depth, 0) + 1
            intervals = tuple(IFLayerTimeInterval(tuple(int(value) for value in lo), tuple(int(value) for value in hi))
                              for lo, hi in zip(union_minima, union_maxima)) if collect_intervals else None
            try:
                certificate = verify_if_affine(dense, node, prediction, threshold=float(threshold),
                                               relaxation=relaxation, layer_intervals=intervals,
                                               deadline=started + timeout if timeout is not None else None,
                                               optimizer=optimizer)
            except IFAffineTimeout:
                result.crown_seconds += time.perf_counter() - bound_started
                if record_nodes:
                    result.node_checks.append(IFBranchNodeCheck(node.fixed_prefix, node.remaining_budget,
                                                               bc_proved, None, None))
                result.verdict = LIFVerdict.TIMEOUT
                break
            except IFAffineSolverError as error:
                result.crown_seconds += time.perf_counter() - bound_started
                result.verdict = LIFVerdict.ERROR
                result.error = str(error)
                break
            result.crown_seconds += time.perf_counter() - bound_started
            crown_proved = certificate.proved
            crown_forms = certificate.competitor_lower_forms
        if record_nodes:
            result.node_checks.append(IFBranchNodeCheck(
                node.fixed_prefix, node.remaining_budget, bc_proved, crown_proved, crown_forms,
                box_proved if uses_box else None,
            ))
        if timeout is not None and time.perf_counter() - started >= timeout:
            result.verdict = LIFVerdict.TIMEOUT
            break
        if bc_proved:
            result.bc_ibp_prunes += 1
            continue
        if box_proved:
            result.ibp_prunes += 1
            continue
        if crown_proved:
            result.crown_prunes += 1
            result.crown_prunes_by_depth[depth] = result.crown_prunes_by_depth.get(depth, 0) + 1
            continue
        if point not in cache:
            cache[point] = forward(config, reference_weights, image)
            result.exact_forwards += 1
        if cache[point] != prediction:
            result.verdict = LIFVerdict.NOT_ROBUST
            result.witness, result.witness_prediction = point, cache[point]
            break
        if depth == len(point) or node.remaining_budget == 0:
            result.exact_leaves += 1
            continue
        values = sorted(range(int(node.lower[depth]), int(node.upper[depth]) + 1),
                        key=lambda value: (abs(value - node.center[depth]), value))
        result.branches += 1
        for value in reversed(values):
            stack.append(replace(node, fixed_prefix=node.fixed_prefix + (value,)))
    else:
        result.verdict = LIFVerdict.ROBUST
    result.seconds = time.perf_counter() - started
    emit_progress(force=True)
    return result
