"""Direct firing-time LP bounds: optimality, exact separation and CROWN use."""
from fractions import Fraction
from itertools import product
import time
from pathlib import Path

import numpy as np
import pytest

from snnverify.verification.if_affine import (
    highs_linprog,
    AffineBoundSide, FloatAffineForm, IFAffineRelaxation, IFAffineTimeout,
    IFDirectLPOptimizer, IFLPFailure, IFLPStage, IFTimeDomain, IFTimeNorm, verify_if_affine,
)
from snnverify.verification.if_bnb import IFBranchMethod, IFBranchProgress, verify_if_branch_and_bound
from snnverify.experiments.audits.if_affine import Fixture, reference_config, admissible_inputs
from snnverify.models.if_numpy import forward
from snnverify.verification.protocol import LIFVerdict


def rational_value(form: FloatAffineForm, point: tuple[int, ...]) -> Fraction:
    return Fraction.from_float(form.intercept) + sum(
        (Fraction.from_float(a) * x for a, x in zip(form.coefficients, point)), Fraction(0))


def neuron_time(weights: tuple[float, ...], point: tuple[int, ...], terminal: int = 4) -> int:
    for instant in range(terminal - 1):
        if sum(w for w, value in zip(weights, point) if value <= instant) > 100:
            return instant + 1
    return terminal


@pytest.mark.parametrize("weights", [
    (200., -200.), (200., -50.), (100.,), (150., 150., -150.),
    (-150., 250., -100.), (0., 0., 0.), (50., 50., 100.),
])
def test_cut_lp_matches_fully_enumerated_firing_graph_lp(weights: tuple[float, ...]) -> None:
    points = tuple(product(range(5), repeat=len(weights)))
    targets = np.asarray([neuron_time(weights, point) for point in points])
    x = np.asarray(points, dtype=float)
    midpoint = np.full(len(weights), 2.)
    rows = np.column_stack((x - midpoint, np.ones(len(x))))
    objective = np.zeros(len(weights) + 1)
    objective[-1] = -1.
    optimizer = IFDirectLPOptimizer()
    bounds = optimizer.fit(weights, (0,) * len(weights), (4,) * len(weights), threshold=100., terminal=4)
    assert isinstance(bounds.lower, FloatAffineForm) and isinstance(bounds.upper, FloatAffineForm)
    for point, value in zip(points, targets):
        assert rational_value(bounds.lower, point) <= int(value) <= rational_value(bounds.upper, point)
    for form, sign in ((bounds.lower, 1), (bounds.upper, -1)):
        complete = highs_linprog(objective, rows, sign * targets)
        assert complete.success
        assert abs(sign * form.evaluate((2,) * len(weights)) - float(complete.x[-1])) < 1e-7
    assert optimizer.statistics.lp_solves >= 2
    assert optimizer.statistics.separation_checks >= 2
    assert optimizer.statistics.certified_neurons == 1


def test_direct_lp_float_threshold_band_contains_canonical_neuron() -> None:
    for weights in ((100., 2.**-50, -2.**-50),
                    (np.nextafter(100., np.inf), -25., 25.),
                    (100., np.nextafter(0., 1.), -np.nextafter(0., 1.))):
        fixture = Fixture("direct_lp_float", (np.asarray([weights]),), (1, 1, 1), 3, steps=5)
        config, matrices = reference_config(fixture)
        bounds = IFDirectLPOptimizer().fit(weights, (0, 0, 0), (4, 4, 4), threshold=100., terminal=4)
        assert isinstance(bounds.lower, FloatAffineForm) and isinstance(bounds.upper, FloatAffineForm)
        for point in product(range(5), repeat=3):
            layers: list[np.ndarray] = []
            forward(config, matrices, np.asarray(point).reshape(1, 3), layers_firing_time_return=layers)
            assert rational_value(bounds.lower, point) <= int(layers[0][0]) <= rational_value(bounds.upper, point)


def test_lp_cache_preserves_certificates_for_irrelevant_late_inputs() -> None:
    optimizer = IFDirectLPOptimizer()
    first = optimizer.fit((200., -200.), (0, 3), (2, 4), threshold=100., terminal=4)
    calls = optimizer.statistics.lp_solves
    second = optimizer.fit((200., -200.), (0, 4), (2, 4), threshold=100., terminal=4)
    assert first == second and optimizer.statistics.cache_hits == 1
    assert optimizer.statistics.lp_solves == calls
    assert first.lower.coefficients[1] == first.upper.coefficients[1] == 0.


def test_direct_lp_backward_gap_cancels_shared_hidden_dependence() -> None:
    weights = (np.asarray([[200., 200., -200.]]), np.asarray([[200.], [200.]]))
    domain = IFTimeDomain((1, 2, 1), 1, 10)
    certificate = verify_if_affine(weights, domain, 0, relaxation=IFAffineRelaxation.DIRECT_LP)
    assert certificate.proved and certificate.integer_competitor_lower_differences[1] == 0
    hidden_lower = certificate.layers[0].local_bounds[0].lower
    assert isinstance(hidden_lower, FloatAffineForm)
    assert any(abs(a) > .1 for a in hidden_lower.coefficients)
    fixture = Fixture("direct_lp_shared", weights, domain.center, domain.budget, steps=11)
    cfg, matrices = reference_config(fixture)
    for point in admissible_inputs(domain):
        output: list[np.ndarray] = []
        forward(cfg, matrices, np.asarray(point).reshape(1, 3), layers_firing_time_return=output)
        for other, form in enumerate(certificate.competitor_lower_forms):
            assert isinstance(form, FloatAffineForm)
            assert rational_value(form, point) <= int(output[-1][other] - output[-1][0])


def test_direct_lp_branches_match_complete_canonical_domain_and_report_progress() -> None:
    fixture = Fixture("direct_lp_branches", (
        np.asarray([[200., -100., 150.], [-50., 200., -100.]]),
        np.asarray([[200., -50.], [-50., 200.]]),
    ), (1, 2, 1), 2, steps=5)
    cfg, matrices = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, fixture.budget, 4)
    baseline = forward(cfg, matrices, np.asarray(fixture.center).reshape(1, 3))
    robust = all(forward(cfg, matrices, np.asarray(point).reshape(1, 3)) == baseline
                 for point in admissible_inputs(domain))
    expected = LIFVerdict.ROBUST if robust else LIFVerdict.NOT_ROBUST
    for method in IFBranchMethod.for_norm(IFTimeNorm.L1):
        progress: list[IFBranchProgress] = []
        result = verify_if_branch_and_bound(cfg, matrices, domain, method=method, timeout=None,
                                            relaxation=IFAffineRelaxation.DIRECT_LP,
                                            guard_roundoff=True, on_progress=progress.append)
        assert result.verdict is expected and result.error is None
        assert progress and progress[-1].nodes == result.nodes
        if method is IFBranchMethod.CROWN:
            assert result.bc_ibp_calls == 0 and result.bc_ibp_seconds == 0
            assert result.lp_statistics is not None and result.lp_statistics.lp_solves > 0


def test_uncertified_or_expired_lp_never_returns_a_bound() -> None:
    optimizer = IFDirectLPOptimizer(deadline=time.perf_counter() - 1)
    with pytest.raises(IFAffineTimeout):
        optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
    assert optimizer.statistics.certified_neurons == 0
    with pytest.raises(ValueError, match="integer"):
        IFDirectLPOptimizer().fit((200.,), (Fraction(1, 2),), (4,), threshold=100., terminal=4)


def test_separation_unknown_is_an_error_and_never_a_crown_certificate(monkeypatch: pytest.MonkeyPatch) -> None:
    import z3  # type: ignore[import-untyped]
    import snnverify.verification.if_affine as affine

    original = z3.SolverFor

    def resource_limited(logic: str) -> z3.Solver:
        solver = original(logic)
        solver.set(rlimit=1)
        return solver

    # Substitute only the external solver factory. The bound fitter and search
    # execute normally; a genuine solver UNKNOWN must not produce a plane.
    monkeypatch.setattr(affine.z3, "SolverFor", resource_limited)
    fixture = Fixture("lp_unknown", (np.asarray([[200., -200.], [-200., 200.]]),) * 2,
                      (1, 2), 1, steps=5)
    cfg, matrices = reference_config(fixture)
    result = verify_if_branch_and_bound(cfg, matrices, IFTimeDomain(fixture.center, 1, 4),
                                        method=IFBranchMethod.CROWN, timeout=None,
                                        relaxation=IFAffineRelaxation.DIRECT_LP)
    assert result.verdict is LIFVerdict.ERROR and result.error is not None
    assert result.crown_prunes == 0 and result.lp_statistics is not None
    assert result.lp_statistics.certified_neurons == 0


@pytest.mark.parametrize("sample,iteration,number_rows", [(576, 22, 251), (1731, 59, 547)])
def test_interior_point_solves_captured_mnist_simplex_failure(
    sample: int, iteration: int, number_rows: int,
) -> None:
    # Actual first-neuron lower-plane LPs. These fixed problems reproduce
    # HiGHS 1.12 simplex UNKNOWN; do not regenerate them with the fitter.
    with np.load(Path(__file__).parent / f"fixtures/if_lp_s{sample}_iteration{iteration}.npz") as data:
        objective, rows, targets = data["objective"], data["rows"], data["targets"]
    assert rows.shape == (number_rows, 785)
    assert np.all(rows @ np.zeros(785) < targets)
    optimizer = IFDirectLPOptimizer()
    solution = optimizer._solve_master_lp(objective, rows, targets, layer=1, neuron=0,
                                          side=AffineBoundSide.LOWER, iteration=iteration)
    assert abs(solution[-1] - 1.5) < 1e-7
    assert np.max(rows @ solution - targets) < 1e-7
    # Solving a master LP alone cannot certify the complete neuron graph.
    assert optimizer.statistics.certified_neurons == 0


def test_failed_lp_is_observed_and_never_used(monkeypatch: pytest.MonkeyPatch) -> None:
    import snnverify.verification.if_affine as affine
    from scipy.optimize import OptimizeResult  # type: ignore[import-untyped]

    def solver_failure(
        c: np.ndarray, *, A_ub: np.ndarray, b_ub: np.ndarray,
        bounds: list[tuple[None, None]], method: str, options: dict[str, int | float],
    ) -> OptimizeResult:
        return OptimizeResult(success=False, status=4, message="controlled external solver failure")

    # Only the external solver fails. This tests diagnostic capture and refusal
    # to use its result, not the native solver's own numerical implementation.
    monkeypatch.setattr(affine, "linprog", solver_failure)
    failures: list[IFLPFailure] = []
    optimizer = IFDirectLPOptimizer(on_failure=failures.append)
    with pytest.raises(affine.IFAffineLPError, match="controlled external"):
        optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
    assert len(failures) == 1 and failures[0].status == 4
    failure = failures[0]
    feasible = np.zeros_like(failure.objective)
    feasible[-1] = -4
    assert np.all(failure.constraint_matrix @ feasible <= failure.constraint_values)
    assert optimizer.statistics.certified_neurons == 0
