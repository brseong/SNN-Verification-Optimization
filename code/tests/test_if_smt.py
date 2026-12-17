"""SMT-only exact IF optimality and the existing backward-CROWN integration."""
from fractions import Fraction
from itertools import product
import time
import warnings

import numpy as np
import pytest
from scipy.optimize import linprog  # type: ignore[import-untyped]
import z3  # type: ignore[import-untyped]

from snnverify.experiments.audits.if_affine import Fixture, admissible_inputs, reference_config
from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import (
    AffineBoundSide, AffineForm, FloatAffineForm, IFAffineRelaxation,
    IFAffineTimeout, IFDirectLPOptimizer, IFTimeDomain, IFTimeNorm, verify_if_affine,
    _IFIntegerGraph,
)
from snnverify.verification.if_bnb import IFBranchMethod, IFBranchProgress, verify_if_branch_and_bound
from snnverify.verification.if_smt import (
    IFAffineSMTError, IFSMTOptimizer, IFSMTProgress, IFSMTProofKind, IFSMTStage, _to_float,
)
from snnverify.verification.protocol import LIFVerdict


def rational_float_value(form: FloatAffineForm, point: tuple[int, ...]) -> Fraction:
    return Fraction.from_float(form.intercept) + sum(
        (Fraction.from_float(a) * value for a, value in zip(form.coefficients, point)), Fraction(0))


@pytest.mark.parametrize("weights", [
    (200., -200.), (200., -50.), (100.,), (250.,), (150., 150., -150.),
    (-150., 250., -100.), (0., 0., 0.), (50., 50., 100.),
])
def test_smt_optima_and_whole_graph_match_canonical_forward_and_complete_lp(weights: tuple[float, ...]) -> None:
    n = len(weights)
    fixture = Fixture("smt_optimality", (np.asarray([weights]),), (2,) * n, 0, steps=5)
    config, matrices = reference_config(fixture)
    points = tuple(product(range(5), repeat=n))
    targets = []
    for point in points:
        layers: list[np.ndarray] = []
        forward(config, matrices, np.asarray(point).reshape(1, n), layers_firing_time_return=layers)
        targets.append(int(layers[0][0]))
    optimizer = IFSMTOptimizer(deadline=time.perf_counter() + 30)
    certificate = optimizer.fit_certificate(weights, (0,) * n, (4,) * n, threshold=100., terminal=4)
    floating = optimizer.fit(weights, (0,) * n, (4,) * n, threshold=100., terminal=4)
    assert isinstance(floating.lower, FloatAffineForm) and isinstance(floating.upper, FloatAffineForm)
    for point, target in zip(points, targets):
        assert certificate.lower.form.evaluate(point) <= target <= certificate.upper.form.evaluate(point)
        assert rational_float_value(floating.lower, point) <= target <= rational_float_value(floating.upper, point)
    rows = np.column_stack((np.asarray(points, dtype=float) - 2., np.ones(len(points))))
    objective = np.zeros(n + 1)
    objective[-1] = -1.
    for plane, sign in ((certificate.lower, 1), (certificate.upper, -1)):
        # Enumeration is an independent test oracle, not part of SMT synthesis.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            oracle = linprog(objective, A_ub=rows, b_ub=sign * np.asarray(targets),
                             bounds=[(None, None)] * (n + 1), method="highs-ipm", options={"threads": 1})
        assert oracle.success
        assert abs(float(sign * plane.midpoint_value) - oracle.x[-1]) < 1e-7
        assert plane.validity_proved and plane.no_better_plane_proved
    assert optimizer.statistics.solver_checks > 0
    assert optimizer.statistics.certified_neurons == 1 and optimizer.statistics.cache_hits == 1
    if weights == (200., -200.):
        assert certificate.lower.midpoint_value == Fraction(5, 2)
        assert certificate.upper.midpoint_value == 4
        assert certificate.lower.proof_kind is IFSMTProofKind.QUANTIFIER_ELIMINATION


def test_smt_constant_optimality_witness_is_valid_and_averages_to_midpoint() -> None:
    weights = (200., -150., 100., -50., 150., -100.)
    optimizer = IFSMTOptimizer(deadline=time.perf_counter() + 10)
    certificate = optimizer.fit_certificate(weights, (0,) * 6, (4,) * 6, threshold=100., terminal=4)
    fixture = Fixture("smt_midpoint_witness", (np.asarray([weights]),), (2,) * 6, 0, steps=5)
    config, matrices = reference_config(fixture)
    for plane in (certificate.lower, certificate.upper):
        assert plane.proof_kind is IFSMTProofKind.CONSTANT_MIDPOINT
        assert plane.midpoint_witness is not None
        first, second = plane.midpoint_witness
        assert all(a + b == 4 for a, b in zip(first, second))
        for point in (first, second):
            layers: list[np.ndarray] = []
            forward(config, matrices, np.asarray(point).reshape(1, 6), layers_firing_time_return=layers)
            assert int(layers[0][0]) == plane.midpoint_value
    assert certificate.lower.midpoint_value == 1 and certificate.upper.midpoint_value == 4
    assert optimizer.statistics.constant_optima == 2 and optimizer.statistics.qe_calls == 0


def test_paired_voltage_extrema_match_complete_signed_input_enumeration() -> None:
    graph = _IFIntegerGraph((250., -150., 100.), (0, 1, 0), (4, 3, 2), 100., 4, 1)
    points = tuple(product(range(5), range(1, 4), range(3)))
    for instant in range(4):
        values = []
        for point in points:
            reflected = tuple(lo + hi - v for lo, hi, v in zip(graph.lower, graph.upper, point))
            values.append(sum(w * (int(a <= instant) + int(b <= instant))
                              for w, a, b in zip(graph.scaled_weights, point, reflected)))
        assert graph.paired_voltage_range(instant) == (min(values), max(values))


@pytest.mark.parametrize("weights", [
    (100., 2.**-50, -2.**-50), (np.nextafter(100., np.inf), -25., 25.),
])
def test_smt_crossing_band_contains_canonical_float64_forward(weights: tuple[float, ...]) -> None:
    optimizer = IFSMTOptimizer(deadline=time.perf_counter() + 15)
    certificate = optimizer.fit_certificate(weights, (0, 0, 0), (4, 4, 4), threshold=100., terminal=4)
    fixture = Fixture("smt_roundoff", (np.asarray([weights]),), (2, 2, 2), 0, steps=5)
    config, matrices = reference_config(fixture)
    for point in product(range(5), repeat=3):
        layers: list[np.ndarray] = []
        forward(config, matrices, np.asarray(point).reshape(1, 3), layers_firing_time_return=layers)
        assert certificate.lower.form.evaluate(point) <= int(layers[0][0]) <= certificate.upper.form.evaluate(point)


def test_smt_crown_uses_no_external_lp_and_cancels_shared_ancestors(monkeypatch: pytest.MonkeyPatch) -> None:
    import snnverify.verification.if_affine as affine

    def forbid_lp(*args: object, **kwargs: object) -> object:
        raise AssertionError("SMT-only CROWN must never invoke an external LP")

    monkeypatch.setattr(affine, "linprog", forbid_lp)
    weights = (np.asarray([[200., 200., -200.]]), np.asarray([[200.], [200.]]))
    domain = IFTimeDomain((1, 2, 1), 1, 10)
    certificate = verify_if_affine(weights, domain, 0, relaxation=IFAffineRelaxation.DIRECT_SMT,
                                   deadline=time.perf_counter() + 30)
    assert certificate.proved and certificate.integer_competitor_lower_differences[1] == 0
    fixture = Fixture("smt_shared", weights, domain.center, domain.budget, steps=11)
    config, matrices = reference_config(fixture)
    for point in admissible_inputs(domain):
        layers: list[np.ndarray] = []
        forward(config, matrices, np.asarray(point).reshape(1, 3), layers_firing_time_return=layers)
        for index, form in enumerate(certificate.competitor_lower_forms):
            assert isinstance(form, FloatAffineForm)
            assert rational_float_value(form, point) <= int(layers[-1][index] - layers[-1][0])


@pytest.mark.parametrize("side", [AffineBoundSide.LOWER, AffineBoundSide.UPPER])
def test_rational_to_float_conversion_encloses_every_point_of_the_box(side: AffineBoundSide) -> None:
    exact = AffineForm((Fraction(1, 3), Fraction(-1, 7)), Fraction(2, 11))
    floating = _to_float(exact, (0, 1), (4, 5), side)
    for point in product(range(5), range(1, 6)):
        actual, converted = exact.evaluate(point), rational_float_value(floating, point)
        assert converted <= actual if side is AffineBoundSide.LOWER else converted >= actual


def test_smt_unknown_never_certifies_or_enters_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    original = z3.SolverFor

    def limited(logic: str) -> z3.Solver:
        solver = original(logic)
        solver.set(rlimit=1)
        return solver

    monkeypatch.setattr(z3, "SolverFor", limited)
    optimizer = IFSMTOptimizer(deadline=time.perf_counter() + 30)
    with pytest.raises(IFAffineSMTError, match="not proved"):
        optimizer.fit_certificate((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
    assert optimizer.statistics.certified_neurons == 0
    assert optimizer.statistics.cache_hits == 0


def test_smt_deadline_and_optimizer_mismatch_are_rejected() -> None:
    with pytest.raises(IFAffineTimeout):
        IFSMTOptimizer(deadline=time.perf_counter() - 1).fit((200.,), (0,), (4,), threshold=100., terminal=4)
    with pytest.raises(ValueError, match="integer"):
        IFSMTOptimizer().fit((200.,), (Fraction(1, 2),), (4,), threshold=100., terminal=4)
    with pytest.raises(ValueError, match="differ"):
        verify_if_affine((np.asarray([[200.]]),), IFTimeDomain((1,), 1, 4), 0,
                         relaxation=IFAffineRelaxation.DIRECT_SMT, optimizer=IFDirectLPOptimizer())


def test_smt_progress_reports_the_actual_neuron_and_keeps_statistics_snapshots() -> None:
    progress: list[IFSMTProgress] = []
    optimizer = IFSMTOptimizer(deadline=time.perf_counter() + 10, on_progress=progress.append)
    optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4, layer=3, neuron=5)
    assert progress and all(p.layer == 3 and p.neuron == 5 and p.active_inputs == 2 for p in progress)
    assert progress[-1].stage is IFSMTStage.CERTIFIED
    assert progress[0].statistics.solver_checks == 0
    assert optimizer.statistics.solver_checks > 0


def test_smt_cache_reuses_only_equivalent_normalized_late_input_domains() -> None:
    optimizer = IFSMTOptimizer(deadline=time.perf_counter() + 10)
    first = optimizer.fit_certificate((200., -200.), (0, 3), (2, 4), threshold=100., terminal=4)
    checks = optimizer.statistics.solver_checks
    second = optimizer.fit_certificate((200., -200.), (0, 4), (2, 4), threshold=100., terminal=4)
    assert first == second and optimizer.statistics.cache_hits == 1
    assert optimizer.statistics.solver_checks == checks
    for point in product(range(3), range(3, 5)):
        assert first.lower.form.evaluate(point) <= point[0] + 1 <= first.upper.form.evaluate(point)


@pytest.mark.parametrize("norm", [IFTimeNorm.L1, IFTimeNorm.LINF])
def test_smt_branch_search_matches_exhaustive_canonical_forward(norm: IFTimeNorm) -> None:
    fixture = Fixture("smt_branch", (
        np.asarray([[200., -200.], [-200., 200.]]), np.asarray([[200., 0.], [0., 200.]]),
    ), (1, 2), 1, steps=5)
    config, matrices = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, fixture.budget, 4, norm=norm)
    prediction = forward(config, matrices, np.asarray(fixture.center).reshape(1, 2))
    robust = all(forward(config, matrices, np.asarray(point).reshape(1, 2)) == prediction
                 for point in admissible_inputs(domain))
    progress: list[IFBranchProgress] = []
    result = verify_if_branch_and_bound(config, matrices, domain, method=IFBranchMethod.CROWN,
                                        timeout=30., relaxation=IFAffineRelaxation.DIRECT_SMT,
                                        on_progress=progress.append)
    assert result.verdict is (LIFVerdict.ROBUST if robust else LIFVerdict.NOT_ROBUST)
    assert result.smt_statistics is not None and result.smt_statistics.certified_neurons > 0
    assert result.lp_statistics is None and result.bc_ibp_calls == 0
    assert result.smt_last_progress is not None and any(p.smt is not None for p in progress)
