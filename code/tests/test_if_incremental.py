"""Incremental bounds stay valid at every budget, including interrupted work."""
from fractions import Fraction
from itertools import product
import time
from typing import Callable

import numpy as np
import pytest

pytest.importorskip("gurobipy")
import gurobipy as gp

from snnverify.experiments.audits.if_affine import Fixture, admissible_inputs, reference_config
from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import (
    AffineBoundSide, AffineForm, FloatAffineForm, IFAffineRelaxation, IFTimeDomain, IFTimeNorm, fit_if_neuron_affine, verify_if_affine,
)
from snnverify.verification.if_bnb import IFBranchMethod, verify_if_branch_and_bound
from snnverify.verification.if_incremental import IFIncrementalOptimizer, IFIncrementalVerifier, find_if_midpoint_minimum
from snnverify.verification.protocol import LIFVerdict


def exact_value(form: FloatAffineForm, point: tuple[int, ...]) -> Fraction:
    return Fraction.from_float(form.intercept) + sum(
        (Fraction.from_float(a) * x for a, x in zip(form.coefficients, point)), Fraction(0))


@pytest.mark.parametrize("weights,lower,upper", [
    ((200., -200.), (0, 0), (4, 4)),
    ((200., -200.), (0, 2), (1, 4)),
    ((200., -200.), (2, 2), (2, 2)),
    ((150., 150., -150.), (0, 0, 0), (4, 4, 4)),
    ((-150., 250., -100.), (0, 0, 0), (4, 4, 4)),
    ((50., 50., 100.), (0, 0, 0), (4, 4, 4)),
    ((100.,), (0,), (4,)),
    ((0., 0.), (0, 0), (4, 4)),
    ((200., -200.), (3, 0), (4, 4)),
    ((100., 2.**-50, -2.**-50), (0, 0, 0), (4, 4, 4)),
    ((np.nextafter(100., np.inf), -25., 25.), (0, 0, 0), (4, 4, 4)),
])
def test_every_budget_encloses_canonical_signed_forward(
    weights: tuple[float, ...], lower: tuple[int, ...], upper: tuple[int, ...],
) -> None:
    fixture = Fixture("incremental", (np.asarray([weights]),), lower, 0, steps=5)
    cfg, matrices = reference_config(fixture)
    points = tuple(product(*(range(lo, hi + 1) for lo, hi in zip(lower, upper))))
    targets = []
    for point in points:
        layers: list[np.ndarray] = []
        forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers)
        targets.append(int(layers[0][0]))
    optimizer = IFIncrementalOptimizer()
    previous_lower, previous_upper = -float('inf'), float('inf')
    midpoint = tuple(Fraction(lo + hi, 2) for lo, hi in zip(lower, upper))
    try:
        for budget in (0, 1, 2, 4):
            optimizer.rounds = budget
            result = optimizer.fit(weights, lower, upper, threshold=100., terminal=4)
            assert isinstance(result.lower, FloatAffineForm) and isinstance(result.upper, FloatAffineForm)
            for point, target in zip(points, targets):
                assert exact_value(result.lower, point) <= target <= exact_value(result.upper, point)
            lo, hi = result.lower.evaluate(midpoint), result.upper.evaluate(midpoint)
            assert lo >= previous_lower - 1e-12 and hi <= previous_upper + 1e-12
            previous_lower, previous_upper = lo, hi
        assert optimizer.statistics.separation_checks == 0
    finally:
        optimizer.close()


def test_reference_optimum_is_reached_with_persistent_lp_and_no_smt() -> None:
    optimizer = IFIncrementalOptimizer()
    try:
        initial = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
        assert initial.lower.evaluate((2, 2)) == 1
        assert optimizer.statistics.lp_solves == 0
        optimizer.rounds = 2
        improved = fit_if_neuron_affine((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4,
                                        relaxation=IFAffineRelaxation.INCREMENTAL, optimizer=optimizer)
        assert improved.lower.evaluate((2, 2)) == pytest.approx(2.5, abs=1e-10)
        assert improved.upper.evaluate((2, 2)) == 4
        assert optimizer.statistics.added_constraints > 0
        calls = optimizer.statistics.lp_solves
        same = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
        assert same == improved and optimizer.statistics.lp_solves == calls
        assert optimizer.statistics.separation_checks == 0
    finally:
        optimizer.close()


@pytest.mark.parametrize('norm', tuple(IFTimeNorm))
def test_refinement_input_is_a_true_linear_extremum(norm: IFTimeNorm) -> None:
    domain = IFTimeDomain((1, 2, 1), 2, 4, fixed_prefix=(2,), norm=norm)
    form = AffineForm((Fraction(2, 3), Fraction(-4), Fraction(1, 2)), Fraction(1))
    points = admissible_inputs(domain)
    for side in AffineBoundSide:
        point = domain.extremal_point(form, side)
        assert domain.contains(point)
        values = [form.evaluate(p) for p in points]
        assert form.evaluate(point) == (min(values) if side is AffineBoundSide.LOWER else max(values))
    for first, second in product(range(3), repeat=2):
        assert domain.minimum_time_gap(first, second) == min(p[first] - p[second] for p in points)


def test_new_reference_produces_a_valid_support_without_rebuilding_the_model() -> None:
    optimizer = IFIncrementalOptimizer(rounds=2)
    try:
        midpoint = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
        models = optimizer.size.models
        optimizer.rounds = 4
        selected = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4, reference=(4, 0))
        assert optimizer.size.models == models
        assert selected.lower.evaluate((4, 0)) >= midpoint.lower.evaluate((4, 0)) - 1e-10
        for point in product(range(5), repeat=2):
            target = min(point[0] + 1, 4) if point[0] < point[1] else 4
            assert exact_value(selected.lower, point) <= target <= exact_value(selected.upper, point)
    finally:
        optimizer.close()


def test_midpoint_pair_proves_the_local_optimum_when_it_exists() -> None:
    weights = (200., 200., -200.)
    witness = find_if_midpoint_minimum(weights, (0, 0, 0), (4, 4, 4))
    assert witness is not None and witness.firing_time == 1
    assert tuple(a + b for a, b in zip(witness.first, witness.second)) == (4, 4, 4)
    fixture = Fixture('midpoint_pair', (np.asarray([weights]),), (2, 2, 2), 0, steps=5)
    cfg, matrices = reference_config(fixture)
    for point in (witness.first, witness.second):
        layers: list[np.ndarray] = []
        forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers)
        assert int(layers[0][0]) == witness.firing_time
    assert find_if_midpoint_minimum((200., -200.), (0, 0), (4, 4)) is None


@pytest.mark.parametrize('fixture_index', (10, 25))
def test_lifted_input_budget_and_guaranteed_time_gaps(fixture_index: int) -> None:
    from snnverify.experiments.audits.if_affine import fixtures
    fixture = fixtures(24, 42)[fixture_index]
    cfg, matrices = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, fixture.budget, fixture.steps - 1)
    prediction = forward(cfg, matrices, np.asarray(domain.center).reshape(1, -1))
    verifier = IFIncrementalVerifier(fixture.weights, domain, prediction)
    try:
        assert not verifier.refine(0).certificate.proved
        for budget in (1, 2, 4, 8):
            result = verifier.refine(budget)
            assert result.error is None
            for point in admissible_inputs(domain):
                outputs: list[np.ndarray] = []
                assert forward(cfg, matrices, np.asarray(point).reshape(1, -1),
                               layers_firing_time_return=outputs) == prediction
                for other, form in enumerate(result.certificate.competitor_lower_forms):
                    assert isinstance(form, FloatAffineForm)
                    assert exact_value(form, point) <= int(outputs[-1][other] - outputs[-1][prediction])
        assert result.certificate.proved
    finally:
        verifier.close()


def test_domain_conditioned_planes_do_not_escape_their_context() -> None:
    domain = IFTimeDomain((2, 2), 0, 4)
    optimizer = IFIncrementalOptimizer(rounds=4, input_domain=domain)
    try:
        local = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4, layer=1)
        assert local.lower.evaluate((2, 2)) >= 4 - 1e-9
        # Identical weights and box at another layer must not reuse a plane
        # whose proof assumed the root perturbation budget.
        generic = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4, layer=2)
        assert isinstance(generic.lower, FloatAffineForm)
        assert exact_value(generic.lower, (0, 4)) <= 1
        with pytest.raises(ValueError, match='input domain'):
            verify_if_affine((np.asarray([[200., -200.]]),), IFTimeDomain((2, 2), 1, 4), 0,
                             relaxation=IFAffineRelaxation.INCREMENTAL, optimizer=optimizer)
    finally:
        optimizer.close()


def test_final_margin_selection_improves_over_local_plane_choice() -> None:
    from snnverify.experiments.audits.if_affine import fixtures
    fixture = fixtures(24, 42)[10]
    domain = IFTimeDomain(fixture.center, fixture.budget, fixture.steps - 1)
    certificates = []
    for trials in (0, 128):
        verifier = IFIncrementalVerifier(fixture.weights, domain, 1, max_plane_trials=trials)
        try:
            for budget in (0, 1, 2, 4, 8):
                result = verifier.refine(budget)
            certificates.append(result.certificate)
            assert (result.plane_selection_trials > 0) == bool(trials)
        finally:
            verifier.close()
    assert not certificates[0].proved and certificates[1].proved
    assert certificates[1].competitor_lower_differences[0] > certificates[0].competitor_lower_differences[0]


def test_expired_refinement_returns_an_existing_valid_plane() -> None:
    optimizer = IFIncrementalOptimizer(rounds=8, deadline=time.perf_counter() - 1)
    result = optimizer.fit((200., -200.), (0, 0), (4, 4), threshold=100., terminal=4)
    assert result.lower.evaluate((2, 2)) == 1 and result.upper.evaluate((2, 2)) == 4
    assert optimizer.expired and optimizer.statistics.lp_solves == 0
    optimizer.close()


@pytest.mark.parametrize("norm", tuple(IFTimeNorm))
def test_deep_crown_margins_remain_valid_and_never_regress(norm: IFTimeNorm) -> None:
    weights = (
        np.asarray([[200., -200.], [150., 150.], [-100., 200.]]),
        np.asarray([[200., -50., 100.], [-50., 200., -100.]]),
        np.asarray([[200., -50.], [-50., 200.]]),
    )
    domain = IFTimeDomain((1, 2), 1, 4, norm=norm)
    fixture = Fixture("incremental_deep", weights, domain.center, 1, steps=5)
    cfg, matrices = reference_config(fixture)
    prediction = forward(cfg, matrices, np.asarray(domain.center).reshape(1, -1))
    verifier = IFIncrementalVerifier(weights, domain, prediction)
    try:
        last = (-float('inf'),) * 2
        for budget in (0, 1, 2, 4):
            result = verifier.refine(budget)
            certificate = result.certificate
            assert all(new >= old for new, old in zip(certificate.competitor_lower_differences, last))
            last = certificate.competitor_lower_differences
            for point in admissible_inputs(domain):
                layers: list[np.ndarray] = []
                forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers)
                output = layers[-1]
                for other, form in enumerate(certificate.competitor_lower_forms):
                    assert isinstance(form, FloatAffineForm)
                    assert exact_value(form, point) <= int(output[other] - output[prediction])
        interrupted = verifier.refine(8, timeout=1e-12)
        assert interrupted.expired
        assert interrupted.certificate.competitor_lower_differences == last
    finally:
        verifier.close()


def test_crown_shared_ancestor_cancellation_and_search_integration() -> None:
    weights = (np.asarray([[200., 200., -200.]]), np.asarray([[200.], [200.]]))
    domain = IFTimeDomain((1, 2, 1), 1, 6)
    verifier = IFIncrementalVerifier(weights, domain, 0)
    try:
        certificate = verifier.refine(2).certificate
        assert certificate.proved and certificate.integer_competitor_lower_differences[1] == 0
    finally:
        verifier.close()
    fixture = Fixture("incremental_search", weights, domain.center, 1, steps=7)
    cfg, matrices = reference_config(fixture)
    optimizer = IFIncrementalOptimizer(rounds=2)
    try:
        result = verify_if_branch_and_bound(cfg, matrices, domain, method=IFBranchMethod.CROWN,
                                            relaxation=IFAffineRelaxation.INCREMENTAL, optimizer=optimizer)
        assert result.verdict is LIFVerdict.ROBUST and result.error is None
        assert result.bc_ibp_calls == 0 and result.crown_prunes > 0
    finally:
        optimizer.close()


def test_external_solver_failure_preserves_the_incumbent(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = (np.asarray([[200., -200.], [200., 0.]]), np.asarray([[200., 0.], [0., 200.]]))
    verifier = IFIncrementalVerifier(weights, IFTimeDomain((1, 2), 1, 4), 0)

    def fail(model: gp.Model, callback: Callable[[gp.Model, int], None] | None = None) -> None:
        raise gp.GurobiError(10001, "controlled external solver failure")

    try:
        incumbent = verifier.refine(0).certificate
        # Substitute only the external LP solver; do not replace bound generation.
        monkeypatch.setattr(gp.Model, "optimize", fail)
        result = verifier.refine(1)
        assert result.error is not None and 'controlled external solver failure' in result.error
        assert result.certificate == incumbent and not result.expired
    finally:
        verifier.close()


def test_supplied_layer_intervals_keep_margins_valid() -> None:
    from snnverify.verification.if_affine import IFLayerTimeInterval
    weights = (
        np.asarray([[200., -200.], [150., 150.], [-100., 200.]]),
        np.asarray([[200., -50., 100.], [-50., 200., -100.]]),
        np.asarray([[200., -50.], [-50., 200.]]),
    )
    domain = IFTimeDomain((1, 2), 1, 4)
    cfg, matrices = reference_config(Fixture("incremental_intervals", weights, domain.center, 1, steps=5))
    prediction = forward(cfg, matrices, np.asarray(domain.center).reshape(1, -1))
    executions = []
    for point in admissible_inputs(domain):
        layers: list[np.ndarray] = []
        forward(cfg, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=layers)
        executions.append((point, [np.asarray(layer).ravel().astype(int) for layer in layers]))
    # Exact enumerated ranges stand in for any valid external enclosure.
    intervals = tuple(IFLayerTimeInterval(
        tuple(int(v) for v in np.min([layers[k] for _, layers in executions], axis=0)),
        tuple(int(v) for v in np.max([layers[k] for _, layers in executions], axis=0))) for k in range(3))
    verifier = IFIncrementalVerifier(weights, domain, prediction, layer_intervals=intervals)
    try:
        last = (-float('inf'),) * 2
        for budget in (0, 1, 2, 4):
            certificate = verifier.refine(budget).certificate
            assert all(new >= old for new, old in zip(certificate.competitor_lower_differences, last))
            last = certificate.competitor_lower_differences
            for point, layers in executions:
                for other, form in enumerate(certificate.competitor_lower_forms):
                    assert isinstance(form, FloatAffineForm)
                    assert exact_value(form, point) <= int(layers[-1][other] - layers[-1][prediction])
    finally:
        verifier.close()
