"""Check affine IF certificates against the existing cumulative-IF forward."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from snnverify.experiments.audits.if_affine import (
    Fixture, FixtureFamily, deep_fixtures, evaluate_fixture, fixtures, reference_config,
)
from snnverify.verification.if_affine import (
    AffineBoundSide, AffineForm, IFNeuronAffineBounds, IFAffineRelaxation, IFAffineTimeout, IFLayerTimeInterval, IFTimeDomain, backward_if_affine,
    fit_if_neuron_affine, ordered_partitions, verify_if_affine,
)
from snnverify.verification.if_bnb import IFBranchMethod, verify_if_branch_and_bound
from snnverify.verification.protocol import LIFVerdict


def test_signed_neuron_contains_continuous_grid_and_ties() -> None:
    bounds = fit_if_neuron_affine((2., -2.), (0, 0), (1, 1),
                                 threshold=1., terminal=2, delay=0)
    for a, b in product(range(21), repeat=2):
        point = (Fraction(a, 20), Fraction(b, 20))
        actual = point[0] if point[0] < point[1] else Fraction(2)
        assert bounds.lower.evaluate(point) <= actual <= bounds.upper.evaluate(point)


def test_stable_order_and_strict_threshold_are_exact() -> None:
    bounds = fit_if_neuron_affine((2., -2.), (0, 2), (1, 3),
                                 threshold=1., terminal=5, delay=1)
    assert bounds.lower == bounds.upper == AffineForm((Fraction(1), Fraction(0)), Fraction(1))
    silent = fit_if_neuron_affine((100.,), (0,), (4,), terminal=5)
    assert silent.lower == silent.upper == AffineForm((Fraction(0),), Fraction(5))


def test_terminal_clamp_and_zero_width_tied_inputs() -> None:
    bound = fit_if_neuron_affine((200., -25.), (3, 0), (5, 5), terminal=5)
    for a, b in product(range(13), repeat=2):
        point = (Fraction(3) + Fraction(a, 6), Fraction(5*b, 12))
        actual = min(point[0] + 1, Fraction(5))
        assert bound.lower.evaluate(point) <= actual <= bound.upper.evaluate(point)
    tied = fit_if_neuron_affine((200., -200.), (2, 2), (2, 2), terminal=5)
    assert tied.lower.evaluate((2, 2)) == tied.upper.evaluate((2, 2)) == 5


def test_linear_support_matches_full_integer_domain() -> None:
    domain = IFTimeDomain((1, 2, 3), 2, 4)
    points = [point for point in product(range(5), repeat=3)
              if sum(abs(a-b) for a,b in zip(point, domain.center)) <= domain.budget]
    for coefficients in ((2, -3, 1), (-1, 0, 5), (0, 0, 0)):
        form = AffineForm(tuple(Fraction(value, 3) for value in coefficients), Fraction(1, 7))
        values = [form.evaluate(point) for point in points]
        assert domain.minimum(form) == min(values)
        assert domain.maximum(form) == max(values)


def test_fixed_prefix_spends_budget_and_linear_support_is_exact() -> None:
    parent = IFTimeDomain((1, 2, 3), 2, 4)
    all_points = [point for point in product(range(5), repeat=3)
                  if sum(abs(a - b) for a, b in zip(point, parent.center)) <= parent.budget]
    forms = [AffineForm(tuple(Fraction(value, 3) for value in coefficients), Fraction(1, 7))
             for coefficients in ((2, -3, 1), (-1, 0, 5), (0, 0, 0))]
    for depth in range(4):
        prefixes = {point[:depth] for point in all_points}
        for prefix in prefixes:
            domain = IFTimeDomain(parent.center, parent.budget, parent.terminal, prefix)
            points = [point for point in all_points if point[:depth] == prefix]
            assert domain.remaining_budget == parent.budget - sum(abs(a - b) for a, b in zip(prefix, parent.center))
            for form in forms:
                assert domain.minimum(form) == min(form.evaluate(point) for point in points)
                assert domain.maximum(form) == max(form.evaluate(point) for point in points)
    with pytest.raises(ValueError, match="exceeds"):
        IFTimeDomain(parent.center, 0, parent.terminal, (0,))


@pytest.mark.parametrize("fixture_index", (0, 2, 6, 7, 8, 9))
def test_every_branch_certificate_matches_exhaustive_oracle(fixture_index: int) -> None:
    fixture = fixtures(5, 42)[fixture_index]
    row = evaluate_fixture(fixture, branch_and_bound=True)
    results = row["branch_and_bound"]
    assert isinstance(results, list) and len(results) == 2
    for result in results:
        assert result["verdict"] is (LIFVerdict.ROBUST if row["oracle_robust"] else LIFVerdict.NOT_ROBUST)
        assert result["bc_ibp_calls"] == result["nodes"]
        assert len(result["node_checks"]) == result["nodes"]
        if result["method"] is IFBranchMethod.BC_IBP_CROWN:
            assert result["crown_calls"] == sum(not node["bc_ibp_proved"] for node in result["node_checks"])


def test_crown_prunes_child_domains_after_root_failure() -> None:
    fixture = next(case for case in deep_fixtures((1, 3, 7, 15), 1, (1, 2), 3, 42)
                   if case.name == "random_signed_m00_h3_d2")
    row = evaluate_fixture(fixture, branch_and_bound=True)
    results = row["branch_and_bound"]
    assert isinstance(results, list)
    baseline, combined = results
    assert not row["affine_proved"] and not row["ibp_proved"]
    assert combined["crown_nonroot_prunes"] > 0
    assert combined["nodes"] < baseline["nodes"]
    assert combined["verdict"] is baseline["verdict"] is LIFVerdict.ROBUST


def test_branching_replays_adversary_and_timeout_is_not_a_proof() -> None:
    copy = np.asarray([[200., -25.], [-25., 200.]])
    fixture = Fixture("branch_adversarial_order_change", (copy, copy), (1, 2), 2)
    row = evaluate_fixture(fixture, branch_and_bound=True)
    assert not row["oracle_robust"]
    results = row["branch_and_bound"]
    assert isinstance(results, list)
    for result in results:
        assert result["verdict"] is LIFVerdict.NOT_ROBUST
        assert result["witness"] is not None and result["witness_prediction"] != row["prediction"]
    config, weights = reference_config(fixture)
    timed_out = verify_if_branch_and_bound(config, weights, IFTimeDomain(fixture.center, 2, 5), timeout=1e-12)
    assert timed_out.verdict is LIFVerdict.TIMEOUT


def test_joint_time_dependence_certifies_when_ibp_is_unknown() -> None:
    row = evaluate_fixture(fixtures(0, 42)[0])
    assert row["oracle_robust"]
    assert row["affine_proved"]
    assert not row["ibp_proved"]


def test_adversary_is_not_certified_and_deep_networks_enclose() -> None:
    row = evaluate_fixture(fixtures(0, 42)[1])
    assert not row["oracle_robust"] and not row["affine_proved"]
    assert row["witness"] is not None
    for fixture in fixtures(10, 123)[2:]:
        checked = evaluate_fixture(fixture)
        assert not checked["affine_false_robust"]
    deep = Fixture("deep_deterministic", (np.asarray([[200., -25.], [-25., 200.]]),) * 3,
                   (1, 2), 0)
    assert evaluate_fixture(deep)["affine_proved"]


def test_order_partitions_include_all_ties_once() -> None:
    assert [len(ordered_partitions(size)) for size in (1, 2, 3, 4)] == [1, 3, 13, 75]
    assert len(set(ordered_partitions(4))) == 75


def test_four_input_signed_layer_contains_complete_budget_domain() -> None:
    fixture = Fixture("four_input_signed", (
        np.asarray([[200., -100., 150., -50.], [-50., 200., -100., 150.]]),
    ), (1, 2, 1, 3), 2)
    result = evaluate_fixture(fixture)
    assert not result["affine_false_robust"]
    assert int(str(result["containment_checks"])) > 0


def test_deep_models_share_prefixes_and_avoid_terminal_saturation() -> None:
    cases = deep_fixtures((1, 3), 1, (1,), 3, 7)
    assert len(cases) == 6
    for family in (FixtureFamily.RANDOM_SIGNED, FixtureFamily.ACTIVE_SIGNED):
        shallow, deep = [fixture for fixture in cases if fixture.family is family]
        assert shallow.steps == deep.steps
        assert shallow.center == deep.center and shallow.budget == deep.budget
        np.testing.assert_array_equal(shallow.weights[0], deep.weights[0])
        np.testing.assert_array_equal(shallow.weights[-1], deep.weights[-1])
        if family is FixtureFamily.ACTIVE_SIGNED:
            for fixture in (shallow, deep):
                assert all(np.all(matrix.sum(axis=1) > 100) for matrix in fixture.weights)
                result = evaluate_fixture(fixture)
                assert not result["baseline_all_terminal"]
                layers = result["layers"]
                assert isinstance(layers, list)
                for layer in layers:
                    assert layer["baseline_terminal_neurons"] == 0
                    assert layer["bounded_mean_time_width"] >= layer["exact_mean_time_width"]
                    assert min(layer["minimum_time"]) >= min(layer["layer"], fixture.steps - 1)
    for fixture in cases:
        if fixture.family is FixtureFamily.CONTROLLED:
            result = evaluate_fixture(fixture)
            assert result["oracle_robust"] and result["affine_proved"] and result["ibp_proved"]
            assert not result["baseline_all_terminal"] and not result["baseline_output_tie"]


@pytest.mark.parametrize("hidden_depth", (1, 3, 7, 15))
def test_backward_margin_cancels_shared_nonlinear_hidden_neuron(hidden_depth: int) -> None:
    # Both outputs copy the same genuinely nonlinear signed IF hidden node.
    # Its two relaxations differ, but its coefficient in the output gap is zero.
    weights = (np.asarray([[200., 200., -200.]]),) + (np.asarray([[200.]]),) * (hidden_depth - 1) + (
        np.asarray([[200.], [200.]]),
    )
    domain = IFTimeDomain((1, 2, 1), 1, 25)
    certificate = verify_if_affine(weights, domain, prediction=0)
    hidden = certificate.layers[0].local_bounds[0]
    assert hidden.lower != hidden.upper
    assert certificate.competitor_lower_forms[1] == AffineForm((Fraction(0),) * 3)
    assert certificate.competitor_lower_differences[1] == 0
    assert certificate.proved
    separate_output_gap = certificate.layers[-1].lower[1] - certificate.layers[-1].upper[0]
    assert domain.minimum(separate_output_gap) < 0
    checked = evaluate_fixture(Fixture("shared_nonlinear_cancellation", weights, domain.center, 1, steps=26))
    assert checked["oracle_robust"] and checked["affine_proved"]
    assert checked["margin_containment_checks"] == 14


def test_backward_specification_respects_signs_and_bound_side() -> None:
    local = (
        fit_if_neuron_affine((200., -200.), (0, 0), (3, 3), terminal=5),
        fit_if_neuron_affine((-200., 200.), (0, 0), (3, 3), terminal=5),
    )
    specification = AffineForm((Fraction(2), Fraction(-3)), Fraction(7))
    lower = backward_if_affine((local,), specification, side=AffineBoundSide.LOWER)
    upper = backward_if_affine((local,), specification, side=AffineBoundSide.UPPER)
    for a, b in product(range(4), repeat=2):
        first = a + 1 if a < b else 5
        second = b + 1 if b < a else 5
        actual = 2 * first - 3 * second + 7
        assert lower.evaluate((a, b)) <= actual <= upper.evaluate((a, b))


def test_time_grid_signed_five_input_bounds_match_all_integer_executions() -> None:
    from snnverify.models.if_numpy import forward

    for weights in ((200., -200., 150., -50., 100.), (100., 0., 0., 0., 0.),
                    (-150., 250., -100., 150., 50.), (100., 2.**-50, -2.**-50, 25., -25.)):
        fixture = Fixture("five_input_grid", (np.asarray([weights]),), (1,) * 5, 5, steps=5)
        config, matrices = reference_config(fixture)
        bound = fit_if_neuron_affine(weights, (0,) * 5, (2,) * 5, terminal=4,
                                     relaxation=IFAffineRelaxation.TIME_GRID)
        for point in product(range(3), repeat=5):
            actual: list[np.ndarray] = []
            forward(config, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=actual)
            assert bound.lower.evaluate(point) <= int(actual[0][0]) <= bound.upper.evaluate(point)
    with pytest.raises(ValueError, match="integer"):
        fit_if_neuron_affine((200.,) * 5, (Fraction(1, 2),) * 5, (2,) * 5,
                             relaxation=IFAffineRelaxation.TIME_GRID)


def test_time_grid_crown_with_bc_intervals_preserves_branch_contract() -> None:
    from snnverify.experiments.audits.if_affine import admissible_inputs
    from snnverify.models.if_numpy import forward
    from snnverify.verification.if_bounds import ibp_prove_robust_multilayer, if_voltage_roundoff_bounds

    fixture = Fixture("five_input_network", (
        np.asarray([[200., -100., 150., -50., 50.], [-50., 200., -100., 150., 50.]]),
        np.asarray([[200., -50.], [-50., 200.]]),
    ), (1, 2, 1, 2, 1), 1)
    config, weights = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, 1, 5)
    baseline = forward(config, weights, np.asarray(fixture.center).reshape(1, -1))
    minima: list[np.ndarray] = []
    maxima: list[np.ndarray] = []
    voltage_errors = if_voltage_roundoff_bounds(weights, 6)
    for negative in range(2):
        trace: list[tuple[np.ndarray, np.ndarray]] = []
        ibp_prove_robust_multilayer(np.asarray(fixture.center).reshape(1, -1),
                                  np.asarray([(0, i) for i in range(5)]), negative, 1-negative,
                                  weights, 6, 100., baseline, 2, layer_bounds_return=trace,
                                  voltage_errors=voltage_errors)
        if not minima:
            minima, maxima = [lo for lo, _ in trace], [hi for _, hi in trace]
        else:
            minima = [np.minimum(old, lo) for old, (lo, _) in zip(minima, trace)]
            maxima = [np.maximum(old, hi) for old, (_, hi) in zip(maxima, trace)]
    intervals = tuple(IFLayerTimeInterval(tuple(map(int, lo)), tuple(map(int, hi)))
                      for lo, hi in zip(minima, maxima))
    certificate = verify_if_affine(fixture.weights, domain, baseline,
                                   relaxation=IFAffineRelaxation.TIME_GRID, layer_intervals=intervals)
    robust = True
    for point in admissible_inputs(domain):
        actual: list[np.ndarray] = []
        prediction = forward(config, weights, np.asarray(point).reshape(1, -1), layers_firing_time_return=actual)
        robust &= prediction == baseline
        for competitor, form in enumerate(certificate.competitor_lower_forms):
            assert form.evaluate(point) <= int(actual[-1][competitor])-int(actual[-1][baseline])
    result = verify_if_branch_and_bound(config, weights, domain, relaxation=IFAffineRelaxation.TIME_GRID,
                                        record_nodes=True, guard_roundoff=True)
    assert result.verdict is (LIFVerdict.ROBUST if robust else LIFVerdict.NOT_ROBUST)
    assert result.crown_calls == sum(not node.bc_ibp_proved for node in result.node_checks)
    pure = verify_if_branch_and_bound(config, weights, domain, method=IFBranchMethod.CROWN,
                                      relaxation=IFAffineRelaxation.TIME_GRID, record_nodes=True,
                                      guard_roundoff=True)
    assert pure.verdict is (LIFVerdict.ROBUST if robust else LIFVerdict.NOT_ROBUST)
    assert pure.bc_ibp_calls == pure.bc_ibp_split_calls == pure.bc_ibp_prunes == 0
    assert pure.bc_ibp_seconds == 0
    assert pure.crown_calls == pure.nodes == len(pure.node_checks)
    for node in pure.node_checks:
        assert not node.bc_ibp_proved and node.crown_lower_forms is not None
        for point in admissible_inputs(domain):
            if point[:len(node.fixed_prefix)] != node.fixed_prefix:
                continue
            actual = []
            forward(config, weights, np.asarray(point).reshape(1, -1), layers_firing_time_return=actual)
            for competitor, form in enumerate(node.crown_lower_forms):
                assert form.evaluate(point) <= int(actual[-1][competitor])-int(actual[-1][baseline])


def test_crown_internal_deadline_never_returns_a_certificate() -> None:
    weights = (np.asarray([[200., -25.], [-25., 200.]]),) * 2
    with pytest.raises(IFAffineTimeout):
        verify_if_affine(weights, IFTimeDomain((1, 2), 1, 5), 0, deadline=0.)


def test_float64_batched_backward_encloses_exact_rational_composition() -> None:
    from snnverify.verification.if_affine import _FloatLayer, _FloatPlanes, _backward_float

    rng = np.random.default_rng(4107)
    for repetition in range(12):
        local = []
        exact_local = []
        for incoming, outgoing in ((4, 7), (7, 5), (5, 3)):
            coefficients = rng.normal(size=(outgoing, incoming)) * 10.**rng.integers(-5, 6)
            intercepts = rng.normal(size=outgoing)
            plane = _FloatPlanes(coefficients, intercepts)
            local.append(_FloatLayer(plane, plane, np.full(incoming, 5.)))
            exact_local.append(tuple(
                IFNeuronAffineBounds(AffineForm(tuple(map(Fraction.from_float, row)), Fraction.from_float(float(b))),
                                     AffineForm(tuple(map(Fraction.from_float, row)), Fraction.from_float(float(b))), 0, 0)
                for row, b in zip(coefficients, intercepts)))
        specifications = rng.normal(size=(6, 3))
        if repetition == 0:
            # All successor contributions cancel at the same shared node.
            local[-1].lower.coefficients[1] = local[-1].lower.coefficients[0]
            specifications[0] = (1, -1, 0)
            # Recreate the reference from the changed, shared matrix.
            exact_local[-1] = tuple(
                IFNeuronAffineBounds(AffineForm(tuple(map(Fraction.from_float, row)), Fraction.from_float(float(b))),
                                     AffineForm(tuple(map(Fraction.from_float, row)), Fraction.from_float(float(b))), 0, 0)
                for row, b in zip(local[-1].lower.coefficients, local[-1].lower.intercepts))
        lows = _backward_float(local, specifications, AffineBoundSide.LOWER, None).forms()
        highs = _backward_float(local, specifications, AffineBoundSide.UPPER, None).forms()
        for specification, low, high in zip(specifications, lows, highs):
            exact = backward_if_affine(exact_local, AffineForm(tuple(map(Fraction.from_float, specification))))
            for point in product((0, 2, 5), repeat=4):
                # Interpret stored binary64 coefficients exactly, avoiding a
                # tolerance or a second floating evaluation in this assertion.
                lower = Fraction.from_float(low.intercept) + sum(
                    Fraction.from_float(a) * x for a, x in zip(low.coefficients, point))
                upper = Fraction.from_float(high.intercept) + sum(
                    Fraction.from_float(a) * x for a, x in zip(high.coefficients, point))
                assert lower <= exact.evaluate(point) <= upper


def test_float64_time_grid_random_signed_threshold_and_subnormal_cases() -> None:
    from snnverify.models.if_numpy import forward
    from snnverify.verification.if_affine import FloatAffineForm

    rng = np.random.default_rng(917)
    weight_sets = [tuple(rng.uniform(-250, 250, size=3)) for _ in range(24)]
    weight_sets += [(100., np.nextafter(0., 1.), -np.nextafter(0., 1.)),
                    (np.nextafter(100., np.inf), -100., 100.),
                    (100., 2.**-45, -2.**-45), (2.**50, -2.**50, 101.)]
    for weights in weight_sets:
        fixture = Fixture("float64_signed", (np.asarray([weights]),), (1, 1, 1), 3, steps=5)
        config, matrices = reference_config(fixture)
        bounds = fit_if_neuron_affine(weights, (0, 0, 0), (4, 4, 4), terminal=4,
                                     relaxation=IFAffineRelaxation.TIME_GRID)
        assert isinstance(bounds.lower, FloatAffineForm) and isinstance(bounds.upper, FloatAffineForm)
        for point in product(range(5), repeat=3):
            times: list[np.ndarray] = []
            forward(config, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=times)
            lower = Fraction.from_float(bounds.lower.intercept) + sum(
                Fraction.from_float(a) * x for a, x in zip(bounds.lower.coefficients, point))
            upper = Fraction.from_float(bounds.upper.intercept) + sum(
                Fraction.from_float(a) * x for a, x in zip(bounds.upper.coefficients, point))
            assert lower <= int(times[0][0]) <= upper


def test_float64_batched_l1_support_encloses_exact_prefix_support() -> None:
    from snnverify.verification.if_affine import _FloatPlanes, _float_support

    rng = np.random.default_rng(471)
    for depth in range(5):
        domain = IFTimeDomain((1, 2, 3, 4), 2, 4, (1, 2, 2, 4)[:depth])
        coefficients, intercepts = rng.normal(size=(8, 4)), rng.normal(size=8)
        planes = _FloatPlanes(coefficients, intercepts)
        low = _float_support(domain, planes, AffineBoundSide.LOWER)
        high = _float_support(domain, planes, AffineBoundSide.UPPER)
        for row, b, lo, hi in zip(coefficients, intercepts, low, high):
            exact = AffineForm(tuple(map(Fraction.from_float, row)), Fraction.from_float(float(b)))
            assert Fraction.from_float(float(lo)) <= domain.minimum(exact)
            assert Fraction.from_float(float(hi)) >= domain.maximum(exact)
