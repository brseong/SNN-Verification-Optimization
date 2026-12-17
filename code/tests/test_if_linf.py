"""Independent input-time intervals: domain support, IF IBP and LP-CROWN."""
from dataclasses import replace
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from snnverify.experiments.audits.if_affine import Fixture, admissible_inputs, reference_config
from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import (
    AffineForm, FloatAffineForm, IFAffineRelaxation, IFTimeDomain, IFTimeNorm, verify_if_affine,
)
from snnverify.verification.if_bnb import IFBranchMethod, verify_if_branch_and_bound
from snnverify.verification.if_bounds import ibp_prove_robust_box, if_voltage_roundoff_bounds
from snnverify.verification.protocol import LIFVerdict


def test_linf_domain_and_support_match_all_clipped_integer_inputs() -> None:
    parent = IFTimeDomain((0, 2, 4), 2, 4, norm=IFTimeNorm.LINF)
    all_points = tuple(product(range(3), range(5), range(2, 5)))
    assert set(admissible_inputs(parent)) == set(all_points)
    assert not parent.contains((0, 2, 1)) and not parent.contains((0, 2))
    assert parent.contains((2, 4, 2))
    assert not replace(parent, norm=IFTimeNorm.L1).contains((2, 4, 2))
    for depth in range(4):
        for prefix in sorted({point[:depth] for point in all_points}):
            domain = replace(parent, fixed_prefix=prefix)
            points = tuple(point for point in all_points if point[:depth] == prefix)
            assert domain.remaining_budget == 2
            assert set(admissible_inputs(domain)) == set(points)
            for coefficients in ((2, -3, 1), (-1, 0, 5), (0, 0, 0)):
                form = AffineForm(tuple(Fraction(value, 3) for value in coefficients), Fraction(1, 7))
                values = tuple(form.evaluate(point) for point in points)
                assert domain.minimum(form) == min(values)
                assert domain.maximum(form) == max(values)
                floating = FloatAffineForm(tuple(float(value) for value in form.coefficients), float(form.intercept))
                exact_float = tuple(Fraction.from_float(floating.intercept) + sum(
                    (Fraction.from_float(a) * value for a, value in zip(floating.coefficients, point)), Fraction(0))
                                    for point in points)
                assert Fraction.from_float(domain.minimum(floating)) <= min(exact_float)
                assert Fraction.from_float(domain.maximum(floating)) >= max(exact_float)
    with pytest.raises(ValueError, match="coordinate radius"):
        replace(parent, fixed_prefix=(3,))


@pytest.mark.parametrize("seed", range(4))
def test_box_ibp_contains_every_canonical_hidden_and_output_time(seed: int) -> None:
    random = np.random.default_rng(seed)
    weights = (random.integers(-3, 5, size=(3, 3)) * 50.,
               random.integers(-3, 5, size=(2, 3)) * 50.,
               random.integers(-3, 5, size=(2, 2)) * 50.)
    fixture = Fixture("linf_intervals", weights, (0, 2, 4), 2, steps=5)
    cfg, matrices = reference_config(fixture)
    prediction = forward(cfg, matrices, np.asarray(fixture.center).reshape(1, 3))
    for prefix in ((), (0,), (2, 4), (0, 2, 4)):
        domain = IFTimeDomain(fixture.center, 2, 4, prefix, IFTimeNorm.LINF)
        trace: list[tuple[np.ndarray, np.ndarray]] = []
        proved = ibp_prove_robust_box(
            np.asarray(domain.lower, dtype=int), np.asarray(domain.upper, dtype=int), matrices,
            5, 100., prediction, layer_bounds_return=trace,
            voltage_errors=if_voltage_roundoff_bounds(weights, 5),
        )
        assert len(trace) == len(weights)
        for point in admissible_inputs(domain):
            actual: list[np.ndarray] = []
            label = forward(cfg, matrices, np.asarray(point).reshape(1, 3), layers_firing_time_return=actual)
            for times, (lo, hi) in zip(actual, trace):
                assert np.all(lo <= times) and np.all(times <= hi)
            assert not proved or label == prediction


@pytest.mark.parametrize("weights", [
    (np.asarray([[200., -100.], [-50., 200.]]),) * 2,
    (np.asarray([[200., -200.]]), np.asarray([[200.], [200.]])),
])
def test_linf_lp_crown_and_all_branch_methods_match_exhaustive_forward(
    weights: tuple[np.ndarray, ...],
) -> None:
    fixture = Fixture("linf_branches", weights, (1, 2), 1, steps=5)
    cfg, matrices = reference_config(fixture)
    domain = IFTimeDomain(fixture.center, 1, 4, norm=IFTimeNorm.LINF)
    prediction = forward(cfg, matrices, np.asarray(fixture.center).reshape(1, 2))
    outputs: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
    for point in admissible_inputs(domain):
        times: list[np.ndarray] = []
        label = forward(cfg, matrices, np.asarray(point).reshape(1, 2), layers_firing_time_return=times)
        outputs.append((point, label, tuple(map(int, times[-1]))))
    expected = (LIFVerdict.ROBUST if all(label == prediction for _, label, _ in outputs)
                else LIFVerdict.NOT_ROBUST)
    certificate = verify_if_affine(weights, domain, prediction, relaxation=IFAffineRelaxation.DIRECT_LP)
    for point, _, times_last in outputs:
        for index, plane in enumerate(certificate.competitor_lower_forms):
            assert isinstance(plane, FloatAffineForm)
            exact = Fraction.from_float(float(plane.intercept)) + sum(
                (Fraction.from_float(float(a)) * value for a, value in zip(plane.coefficients, point)), Fraction(0))
            assert exact <= times_last[index] - times_last[prediction]
    for method in IFBranchMethod.for_norm(IFTimeNorm.LINF):
        result = verify_if_branch_and_bound(
            cfg, matrices, domain, method=method, timeout=None, guard_roundoff=True,
            relaxation=IFAffineRelaxation.DIRECT_LP, record_nodes=True,
        )
        assert result.verdict is expected and result.error is None
        assert result.bc_ibp_calls == result.bc_ibp_split_calls == result.bc_ibp_prunes == 0
        if result.witness is not None:
            assert domain.contains(result.witness)
            assert forward(cfg, matrices, np.asarray(result.witness).reshape(1, 2)) != prediction
        if method is IFBranchMethod.CROWN:
            assert result.ibp_calls == 0 and result.ibp_seconds == 0
        else:
            assert result.ibp_calls == result.nodes


def test_interval_method_must_match_the_norm() -> None:
    fixture = Fixture("linf_method", (np.eye(2) * 200.,) * 2, (1, 2), 1, steps=5)
    cfg, weights = reference_config(fixture)
    with pytest.raises(ValueError, match="input norm"):
        verify_if_branch_and_bound(cfg, weights, IFTimeDomain(fixture.center, 1, 4, norm=IFTimeNorm.LINF),
                                   method=IFBranchMethod.BC_IBP)
