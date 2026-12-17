"""TIME_SHIFT planes against exhaustive integer execution of the reference IF model."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from snnverify.experiments.audits.if_affine import Fixture, admissible_inputs, reference_config
from snnverify.models.if_numpy import forward
from snnverify.verification.if_affine import (
    FloatAffineForm, IFAffineRelaxation, IFTimeDomain, IFTimeNorm, fit_if_neuron_affine, verify_if_affine,
)


def exact(form: FloatAffineForm, point: tuple[int, ...]) -> Fraction:
    return Fraction.from_float(float(form.intercept)) + sum(
        (Fraction.from_float(float(a)) * value for a, value in zip(form.coefficients, point)), Fraction(0))


@pytest.mark.parametrize("seed", range(4))
def test_time_shift_neuron_planes_enclose_every_integer_execution(seed: int) -> None:
    random = np.random.default_rng(seed)
    for trial in range(40):
        count, terminal = int(random.integers(1, 5)), int(random.integers(2, 6))
        weights = tuple(float(value) for value in (random.integers(-6, 9, count) * 25. if trial % 2
                                                   else random.uniform(-250, 250, count)))
        lower = tuple(int(value) for value in random.integers(0, terminal + 1, count))
        upper = tuple(int(min(terminal, low + random.integers(0, 4))) for low in lower)
        config, matrices = reference_config(Fixture("shift", (np.asarray([weights]),), lower, 0, steps=terminal + 1))
        bounds = fit_if_neuron_affine(weights, lower, upper, terminal=terminal, relaxation=IFAffineRelaxation.TIME_SHIFT)
        assert isinstance(bounds.lower, FloatAffineForm) and isinstance(bounds.upper, FloatAffineForm)
        for point in product(*(range(low, high + 1) for low, high in zip(lower, upper))):
            times: list[np.ndarray] = []
            forward(config, matrices, np.asarray(point).reshape(1, -1), layers_firing_time_return=times)
            assert exact(bounds.lower, point) <= int(times[0][0]) <= exact(bounds.upper, point)


def test_time_shift_repairs_both_window_ends() -> None:
    # Lower side: the voltage line reaches the threshold after the last instant.
    clamp = fit_if_neuron_affine((100.,), (2,), (5,), threshold=90., terminal=5, relaxation=IFAffineRelaxation.TIME_SHIFT)
    assert isinstance(clamp.lower, FloatAffineForm)
    assert exact(clamp.lower, (5,)) <= 5 and exact(clamp.lower, (2,)) <= 3
    # Upper side: an input fixed at the window start makes the line invalid before it.
    early = fit_if_neuron_affine((50., 20.), (2, 1), (2, 3), threshold=50., terminal=6,
                                 relaxation=IFAffineRelaxation.TIME_SHIFT)
    assert isinstance(early.upper, FloatAffineForm)
    assert exact(early.upper, (2, 1)) >= 3 and exact(early.upper, (2, 3)) >= 4


@pytest.mark.parametrize("seed", range(3))
def test_time_shift_crown_is_sound_on_small_linf_networks(seed: int) -> None:
    random = np.random.default_rng(100 + seed)
    for _ in range(12):
        width, radius = int(random.integers(2, 5)), int(random.integers(1, 3))
        weights = (random.integers(-3, 5, size=(4, width)) * 50., random.integers(-3, 5, size=(3, 4)) * 50.,
                   random.integers(-3, 5, size=(3, 3)) * 50.)
        center = tuple(int(value) for value in random.integers(0, 5, width))
        config, matrices = reference_config(Fixture("shift_net", weights, center, radius, steps=5))
        domain = IFTimeDomain(center, radius, 4, norm=IFTimeNorm.LINF)
        prediction = forward(config, matrices, np.asarray(center).reshape(1, width))
        certificate = verify_if_affine(weights, domain, prediction, relaxation=IFAffineRelaxation.TIME_SHIFT)
        for point in admissible_inputs(domain):
            times: list[np.ndarray] = []
            label = forward(config, matrices, np.asarray(point).reshape(1, width), layers_firing_time_return=times)
            assert not certificate.proved or label == prediction
            for layer, actual in zip(certificate.layers, times):
                assert np.all(np.asarray(layer.minimum_time) <= actual)
                assert np.all(actual <= np.asarray(layer.maximum_time))
            for index, plane in enumerate(certificate.competitor_lower_forms):
                assert isinstance(plane, FloatAffineForm)
                assert exact(plane, point) <= int(times[-1][index]) - int(times[-1][prediction])
