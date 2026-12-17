"""ETTFS time-shift certificates against exhaustive integer execution."""
from itertools import product

import numpy as np
import pytest

from snnverify.verification.ettfs_affine import firing_times, verify_ettfs_time_shift
from snnverify.verification.if_affine import IFTimeDomain, IFTimeNorm


@pytest.mark.parametrize("seed", range(6))
def test_ettfs_time_shift_is_sound_on_small_biased_networks(seed: int) -> None:
    random = np.random.default_rng(seed)
    for _ in range(25):
        width, steps, radius = int(random.integers(2, 5)), int(random.integers(3, 8)), int(random.integers(1, 3))
        sizes = (width, 4, 3, 3)
        layers = tuple((random.normal(0, 0.6, size=(rows, columns)) + 0.2, random.normal(0, 0.15, size=rows))
                       for columns, rows in zip(sizes, sizes[1:]))
        center = tuple(int(value) for value in random.integers(0, steps, width))
        domain = IFTimeDomain(center, radius, steps - 1, norm=IFTimeNorm.LINF)
        baseline = firing_times(layers, np.asarray(center), 1., steps)
        prediction = int(np.argmin(baseline[-1]))
        certificate = verify_ettfs_time_shift(layers, domain, prediction, threshold=1., steps=steps)
        robust = True
        for point in product(*(range(int(low), int(high) + 1) for low, high in zip(domain.lower, domain.upper))):
            times = firing_times(layers, np.asarray(point), 1., steps)
            robust = robust and int(np.argmin(times[-1])) == prediction
            for actual, box, crown in zip(times, certificate.box_intervals, certificate.crown_intervals):
                assert np.all(box[0] <= actual) and np.all(actual <= box[1])
                assert np.all(crown[0] <= actual) and np.all(actual <= crown[1])
            for index in range(3):
                difference = int(times[-1][index]) - int(times[-1][prediction])
                assert certificate.box_margins[index] <= difference
                assert certificate.crown_margins[index] <= difference + 1e-9
        assert robust or not (certificate.box_proved or certificate.crown_proved)
