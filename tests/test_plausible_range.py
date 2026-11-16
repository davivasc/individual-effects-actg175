"""The plausible range of rho implied by measurement error."""

import numpy as np
import pytest

from ite_bounds import breakdown


def test_no_measurement_error_gives_r_equal_one():
    counts = np.array([200.0, 350.0, 500.0])
    s2 = breakdown.proportional_error_variance(counts, cv=0.0)
    assert s2 == 0.0
    rel = breakdown.reliability(s2, 100.0**2)
    assert breakdown.plausible_rho_upper(rel, rel) == 1.0


def test_r_decreases_as_measurement_error_grows():
    counts = np.linspace(200, 500, 50)
    values = []
    for cv in (0.0, 0.05, 0.10, 0.20):
        s2 = breakdown.proportional_error_variance(counts, cv)
        rel = breakdown.reliability(s2, 130.0**2)
        values.append(breakdown.plausible_rho_upper(rel, rel))
    assert np.all(np.diff(values) < 0)
    assert values[-1] >= 0


def test_r_is_the_geometric_mean_of_the_two_arms():
    assert breakdown.plausible_rho_upper(0.9, 0.4) == pytest.approx(np.sqrt(0.9 * 0.4))
    # Never above the larger arm's reliability, never below the smaller one's.
    assert 0.4 <= breakdown.plausible_rho_upper(0.9, 0.4) <= 0.9


def test_negative_reliability_stops_the_analysis():
    rel = breakdown.reliability(200.0**2, 100.0**2)
    assert rel < 0
    with pytest.raises(ValueError, match="negative reliability"):
        breakdown.plausible_rho_upper(rel, 0.8)


def test_proportional_error_variance_recovers_simulated_truth():
    rng = np.random.default_rng(3)
    truth = rng.uniform(200, 500, 400_000)
    cv = 0.137
    measured = truth * (1.0 + cv * rng.standard_normal(truth.size))
    estimated = breakdown.proportional_error_variance(measured, cv)
    actual = np.mean((measured - truth) ** 2)
    assert estimated == pytest.approx(actual, rel=0.01)
