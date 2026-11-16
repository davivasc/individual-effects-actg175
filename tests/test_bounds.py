"""Hand-checked cases and identities for the Tian-Pearl bounds."""

import numpy as np
import pytest

from ite_bounds import bounds


def test_hand_case_moderate_effect():
    lower, upper = bounds.pns_bounds(0.6, 0.5)
    assert lower == pytest.approx(0.10)
    assert upper == pytest.approx(0.50)
    h_lower, h_upper = bounds.harm_bounds(0.6, 0.5)
    assert h_lower == pytest.approx(0.0)
    assert h_upper == pytest.approx(0.40)


def test_hand_case_strong_effect():
    lower, upper = bounds.pns_bounds(0.9, 0.2)
    assert lower == pytest.approx(0.70)
    assert upper == pytest.approx(0.80)


def test_width_formula_on_grid():
    grid = np.linspace(0.0, 1.0, 41)
    p1, p0 = np.meshgrid(grid, grid)
    lower, upper = bounds.pns_bounds(p1, p0)
    expected = np.minimum.reduce([p1, p0, 1 - p1, 1 - p0])
    np.testing.assert_allclose(upper - lower, expected, atol=1e-12)
    np.testing.assert_allclose(bounds.bounds_width(p1, p0), expected, atol=1e-12)
    # Harm has the same width as PNS.
    h_lower, h_upper = bounds.harm_bounds(p1, p0)
    np.testing.assert_allclose(h_upper - h_lower, expected, atol=1e-12)


def test_pns_minus_harm_equals_cate_at_both_ends():
    grid = np.linspace(0.0, 1.0, 21)
    p1, p0 = np.meshgrid(grid, grid)
    lower, upper = bounds.pns_bounds(p1, p0)
    h_lower, h_upper = bounds.harm_bounds(p1, p0)
    np.testing.assert_allclose(lower - h_lower, bounds.cate(p1, p0), atol=1e-12)
    np.testing.assert_allclose(upper - h_upper, bounds.cate(p1, p0), atol=1e-12)


def test_pn_and_ps_bounds():
    p1, p0 = 0.6, 0.5
    pn_lower, pn_upper = bounds.pn_bounds(p1, p0)
    assert pn_lower == pytest.approx(max(0, p1 - p0) / p1)
    assert pn_upper == pytest.approx(min(1, (1 - p0) / p1))
    ps_lower, ps_upper = bounds.ps_bounds(p1, p0)
    assert ps_lower == pytest.approx(max(0, p1 - p0) / (1 - p0))
    assert ps_upper == pytest.approx(min(1, p1 / (1 - p0)))


def test_monotonicity_case_collapses_harm_lower_bound():
    # With p1 >= p0 the lower bound of harm is zero and PNS lower bound is tau.
    lower, _ = bounds.pns_bounds(0.7, 0.4)
    h_lower, _ = bounds.harm_bounds(0.7, 0.4)
    assert lower == pytest.approx(0.3)
    assert h_lower == 0.0


def test_invalid_probabilities_raise():
    with pytest.raises(ValueError):
        bounds.pns_bounds(1.2, 0.5)
    with pytest.raises(ValueError):
        bounds.pn_bounds(0.0, 0.5)
    with pytest.raises(ValueError):
        bounds.ps_bounds(0.5, 1.0)
