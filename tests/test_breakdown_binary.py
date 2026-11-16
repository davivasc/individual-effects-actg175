"""PN, PS and the binary breakdown point rho_c."""

import numpy as np
import pytest

from ite_bounds import bounds, breakdown

MARGINS = [(0.6, 0.5), (0.7, 0.4), (0.55, 0.3), (0.3, 0.7), (0.9, 0.2), (0.5, 0.5)]


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_endpoints_match_the_tian_pearl_bounds(p1, p0):
    assert breakdown.pn_rho(p1, p0, 1.0) == pytest.approx(max(0, p1 - p0) / p1)
    assert breakdown.pn_rho(p1, p0, -1.0) == pytest.approx(min(1, (1 - p0) / p1))
    assert breakdown.ps_rho(p1, p0, 1.0) == pytest.approx(max(0, p1 - p0) / (1 - p0))
    assert breakdown.ps_rho(p1, p0, -1.0) == pytest.approx(min(1, p1 / (1 - p0)))
    pn_lower, pn_upper = bounds.pn_bounds(p1, p0)
    assert breakdown.pn_rho(p1, p0, 1.0) == pytest.approx(pn_lower)
    assert breakdown.pn_rho(p1, p0, -1.0) == pytest.approx(pn_upper)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_independence_values(p1, p0):
    assert breakdown.pn_rho(p1, p0, 0.0) == pytest.approx(1 - p0)
    assert breakdown.ps_rho(p1, p0, 0.0) == pytest.approx(p1)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_pn_and_ps_decrease_in_rho(p1, p0):
    rho = np.linspace(-1, 1, 201)
    assert np.all(np.diff(breakdown.pn_rho(p1, p0, rho)) <= 1e-15)
    assert np.all(np.diff(breakdown.ps_rho(p1, p0, rho)) <= 1e-15)
    assert breakdown.pn_rho(p1, p0, -0.5) > breakdown.pn_rho(p1, p0, 0.5)


def test_rho_c_solves_the_threshold_equation():
    # Interior case: PN(-1) >= 0.5 > PN(1).
    p1, p0 = 0.6, 0.45
    rho_c = breakdown.rho_threshold(p1, p0, "pn")
    assert -1 < rho_c < 1
    assert breakdown.pn_rho(p1, p0, rho_c) == pytest.approx(0.5, abs=1e-9)
    rho_c_ps = breakdown.rho_threshold(p1, p0, "ps")
    assert breakdown.ps_rho(p1, p0, rho_c_ps) == pytest.approx(0.5, abs=1e-9)


def test_rho_c_matches_a_fine_grid_search():
    p1, p0 = 0.62, 0.41
    rho = np.linspace(-1, 1, 20001)
    holds = breakdown.pn_rho(p1, p0, rho) >= 0.5
    grid_value = rho[holds].max()
    assert breakdown.rho_threshold(p1, p0, "pn") == pytest.approx(grid_value, abs=2e-4)


def test_rho_c_boundary_conventions():
    # PN(1) = (0.9 - 0.2) / 0.9 > 0.5: the conclusion holds for every rho.
    assert breakdown.rho_threshold(0.9, 0.2, "pn") == 1.0
    # PN(-1) = (1 - 0.7) / 0.9 < 0.5: the conclusion never holds.
    assert np.isnan(breakdown.rho_threshold(0.9, 0.7, "pn"))


def test_rho_c_is_vectorized():
    out = breakdown.rho_threshold(np.array([0.6, 0.9, 0.9]), np.array([0.45, 0.2, 0.7]), "pn")
    assert out.shape == (3,)
    assert out[1] == 1.0 and np.isnan(out[2])


def test_classification_against_the_plausible_range():
    labels = breakdown.classify_against_range([0.9, 0.5, -0.2, np.nan, 1.0], 0.8)
    assert labels.tolist() == ["whole range", "part", "nowhere", "nowhere", "whole range"]
