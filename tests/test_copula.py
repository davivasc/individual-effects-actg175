"""Properties of the Gaussian copula used to model the unidentified dependence."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from ite_bounds import bounds, copula

RHO_GRID = np.round(np.linspace(-1.0, 1.0, 21), 10)
MARGINS = [(0.6, 0.5), (0.9, 0.2), (0.3, 0.7), (0.55, 0.45), (0.05, 0.95), (0.5, 0.5)]


def _scipy_copula(u: float, v: float, rho: float) -> float:
    cov = [[1.0, rho], [rho, 1.0]]
    return float(multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([norm.ppf(u), norm.ppf(v)]))


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_matches_scipy_bivariate_normal(p1, p0):
    for rho in (-0.99, -0.7, -0.2, 0.0, 0.35, 0.8, 0.99):
        ours = copula.gaussian_copula_cdf(p1, p0, rho)
        assert ours == pytest.approx(_scipy_copula(p1, p0, rho), abs=2e-5)


def test_independence_is_the_product():
    np.testing.assert_allclose(copula.gaussian_copula_cdf(0.3, 0.8, 0.0), 0.24, atol=1e-14)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_endpoints_are_the_tian_pearl_bounds(p1, p0):
    lower, upper = bounds.pns_bounds(p1, p0)
    assert copula.pns_rho(p1, p0, 1.0) == pytest.approx(lower, abs=1e-12)
    assert copula.pns_rho(p1, p0, -1.0) == pytest.approx(upper, abs=1e-12)
    h_lower, h_upper = bounds.harm_bounds(p1, p0)
    assert copula.harm_rho(p1, p0, 1.0) == pytest.approx(h_lower, abs=1e-12)
    assert copula.harm_rho(p1, p0, -1.0) == pytest.approx(h_upper, abs=1e-12)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_pns_strictly_decreasing_and_inside_bounds(p1, p0):
    rho = np.linspace(-1.0, 1.0, 401)
    pns = copula.pns_rho(p1, p0, rho)
    lower, upper = bounds.pns_bounds(p1, p0)
    steps = np.diff(pns)
    # Never increasing beyond rounding noise. Strictly decreasing wherever the
    # curve is still resolvable in double precision: for extreme margins PNS(rho)
    # gets within 1e-16 of its lower bound before rho reaches 1, and the true
    # (positive) decrease is then smaller than floating-point resolution.
    assert np.all(steps <= 1e-15)
    resolvable = (pns[1:] - lower) > 1e-8
    assert resolvable.sum() > 100
    assert np.all(steps[resolvable] < 0)
    assert np.all(pns >= lower - 1e-12)
    assert np.all(pns <= upper + 1e-12)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_continuity_at_the_endpoints(p1, p0):
    # The quadrature must approach the analytic endpoint values.
    near_one = copula.gaussian_copula_cdf(p1, p0, 1.0 - 1e-6)
    near_minus_one = copula.gaussian_copula_cdf(p1, p0, -1.0 + 1e-6)
    assert near_one == pytest.approx(min(p1, p0), abs=1e-3)
    assert near_minus_one == pytest.approx(max(0.0, p1 + p0 - 1.0), abs=1e-3)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_pns_minus_harm_is_tau_for_every_rho(p1, p0):
    diff = copula.pns_rho(p1, p0, RHO_GRID) - copula.harm_rho(p1, p0, RHO_GRID)
    np.testing.assert_allclose(diff, p1 - p0, atol=1e-12)


def test_degenerate_margins():
    assert copula.gaussian_copula_cdf(0.0, 0.4, 0.3) == 0.0
    assert copula.gaussian_copula_cdf(1.0, 0.4, 0.3) == pytest.approx(0.4)
    assert copula.gaussian_copula_cdf(0.4, 1.0, -0.6) == pytest.approx(0.4)


def test_vectorized_over_rho_and_margins():
    out = copula.gaussian_copula_cdf(np.array([0.2, 0.6])[:, None], 0.5, RHO_GRID[None, :])
    assert out.shape == (2, 21)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        copula.gaussian_copula_cdf(0.5, 0.5, 1.5)
    with pytest.raises(ValueError):
        copula.gaussian_copula_cdf(-0.1, 0.5, 0.0)


@pytest.mark.parametrize("rho", RHO_GRID)
def test_simulated_margins_and_joint_match_for_every_rho(rho):
    p1, p0 = 0.6, 0.45
    rng = np.random.default_rng(20261116)
    u1, u0 = copula.sample_copula_uniforms(200_000, float(rho), rng)
    y1, y0 = copula.binary_potential_outcomes(u1, u0, p1, p0)
    assert abs(y1.mean() - p1) < 0.01
    assert abs(y0.mean() - p0) < 0.01
    # The simulated share of benefiters matches the analytic PNS(rho).
    simulated_pns = np.mean((y1 == 1) & (y0 == 0))
    assert simulated_pns == pytest.approx(copula.pns_rho(p1, p0, rho), abs=0.01)


def test_comonotone_and_countermonotone_draws_are_exact():
    rng = np.random.default_rng(7)
    u1, u0 = copula.sample_copula_uniforms(1000, 1.0, rng)
    np.testing.assert_array_equal(u1, u0)
    u1, u0 = copula.sample_copula_uniforms(1000, -1.0, rng)
    np.testing.assert_allclose(u1 + u0, 1.0, atol=1e-12)
