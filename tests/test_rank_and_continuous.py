"""Rank preservation and the continuous, per-patient breakdown point."""

import numpy as np
import pytest
from scipy.stats import norm

from ite_bounds import breakdown, copula, rank


def test_mid_rank_quantiles_and_ties():
    q = rank.mid_rank_quantiles([10.0, 20.0, 20.0, 40.0])
    np.testing.assert_allclose(q, [0.125, 0.5, 0.5, 0.875])


def test_mid_ecdf_counts_ties_as_half_and_is_clipped():
    sample = [1.0, 2.0, 2.0, 5.0]
    np.testing.assert_allclose(rank.mid_ecdf(sample, [2.0, 3.0]), [0.5, 0.75])
    np.testing.assert_allclose(rank.mid_ecdf(sample, [-10.0, 99.0]), [0.125, 0.875])


def test_hazen_quantile_inverts_the_mid_rank_at_sample_points():
    rng = np.random.default_rng(0)
    sample = rng.normal(size=51)
    np.testing.assert_allclose(
        rank.hazen_quantile(sample, rank.mid_rank_quantiles(sample)), sample, atol=1e-12
    )


def test_rank_preservation_recovers_a_comonotone_truth():
    # Y(1) = 30 + 1.5 * Y(0): comonotone, with an effect that varies by patient.
    rng = np.random.default_rng(1)
    n = 4000
    y0_all = rng.normal(0, 100, 2 * n)
    y1_all = 30 + 1.5 * y0_all
    treated = np.arange(2 * n) < n
    out = rank.rank_preserved_ite(y1_all[treated], y0_all[~treated])
    truth_treated = y1_all[treated] - y0_all[treated]
    truth_control = y1_all[~treated] - y0_all[~treated]
    assert np.sqrt(np.mean((out["ite_treated"] - truth_treated) ** 2)) < 6.0
    assert np.sqrt(np.mean((out["ite_control"] - truth_control) ** 2)) < 6.0
    # With the same units in both arms the recovery is exact.
    exact = rank.rank_preserved_ite(y1_all, y0_all)
    np.testing.assert_allclose(exact["ite_treated"], y1_all - y0_all, atol=1e-9)


def test_probability_at_independence_is_the_other_arm_cdf():
    own, other = norm.ppf(0.7), norm.ppf(0.9)
    assert breakdown.benefit_probability(own, other, 0.0, True) == pytest.approx(0.9)
    assert breakdown.benefit_probability(own, other, 0.0, False) == pytest.approx(0.1)


def test_probability_near_rank_preservation_is_an_indicator():
    assert breakdown.benefit_probability(0.3, 0.8, 0.999999, True) == pytest.approx(1.0, abs=1e-6)
    assert breakdown.benefit_probability(0.8, 0.3, 0.999999, True) == pytest.approx(0.0, abs=1e-6)
    assert breakdown.benefit_probability(0.3, 0.8, 1.0, True) == 1.0
    assert breakdown.benefit_probability(0.8, 0.3, 1.0, True) == 0.0
    assert breakdown.benefit_probability(0.5, 0.5, 1.0, True) == 0.5
    assert breakdown.benefit_probability(0.5, 0.5, 1.0, False) == 0.5


def test_control_version_is_coherent_with_the_treated_one():
    # Same latent comparison, opposite event: the two probabilities add to one.
    rho = np.linspace(-0.9, 0.9, 7)
    treated = breakdown.benefit_probability(0.4, -0.2, rho, True)
    control = breakdown.benefit_probability(0.4, -0.2, rho, False)
    np.testing.assert_allclose(treated + control, 1.0)


@pytest.mark.parametrize("rho", [-0.6, 0.0, 0.5, 0.9])
def test_formula_matches_monte_carlo_conditioning(rho):
    # Draw from the copula, keep units whose treated-world score is near `own`,
    # and count how often the control-world score falls below `other`.
    rng = np.random.default_rng(42)
    u1, u0 = copula.sample_copula_uniforms(4_000_000, rho, rng)
    z1, z0 = norm.ppf(u1), norm.ppf(u0)
    own, other = 0.6, 0.1
    window = np.abs(z1 - own) < 0.02
    simulated = np.mean(z0[window] < other)
    assert simulated == pytest.approx(
        breakdown.benefit_probability(own, other, rho, True), abs=0.01
    )
    # Control patient: condition on the control-world score, look at the treated world.
    window = np.abs(z0 - own) < 0.02
    simulated = np.mean(z1[window] > other)
    assert simulated == pytest.approx(
        breakdown.benefit_probability(own, other, rho, False), abs=0.01
    )


@pytest.mark.parametrize("treated", [True, False])
@pytest.mark.parametrize(
    "own,other", [(0.8, 0.3), (-0.8, -0.3), (0.5, -0.4), (-0.5, 0.4), (0.0, 0.3), (0.0, -0.3)]
)
def test_closed_form_matches_the_verdict_on_a_fine_grid(own, other, treated):
    rho = np.linspace(-0.999, 0.999, 19_999)
    verdict = breakdown.benefit_probability(own, other, rho, treated) >= 0.5
    c, d = breakdown.verdict_terms(own, other, treated)
    np.testing.assert_array_equal(verdict, c + rho * d >= 0)
    star = breakdown.rho_star(c, d)
    flips = np.flatnonzero(np.diff(verdict.astype(int)) != 0)
    if own == 0.0:
        assert np.isnan(star) and flips.size == 0  # verdict constant in rho
    elif abs(star) < 0.999:
        assert flips.size == 1
        assert rho[flips[0]] == pytest.approx(star, abs=2e-4)
    else:
        assert flips.size == 0


def test_rho_star_is_a_over_z():
    c, d = breakdown.verdict_terms(own=0.8, other=0.3, treated=True)
    assert breakdown.rho_star(c, d) == pytest.approx(0.3 / 0.8)
    c, d = breakdown.verdict_terms(own=0.8, other=0.3, treated=False)
    assert breakdown.rho_star(c, d) == pytest.approx(0.3 / 0.8)


def test_verdict_at_independence_is_above_the_other_arm_median():
    for other_quantile in (0.2, 0.5, 0.8):
        other = norm.ppf(other_quantile)
        c, d = breakdown.verdict_terms(own=0.3, other=other, treated=True)
        assert (c + 0.0 * d >= 0) == (other_quantile >= 0.5)


def test_linear_range_share_cases():
    r = 0.8
    # Treated, own > 0: holds for rho <= other / own.
    c, d = breakdown.verdict_terms(1.0, 0.4, True)
    assert breakdown.linear_range_share(c, d, r) == pytest.approx(0.5)
    # Treated, own < 0, other < 0: holds for rho >= other / own = 0.4.
    c, d = breakdown.verdict_terms(-1.0, -0.4, True)
    assert breakdown.linear_range_share(c, d, r) == pytest.approx(0.5)
    # Holds everywhere / nowhere / constant in rho.
    assert breakdown.linear_range_share(*breakdown.verdict_terms(0.2, 1.5, True), r) == 1.0
    assert breakdown.linear_range_share(*breakdown.verdict_terms(0.2, -1.5, True), r) == 0.0
    assert breakdown.linear_range_share(*breakdown.verdict_terms(0.0, 0.1, True), r) == 1.0
    assert breakdown.linear_range_share(*breakdown.verdict_terms(0.0, -0.1, True), r) == 0.0
    assert breakdown.share_class([1.0, 0.3, 0.0]).tolist() == ["whole range", "part", "nowhere"]
    assert bool(breakdown.holds_for_every_rho(1.5, -0.2))
    assert not bool(breakdown.holds_for_every_rho(0.4, -1.0))


def test_linear_range_share_matches_a_grid():
    rng = np.random.default_rng(3)
    own, other = rng.normal(size=200), rng.normal(size=200)
    treated = rng.random(200) < 0.5
    c, d = breakdown.verdict_terms(own, other, treated)
    r = 0.79
    grid = np.linspace(0, r, 4001)
    brute = (c[:, None] + grid[None, :] * d[:, None] >= 0).mean(axis=1)
    np.testing.assert_allclose(breakdown.linear_range_share(c, d, r), brute, atol=1e-3)


def test_rank_ite_sign_agrees_with_the_verdict_at_rho_one_without_ties():
    # Equal arm sizes, no tied values: off the exact ties (same quantile in both
    # arms, where the probability at rho = 1 is 0.5) the two readings coincide.
    rng = np.random.default_rng(4)
    y1, y0 = rng.normal(20, 100, 301), rng.normal(0, 80, 301)
    ite = rank.rank_preserved_ite(y1, y0)
    scores = breakdown.continuous_scores(y1, y0)
    c, d = breakdown.verdict_terms(scores["own"], scores["other"], scores["treated"])
    tie = scores["own"] == scores["other"]
    verdict = c + 1.0 * d >= 0
    sign = np.concatenate([ite["ite_treated"], ite["ite_control"]]) > 0
    np.testing.assert_array_equal(verdict[~tie], sign[~tie])
    # Ties can only come from the clipping at the extremes of the other arm here.
    assert tie.sum() <= 2
    assert np.all(
        breakdown.benefit_probability(scores["own"], scores["other"], 1.0, True)[tie] == 0.5
    )


def test_copula_rho_for_pearson_is_the_identity_for_gaussian_margins():
    rng = np.random.default_rng(5)
    normals = (rng.standard_normal(200_000), rng.standard_normal(200_000))
    y1, y0 = rng.normal(10, 50, 5000), rng.normal(0, 30, 5000)
    assert breakdown.implied_pearson(y1, y0, 0.6, normals) == pytest.approx(0.6, abs=0.01)
    assert breakdown.copula_rho_for_pearson(y1, y0, 0.6, normals) == pytest.approx(0.6, abs=0.01)
    # Skewed margins: the copula rho must exceed the Pearson correlation it implies.
    skewed = np.exp(rng.normal(size=5000))
    assert breakdown.copula_rho_for_pearson(skewed, y0, 0.6, normals) > 0.6
