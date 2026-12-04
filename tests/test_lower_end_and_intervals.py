"""Lower end of the plausible range and the per-patient range of P(benefit)."""

import numpy as np
import pandas as pd
import pytest

from ite_bounds import breakdown, level2

RNG = np.random.default_rng(7)


def _grid_share(c, d, lower, upper, n=20001):
    rho = np.linspace(lower, upper, n)
    return np.mean(c + rho * d >= 0)


@pytest.mark.parametrize("seed", range(5))
def test_interval_share_matches_a_fine_grid(seed):
    rng = np.random.default_rng(seed)
    c, d = rng.normal(size=40), rng.normal(size=40)
    lower, upper = -0.4, 0.8
    share = breakdown.linear_interval_share(c, d, lower, upper)
    expected = np.array([_grid_share(ci, di, lower, upper) for ci, di in zip(c, d, strict=True)])
    np.testing.assert_allclose(share, expected, atol=2e-4)


def test_interval_share_with_lower_zero_is_the_range_share():
    c, d, r = RNG.normal(size=200), RNG.normal(size=200), RNG.uniform(0.1, 1.0, size=200)
    np.testing.assert_array_equal(
        breakdown.linear_interval_share(c, d, 0.0, r), breakdown.linear_range_share(c, d, r)
    )


def test_interval_share_constant_verdict_and_empty_range():
    assert breakdown.linear_interval_share(1.0, 0.0, -0.5, 0.5) == 1.0
    assert breakdown.linear_interval_share(-1.0, 0.0, -0.5, 0.5) == 0.0
    assert np.isnan(breakdown.linear_interval_share(1.0, 1.0, 0.6, 0.5))


def test_whole_range_iff_holds_at_both_ends():
    c, d = RNG.normal(size=500), RNG.normal(size=500)
    lower, upper = -0.3, 0.7
    whole = breakdown.linear_interval_share(c, d, lower, upper) >= 1.0
    np.testing.assert_array_equal(whole, (c + lower * d >= 0) & (c + upper * d >= 0))


@pytest.mark.parametrize("treated", [True, False])
@pytest.mark.parametrize("bounds", [(0.0, 0.8), (-0.9, 0.5), (0.2, 0.99)])
def test_benefit_probability_range_matches_a_fine_grid(treated, bounds):
    own, other = RNG.normal(size=300) * 1.5, RNG.normal(size=300) * 1.5
    lower, upper = bounds
    p_min, p_max = breakdown.benefit_probability_range(own, other, treated, lower, upper)
    rho = np.linspace(lower, upper, 4001)
    grid = breakdown.benefit_probability(own[:, None], other[:, None], rho[None, :], treated)
    np.testing.assert_allclose(p_min, grid.min(axis=1), atol=1e-6)
    np.testing.assert_allclose(p_max, grid.max(axis=1), atol=1e-6)
    # The exact extremes are never beaten by the grid.
    assert np.all(p_min <= grid.min(axis=1) + 1e-12)
    assert np.all(p_max >= grid.max(axis=1) - 1e-12)


def test_benefit_probability_range_is_consistent_with_the_verdict_classes():
    own, other = RNG.normal(size=400), RNG.normal(size=400)
    treated = RNG.random(400) < 0.5
    r = 0.8
    p_min, p_max = breakdown.benefit_probability_range(own, other, treated, 0.0, r)
    c, d = breakdown.verdict_terms(own, other, treated)
    share = breakdown.linear_range_share(c, d, r)
    np.testing.assert_array_equal(p_min >= 0.5, share >= 1.0)
    np.testing.assert_array_equal(p_max < 0.5, (c < 0) & (c + r * d < 0))


def test_whole_range_equals_verdict_at_zero_when_arms_do_not_cross():
    """Treated with other >= own (control: other <= own): whole [0, r] iff verdict at 0."""
    own, other = RNG.normal(size=2000), RNG.normal(size=2000)
    treated = RNG.random(2000) < 0.5
    no_cross = np.where(treated, other >= own, other <= own)
    c, d = breakdown.verdict_terms(own, other, treated)
    for r in (0.2, 0.5, 0.95):
        whole = breakdown.linear_range_share(c, d, r) >= 1.0
        np.testing.assert_array_equal(whole[no_cross], (c >= 0)[no_cross])


def _toy_frame(seed=0, n=240):
    rng = np.random.default_rng(seed)
    groups = pd.Categorical(
        rng.choice(["naive / CD4 low", "naive / CD4 high"], size=n),
        categories=["naive / CD4 low", "naive / CD4 high"],
    )
    t = rng.integers(0, 2, size=n)
    delta = rng.normal(loc=40 * t, scale=100, size=n).round()
    return pd.DataFrame({"subgroup": groups, "T": t, "delta": delta})


def test_lower_end_sensitivity_at_zero_matches_the_main_classes():
    frame = _toy_frame()
    ranges = pd.DataFrame(
        {"subgroup": ["naive / CD4 low", "naive / CD4 high"], "r_primary": [0.8, 0.7]}
    )
    n_boot = 20
    indices = np.tile(np.arange(len(frame)), (n_boot, 1))
    range_boot = {"primary": np.tile(ranges["r_primary"].to_numpy(), (n_boot, 1))}
    table = level2.lower_end_sensitivity(
        frame, indices, ranges, range_boot, ["primary"], np.array([-0.5, 0.0, 0.5, 0.75])
    )
    patients = level2.patient_table(frame, ranges, ["primary"])
    pooled = table[(table["subgroup"] == "all patients") & (table["lower"] == 0.0)].iloc[0]
    assert pooled["share_whole_range"] == pytest.approx(
        np.mean(patients["class_primary"] == "whole range")
    )
    # Identity resamples: the interval collapses on the point estimate.
    assert pooled["share_whole_range_lo"] == pytest.approx(pooled["share_whole_range"])
    # Shares add up to one wherever the range is not empty.
    valid = table.dropna(subset=["share_whole_range"])
    sums = valid[["share_whole_range", "share_part", "share_nowhere"]].sum(axis=1)
    np.testing.assert_allclose(sums, 1.0)
    # 0.75 is above r = 0.7 of one subgroup: empty range there and in the pooled row.
    empty = table[(table["lower"] == 0.75) & (table["subgroup"] != "naive / CD4 low")]
    assert empty["share_whole_range"].isna().all()
