"""Part A of the simulation: the observed data do not depend on rho."""

import numpy as np
import pytest

from ite_bounds import bounds, copula, level1, simulate

P1 = np.array([0.82, 0.52])
P0 = np.array([0.60, 0.26])
W = np.array([0.4, 0.6])


def _observed_cell_rates(rho: float, seed: int, n: int = 400_000) -> np.ndarray:
    trial = simulate.simulate_binary_trial(n, W, P1, P0, rho, np.random.default_rng(seed))
    c = simulate.cell_counts(trial["group"], trial["treated"], trial["y"], 2)
    return np.concatenate([c["s1"] / c["n1"], c["s0"] / c["n0"]])


def test_observed_data_distribution_does_not_depend_on_rho():
    # Non-identifiability, seen in an experiment: the same observed cell rates
    # (up to Monte Carlo error) under very different dependence.
    independent = _observed_cell_rates(rho=0.0, seed=1)
    rank_preserving = _observed_cell_rates(rho=1.0, seed=2)
    np.testing.assert_allclose(independent, rank_preserving, atol=0.008)
    expected = np.concatenate([P1, W @ P1[None].T, P0, W @ P0[None].T])
    np.testing.assert_allclose(independent, expected, atol=0.006)


def test_the_unobserved_joint_does_depend_on_rho():
    rng = np.random.default_rng(3)
    shares = []
    for rho in (0.0, 1.0):
        trial = simulate.simulate_binary_trial(400_000, W, P1, P0, rho, rng)
        shares.append(np.mean((trial["y1"] == 1) & (trial["y0"] == 0)))
        truth = simulate.true_binary_quantities(P1, P0, W, rho)["pns"][-1]
        assert shares[-1] == pytest.approx(truth, abs=0.004)
    assert shares[0] - shares[1] > 0.05


def test_true_quantities_respect_the_bounds_and_hit_them_at_the_ends():
    for rho in np.linspace(-1, 1, 21):
        truth = simulate.true_binary_quantities(P1, P0, W, float(rho))
        assert np.all(truth["pns"] >= truth["pns_lower"] - 1e-12)
        assert np.all(truth["pns"] <= truth["pns_upper"] + 1e-12)
    lower, upper = bounds.pns_bounds(P1, P0)
    np.testing.assert_allclose(simulate.true_binary_quantities(P1, P0, W, 1.0)["pns"][:2], lower)
    np.testing.assert_allclose(simulate.true_binary_quantities(P1, P0, W, -1.0)["pns"][:2], upper)


def test_binomial_bootstrap_matches_the_patient_level_bootstrap():
    rng = np.random.default_rng(4)
    trial = simulate.simulate_binary_trial(4000, W, P1, P0, 0.3, rng)
    counts = simulate.cell_counts(trial["group"], trial["treated"], trial["y"], 2)
    fast = simulate.binomial_bootstrap_widths(counts, 4000, 0.95, np.random.default_rng(5))

    strata = trial["group"] * 2 + trial["treated"]
    idx = level1.stratified_bootstrap_indices(strata, 2000, np.random.default_rng(6))
    p1_b, p0_b = level1.arm_means(trial["y"], trial["treated"], trial["group"], 2, idx)
    est = level1.bound_estimates(p1_b, p0_b)
    for name in ("tau", "pns_lower", "pns_upper"):
        lower, upper = level1.percentile_interval(est[name], 0.95)
        np.testing.assert_allclose(fast[name][:2], upper - lower, rtol=0.12)


def test_small_simulation_run_is_unbiased_and_reproducible():
    kwargs = dict(
        n_real=1000,
        multipliers=[1, 4],
        rho_values=[0.0, 1.0],
        n_repetitions=40,
        n_resamples=200,
        level=0.95,
        seed=11,
    )
    runs = simulate.run_binary_simulation(P1, P0, W, ["a", "b"], **kwargs)
    again = simulate.run_binary_simulation(P1, P0, W, ["a", "b"], **kwargs)
    assert runs.equals(again)
    summary = simulate.summarize_binary_simulation(runs)
    assert len(summary) == 2 * 2 * 3
    assert (summary["tau_bias"].abs() < 5 * summary["tau_bias_mc_se"]).all()
    wide = summary.pivot_table(index=["rho", "subgroup"], columns="n", values="ci_width_lower")
    np.testing.assert_allclose(wide[1000] / wide[4000], 2.0, rtol=0.2)


def test_truth_grid_is_inside_the_bounds():
    grid = simulate.pns_truth_grid(P1, P0, ["a", "b"], np.linspace(-1, 1, 21))
    assert (grid["pns"] >= grid["pns_lower"] - 1e-12).all()
    assert (grid["pns"] <= grid["pns_upper"] + 1e-12).all()
    np.testing.assert_allclose(grid["pns"] - grid["harm"], grid["tau"], atol=1e-12)
    np.testing.assert_allclose(
        grid.loc[grid["rho"] == 1.0, "pns"], copula.pns_rho(P1, P0, 1.0), atol=1e-12
    )


def test_tau_bias_check_extends_the_main_run_streams():
    kwargs = dict(n=1000, rho_values=[0.0, 1.0], seed=11)
    short = simulate.tau_bias_check(P1, P0, W, n_repetitions=40, **kwargs)
    runs = simulate.run_binary_simulation(
        P1,
        P0,
        W,
        ["a", "b"],
        n_real=1000,
        multipliers=[1],
        rho_values=[0.0, 1.0],
        n_repetitions=40,
        n_resamples=50,
        level=0.95,
        seed=11,
    )
    pooled = runs[runs["subgroup"] == simulate.ALL_PATIENTS].groupby("rho")["tau_hat"].mean()
    np.testing.assert_allclose(short["bias"] + short["true_tau"], pooled.to_numpy(), atol=1e-12)
    long = simulate.tau_bias_check(P1, P0, W, n_repetitions=600, **kwargs)
    assert (long["z"].abs() < 4).all()
