"""Level 3: simulation calibrated on the real margins.

Only the dependence rho between the two potential outcomes is invented, because
it is exactly what the data cannot identify. Part A uses the binary outcome and
tests Level 1; Part B uses the continuous outcome and tests Level 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ite_bounds import bounds, copula, level1, rank

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ALL_PATIENTS = level1.ALL_PATIENTS


def simulate_binary_trial(
    n: int,
    group_probs: ArrayLike,
    p1: ArrayLike,
    p0: ArrayLike,
    rho: float,
    rng: np.random.Generator,
    propensity: float = 0.5,
) -> dict[str, np.ndarray]:
    """One simulated two-arm trial with a binary outcome.

    Subgroups are drawn with ``group_probs``, treatment is Bernoulli(propensity),
    and ``(Y(1), Y(0))`` come from the Gaussian copula with parameter ``rho`` and
    subgroup margins ``p1``, ``p0``. Only ``Y = Y(T)`` would be observed.
    """
    group_probs = np.asarray(group_probs, dtype=float)
    group = rng.choice(group_probs.size, size=n, p=group_probs)
    treated = rng.random(n) < propensity
    u1, u0 = copula.sample_copula_uniforms(n, rho, rng)
    y1, y0 = copula.binary_potential_outcomes(
        u1, u0, np.asarray(p1, float)[group], np.asarray(p0, float)[group]
    )
    return {"group": group, "treated": treated, "y": np.where(treated, y1, y0), "y1": y1, "y0": y0}


def cell_counts(
    group: IntArray, treated: NDArray[np.bool_], y: ArrayLike, n_groups: int
) -> dict[str, IntArray]:
    """Successes and sizes per subgroup and arm; the pooled sample is appended last."""
    y = np.asarray(y)
    out = {}
    for name, mask in (("1", treated), ("0", ~treated)):
        size = np.bincount(group[mask], minlength=n_groups)
        success = np.bincount(group[mask], weights=y[mask], minlength=n_groups).astype(np.int64)
        out[f"n{name}"] = np.append(size, size.sum())
        out[f"s{name}"] = np.append(success, success.sum())
    return out


def binomial_bootstrap_widths(
    counts: dict[str, IntArray], n_resamples: int, level: float, rng: np.random.Generator
) -> dict[str, FloatArray]:
    """Width of the percentile bootstrap intervals of tau, L and U from cell counts.

    For a binary outcome, resampling patients within subgroup and arm is the same
    as drawing each cell's successes from Binomial(n, p_hat), so the counts are
    sufficient. The pooled row (last) is rebuilt from the resampled subgroup cells.
    """
    resampled = {}
    for arm in ("1", "0"):
        size, success = counts[f"n{arm}"][:-1], counts[f"s{arm}"][:-1]
        draws = rng.binomial(size, success / size, size=(n_resamples, size.size))
        pooled = draws.sum(axis=1, keepdims=True) / size.sum()
        resampled[arm] = np.hstack([draws / size, pooled])
    estimates = level1.bound_estimates(resampled["1"], resampled["0"])
    widths = {}
    for name in ("tau", "pns_lower", "pns_upper"):
        lower, upper = level1.percentile_interval(estimates[name], level)
        widths[name] = upper - lower
    return widths


def true_binary_quantities(
    p1: ArrayLike, p0: ArrayLike, group_probs: ArrayLike, rho: float
) -> dict[str, FloatArray]:
    """Exact tau, PNS(rho) and the PNS bounds per subgroup and for the pooled population.

    The pooled PNS is the mixture of subgroup values. Its bounds use the
    pooled margins, as an analyst without subgroup information would.
    """
    p1 = np.asarray(p1, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    w = np.asarray(group_probs, dtype=float)
    pooled1, pooled0 = float(w @ p1), float(w @ p0)
    pns = copula.pns_rho(p1, p0, rho)
    all1, all0 = np.append(p1, pooled1), np.append(p0, pooled0)
    lower, upper = bounds.pns_bounds(all1, all0)
    return {
        "tau": all1 - all0,
        "pns": np.append(pns, float(w @ pns)),
        "pns_lower": lower,
        "pns_upper": upper,
    }


def run_binary_simulation(
    p1: ArrayLike,
    p0: ArrayLike,
    group_probs: ArrayLike,
    labels: list[str],
    *,
    n_real: int,
    multipliers: list[int],
    rho_values: list[float],
    n_repetitions: int,
    n_resamples: int,
    level: float,
    seed: int,
) -> pd.DataFrame:
    """Part A: repeat the Level 1 analysis on simulated trials of growing size.

    One row per (sample size, rho, repetition, group). The generator is seeded
    by ``(seed, rho index, size index, repetition)``.
    """
    names = [*labels, ALL_PATIENTS]
    frames = []
    for i_rho, rho in enumerate(rho_values):
        truth = true_binary_quantities(p1, p0, group_probs, rho)
        for i_n, multiplier in enumerate(multipliers):
            n = n_real * multiplier
            for rep in range(n_repetitions):
                rng = np.random.default_rng([seed, i_rho, i_n, rep])
                trial = simulate_binary_trial(n, group_probs, p1, p0, rho, rng)
                counts = cell_counts(trial["group"], trial["treated"], trial["y"], len(labels))
                est = level1.bound_estimates(
                    counts["s1"] / counts["n1"], counts["s0"] / counts["n0"]
                )
                widths = binomial_bootstrap_widths(counts, n_resamples, level, rng)
                frames.append(
                    pd.DataFrame(
                        {
                            "n": n,
                            "multiplier": multiplier,
                            "rho": rho,
                            "rep": rep,
                            "subgroup": names,
                            "tau_hat": est["tau"],
                            "pns_lower_hat": est["pns_lower"],
                            "pns_upper_hat": est["pns_upper"],
                            "width_hat": est["width"],
                            "ci_width_tau": widths["tau"],
                            "ci_width_lower": widths["pns_lower"],
                            "ci_width_upper": widths["pns_upper"],
                            "true_tau": truth["tau"],
                            "true_pns": truth["pns"],
                            "true_lower": truth["pns_lower"],
                            "true_upper": truth["pns_upper"],
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True)


def summarize_binary_simulation(runs: pd.DataFrame) -> pd.DataFrame:
    """Monte Carlo means and standard deviations per (n, rho, group)."""
    grouped = runs.groupby(["n", "rho", "subgroup"], sort=False)
    summary = grouped.agg(
        repetitions=("rep", "size"),
        tau_mean=("tau_hat", "mean"),
        tau_sd=("tau_hat", "std"),
        lower_mean=("pns_lower_hat", "mean"),
        lower_sd=("pns_lower_hat", "std"),
        upper_mean=("pns_upper_hat", "mean"),
        upper_sd=("pns_upper_hat", "std"),
        width_mean=("width_hat", "mean"),
        ci_width_tau=("ci_width_tau", "mean"),
        ci_width_lower=("ci_width_lower", "mean"),
        ci_width_upper=("ci_width_upper", "mean"),
        true_tau=("true_tau", "first"),
        true_pns=("true_pns", "first"),
        true_lower=("true_lower", "first"),
        true_upper=("true_upper", "first"),
    ).reset_index()
    summary["tau_bias"] = summary["tau_mean"] - summary["true_tau"]
    summary["tau_bias_mc_se"] = summary["tau_sd"] / np.sqrt(summary["repetitions"])
    summary["true_width"] = summary["true_upper"] - summary["true_lower"]
    return summary


def pns_truth_grid(
    p1: ArrayLike, p0: ArrayLike, labels: list[str], rho_grid: ArrayLike
) -> pd.DataFrame:
    """Exact PNS(rho) and Harm(rho) on a grid of rho, with the Tian-Pearl bounds."""
    p1 = np.asarray(p1, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    rho_grid = np.asarray(rho_grid, dtype=float)
    frames = []
    for g, label in enumerate(labels):
        lower, upper = bounds.pns_bounds(p1[g], p0[g])
        frames.append(
            pd.DataFrame(
                {
                    "subgroup": label,
                    "rho": rho_grid,
                    "pns": copula.pns_rho(p1[g], p0[g], rho_grid),
                    "harm": copula.harm_rho(p1[g], p0[g], rho_grid),
                    "tau": p1[g] - p0[g],
                    "pns_lower": float(lower),
                    "pns_upper": float(upper),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def tau_bias_check(
    p1: ArrayLike,
    p0: ArrayLike,
    group_probs: ArrayLike,
    *,
    n: int,
    rho_values: list[float],
    n_repetitions: int,
    seed: int,
    size_index: int = 0,
) -> pd.DataFrame:
    """Bias of the pooled tau estimate over many repetitions at one sample size.

    Uses the same seeding as :func:`run_binary_simulation` for ``size_index``, so
    its first repetitions are exactly those of the main run; it only extends them.
    """
    w = np.asarray(group_probs, dtype=float)
    truth = float(w @ np.asarray(p1, float) - w @ np.asarray(p0, float))
    rows = []
    for i_rho, rho in enumerate(rho_values):
        estimates = np.empty(n_repetitions)
        for rep in range(n_repetitions):
            rng = np.random.default_rng([seed, i_rho, size_index, rep])
            trial = simulate_binary_trial(n, w, p1, p0, rho, rng)
            y, treated = trial["y"], trial["treated"]
            estimates[rep] = y[treated].mean() - y[~treated].mean()
        mc_se = estimates.std(ddof=1) / np.sqrt(n_repetitions)
        rows.append(
            {
                "rho": rho,
                "n": n,
                "repetitions": n_repetitions,
                "true_tau": truth,
                "bias": estimates.mean() - truth,
                "mc_se": mc_se,
                "z": (estimates.mean() - truth) / mc_se,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part B: continuous outcome. Margins are the empirical distributions of the real
# outcome by subgroup and arm; the true individual effect is known by construction.
# ---------------------------------------------------------------------------

METHODS = ("rank preservation", "subgroup CATE")


def simulate_continuous_trial(
    n: int,
    group_probs: ArrayLike,
    margins: list[tuple[FloatArray, FloatArray]],
    rho: float,
    rng: np.random.Generator,
    propensity: float = 0.5,
) -> dict[str, np.ndarray]:
    """One simulated two-arm trial with a continuous outcome.

    ``margins[g]`` is ``(treated sample, control sample)`` for subgroup ``g``;
    ``Y(t) = F_t^{-1}(Phi(Z_t))`` with Hazen quantiles and ``corr(Z_1, Z_0) = rho``.
    """
    group_probs = np.asarray(group_probs, dtype=float)
    group = rng.choice(group_probs.size, size=n, p=group_probs)
    treated = rng.random(n) < propensity
    u1, u0 = copula.sample_copula_uniforms(n, rho, rng)
    y1, y0 = np.empty(n), np.empty(n)
    for g, (sample_treated, sample_control) in enumerate(margins):
        members = group == g
        y1[members] = rank.hazen_quantile(sample_treated, u1[members])
        y0[members] = rank.hazen_quantile(sample_control, u0[members])
    return {"group": group, "treated": treated, "y": np.where(treated, y1, y0), "y1": y1, "y0": y0}


def ite_estimates(
    group: IntArray, treated: NDArray[np.bool_], y: FloatArray, n_groups: int
) -> dict[str, FloatArray]:
    """Two guesses of every individual effect from the observed data only.

    "rank preservation" applies the Level 2 procedure within subgroup; "subgroup
    CATE" assigns the subgroup's difference in means to all its members.
    """
    by_rank = np.empty(y.size)
    by_cate = np.empty(y.size)
    for g in range(n_groups):
        pos_t = np.flatnonzero((group == g) & treated)
        pos_c = np.flatnonzero((group == g) & ~treated)
        ite = rank.rank_preserved_ite(y[pos_t], y[pos_c])
        by_rank[pos_t], by_rank[pos_c] = ite["ite_treated"], ite["ite_control"]
        by_cate[np.concatenate([pos_t, pos_c])] = y[pos_t].mean() - y[pos_c].mean()
    return {METHODS[0]: by_rank, METHODS[1]: by_cate}


def run_continuous_simulation(
    margins: list[tuple[FloatArray, FloatArray]],
    group_probs: ArrayLike,
    labels: list[str],
    *,
    n: int,
    rho_values: ArrayLike,
    n_repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Part B: error of the two ITE guesses against the simulated truth, per repetition.

    One row per (rho, repetition, subgroup incl. all patients, method) with the
    mean squared error and the share of patients whose effect has the right sign,
    ``(estimate > 0) == (truth > 0)``.
    """
    n_groups = len(labels)
    rows = []
    for i_rho, rho in enumerate(np.asarray(rho_values, dtype=float)):
        for rep in range(n_repetitions):
            # Five entries, so these streams never coincide with those of Part A.
            rng = np.random.default_rng([seed, 2, i_rho, rep, 0])
            trial = simulate_continuous_trial(n, group_probs, margins, float(rho), rng)
            truth = trial["y1"] - trial["y0"]
            estimates = ite_estimates(trial["group"], trial["treated"], trial["y"], n_groups)
            members = [trial["group"] == g for g in range(n_groups)]
            members.append(np.ones(n, dtype=bool))
            for method, estimate in estimates.items():
                error = (estimate - truth) ** 2
                right = (estimate > 0) == (truth > 0)
                for label, mask in zip([*labels, ALL_PATIENTS], members, strict=True):
                    rows.append(
                        {
                            "rho": float(rho),
                            "rep": rep,
                            "subgroup": label,
                            "method": method,
                            "n": int(mask.sum()),
                            "mse": float(error[mask].mean()),
                            "sign_correct": float(right[mask].mean()),
                            "true_ite_sd": float(truth[mask].std()),
                            "true_share_positive": float((truth[mask] > 0).mean()),
                        }
                    )
    return pd.DataFrame(rows)


def summarize_continuous_simulation(runs: pd.DataFrame) -> pd.DataFrame:
    """Average the repetitions: RMSE and sign accuracy with Monte Carlo standard errors."""
    grouped = runs.groupby(["subgroup", "method", "rho"], sort=False)
    out = grouped.agg(
        n_repetitions=("rep", "size"),
        n=("n", "mean"),
        mse=("mse", "mean"),
        mse_mc_se=("mse", "sem"),
        sign_correct=("sign_correct", "mean"),
        sign_correct_mc_se=("sign_correct", "sem"),
        true_ite_sd=("true_ite_sd", "mean"),
        true_share_positive=("true_share_positive", "mean"),
    ).reset_index()
    out["rmse"] = np.sqrt(out["mse"])
    # Delta method for the square root.
    out["rmse_mc_se"] = out["mse_mc_se"] / (2.0 * out["rmse"])
    return out


def gaussian_mse(rho: ArrayLike, sd_treated: float, sd_control: float) -> dict[str, FloatArray]:
    """Large-sample MSE of the two guesses when both margins are Gaussian.

    The CATE guess misses by the whole spread of the effect,
    ``Var(ITE) = sd1^2 + sd0^2 - 2 rho sd1 sd0``. Rank preservation replaces the
    other world's score by the own one, which costs ``2 (1 - rho) sd0^2`` for a
    treated patient and ``2 (1 - rho) sd1^2`` for a control; with equal arms the
    average is ``(1 - rho) (sd1^2 + sd0^2)``. The gap is ``rho (sd1 - sd0)^2``.
    """
    rho = np.asarray(rho, dtype=float)
    return {
        METHODS[0]: ((1.0 - rho) * (sd_treated**2 + sd_control**2))[()],
        METHODS[1]: (sd_treated**2 + sd_control**2 - 2.0 * rho * sd_treated * sd_control)[()],
    }
