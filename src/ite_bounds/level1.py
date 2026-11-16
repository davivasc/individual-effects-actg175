"""Level 1: subgroup effects and Tian-Pearl bounds with bootstrap intervals.

Nothing here assumes more than randomization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ite_bounds import bounds

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ALL_PATIENTS = "all patients"


def stratified_bootstrap_indices(
    strata: ArrayLike, n_resamples: int, rng: np.random.Generator
) -> IntArray:
    """Row indices of ``n_resamples`` bootstrap resamples, drawn within strata.

    Returns an array of shape ``(n_resamples, n)``. Position ``j`` of every
    resample holds a row from the same stratum as row ``j``, so stratum sizes,
    arm and subgroup membership are fixed across resamples.
    """
    codes = pd.factorize(np.asarray(strata))[0]
    indices = np.empty((n_resamples, codes.size), dtype=np.int64)
    for code in np.unique(codes):
        positions = np.flatnonzero(codes == code)
        indices[:, positions] = rng.choice(positions, size=(n_resamples, positions.size))
    return indices


def arm_means(
    values: ArrayLike,
    treated: ArrayLike,
    group_codes: ArrayLike,
    n_groups: int,
    indices: IntArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Mean of ``values`` by group in the treated and control arms.

    With ``indices`` from :func:`stratified_bootstrap_indices` the result has
    shape ``(n_resamples, n_groups)``; otherwise ``(1, n_groups)``.
    """
    values = np.asarray(values, dtype=float)
    treated = np.asarray(treated).astype(bool)
    group_codes = np.asarray(group_codes)
    if indices is None:
        indices = np.arange(values.size)[None, :]
    resampled = values[indices]
    mean_treated = np.empty((indices.shape[0], n_groups))
    mean_control = np.empty((indices.shape[0], n_groups))
    for g in range(n_groups):
        in_group = group_codes == g
        mean_treated[:, g] = resampled[:, in_group & treated].mean(axis=1)
        mean_control[:, g] = resampled[:, in_group & ~treated].mean(axis=1)
    return mean_treated, mean_control


def bound_estimates(p1: ArrayLike, p0: ArrayLike) -> dict[str, FloatArray]:
    """Plug-in effect and Tian-Pearl bounds from the two arm rates."""
    p1 = np.asarray(p1, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    pns_lower, pns_upper = bounds.pns_bounds(p1, p0)
    harm_lower, harm_upper = bounds.harm_bounds(p1, p0)
    return {
        "p1": p1,
        "p0": p0,
        "tau": p1 - p0,
        "pns_lower": pns_lower,
        "pns_upper": pns_upper,
        "harm_lower": harm_lower,
        "harm_upper": harm_upper,
        "width": bounds.bounds_width(p1, p0),
        # The second corner of the min/max formulas sits at p1 + p0 = 1.
        "corner_sum": p1 + p0 - 1.0,
    }


def percentile_interval(samples: FloatArray, level: float) -> tuple[FloatArray, FloatArray]:
    """Percentile bootstrap interval along the first axis."""
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha], axis=0)
    return lower, upper


def group_codes_with_overall(subgroup: pd.Series) -> tuple[list[IntArray], list[str]]:
    """Group codings for each subgroup plus a pooled 'all patients' group."""
    categories = [str(c) for c in subgroup.cat.categories]
    return [subgroup.cat.codes.to_numpy(), np.zeros(len(subgroup), dtype=np.int64)], categories


def binary_rates(
    frame: pd.DataFrame, outcome: str, indices: IntArray | None = None
) -> tuple[FloatArray, FloatArray, list[str]]:
    """Arm rates ``(p1, p0)`` for every subgroup and for all patients (last column)."""
    (codes, pooled), categories = group_codes_with_overall(frame["subgroup"])
    y, t = frame[outcome].to_numpy(), frame["T"].to_numpy()
    p1_g, p0_g = arm_means(y, t, codes, len(categories), indices)
    p1_all, p0_all = arm_means(y, t, pooled, 1, indices)
    labels = [*categories, ALL_PATIENTS]
    return np.hstack([p1_g, p1_all]), np.hstack([p0_g, p0_all]), labels


def level1_table(
    frame: pd.DataFrame, outcome: str, indices: IntArray, level: float = 0.95
) -> pd.DataFrame:
    """Point estimates and bootstrap intervals for a binary outcome, by subgroup.

    Adds the conservative interval for PNS and Harm, [lower CI limit of L,
    upper CI limit of U], and the corner flag: the bootstrap interval of
    ``p1 - p0`` or of ``p1 + p0 - 1`` contains zero, where the plug-in bounds are
    non-smooth and the percentile bootstrap can undercover.
    """
    p1, p0, labels = binary_rates(frame, outcome)
    p1_b, p0_b, _ = binary_rates(frame, outcome, indices)
    point = bound_estimates(p1[0], p0[0])
    boot = bound_estimates(p1_b, p0_b)

    table = pd.DataFrame({"subgroup": labels})
    sizes = frame.groupby("subgroup", observed=False)["T"].agg(
        n_treated="sum", n_control=lambda s: int((s == 0).sum())
    )
    table["n_control"] = [*sizes["n_control"], int((frame["T"] == 0).sum())]
    table["n_treated"] = [*sizes["n_treated"], int(frame["T"].sum())]
    for name, values in point.items():
        lower, upper = percentile_interval(boot[name], level)
        table[name] = values
        table[f"{name}_lo"] = lower
        table[f"{name}_hi"] = upper
    table["pns_conservative_lo"] = table["pns_lower_lo"]
    table["pns_conservative_hi"] = table["pns_upper_hi"]
    table["harm_conservative_lo"] = table["harm_lower_lo"]
    table["harm_conservative_hi"] = table["harm_upper_hi"]
    table["corner_tau"] = (table["tau_lo"] <= 0) & (table["tau_hi"] >= 0)
    table["corner_sum_flag"] = (table["corner_sum_lo"] <= 0) & (table["corner_sum_hi"] >= 0)
    table["near_corner"] = table["corner_tau"] | table["corner_sum_flag"]
    return table


def mean_difference_table(
    frame: pd.DataFrame, outcome: str, indices: IntArray, level: float = 0.95
) -> pd.DataFrame:
    """Arm means and their difference for a continuous outcome, by subgroup."""
    (codes, pooled), categories = group_codes_with_overall(frame["subgroup"])
    y, t = frame[outcome].to_numpy(), frame["T"].to_numpy()
    labels = [*categories, ALL_PATIENTS]

    def both(idx: IntArray | None) -> tuple[FloatArray, FloatArray]:
        m1_g, m0_g = arm_means(y, t, codes, len(categories), idx)
        m1_all, m0_all = arm_means(y, t, pooled, 1, idx)
        return np.hstack([m1_g, m1_all]), np.hstack([m0_g, m0_all])

    m1, m0 = both(None)
    m1_b, m0_b = both(indices)
    table = pd.DataFrame({"subgroup": labels})
    for name, values, boot in (
        ("mean_treated", m1[0], m1_b),
        ("mean_control", m0[0], m0_b),
        ("difference", m1[0] - m0[0], m1_b - m0_b),
    ):
        lower, upper = percentile_interval(boot, level)
        table[name] = values
        table[f"{name}_lo"] = lower
        table[f"{name}_hi"] = upper
    return table


def subgroup_effect_se(frame: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Difference in arm means per subgroup with its analytic standard error.

    ``se = sqrt(var_1 / n_1 + var_0 / n_0)`` with sample variances; this covers
    binary outcomes (difference in rates) and continuous ones alike.
    """
    rows = []
    for label, cell in frame.groupby("subgroup", observed=True):
        treated = cell.loc[cell["T"] == 1, outcome].to_numpy(dtype=float)
        control = cell.loc[cell["T"] == 0, outcome].to_numpy(dtype=float)
        se = np.sqrt(treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size)
        rows.append({"subgroup": str(label), "estimate": treated.mean() - control.mean(), "se": se})
    return pd.DataFrame(rows)


def cochran_q(estimates: ArrayLike, standard_errors: ArrayLike) -> dict[str, float]:
    """Cochran's Q test that several independent estimates share one true value.

    ``Q = sum w_g (est_g - pooled)^2`` with ``w_g = 1 / se_g^2``, compared with a
    chi-squared distribution on ``G - 1`` degrees of freedom.
    """
    from scipy.stats import chi2

    est = np.asarray(estimates, dtype=float)
    weights = 1.0 / np.asarray(standard_errors, dtype=float) ** 2
    pooled = float(np.sum(weights * est) / np.sum(weights))
    q = float(np.sum(weights * (est - pooled) ** 2))
    df = est.size - 1
    return {"q": q, "df": float(df), "p_value": float(chi2.sf(q, df)), "pooled": pooled}
