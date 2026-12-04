"""Breakdown points of individual-level conclusions and the plausible range of rho.

Binary case: PN (was the treatment necessary for this good outcome?) and PS
(would the treatment have rescued this bad outcome?) as functions of the copula
parameter rho, and the threshold ``rho_c`` at which the verdict flips.

Continuous case: for each patient, given the own observed value, the probability
of benefit as a function of rho and the point ``rho*`` where the verdict "benefit
more likely than not" flips.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from ite_bounds import copula, level1, rank

FloatArray = NDArray[np.float64]

_BISECTION_STEPS = 60


def pn_rho(p1: ArrayLike, p0: ArrayLike, rho: ArrayLike) -> FloatArray:
    """PN(rho) = P(Y(0)=0 | Y(1)=1) = PNS(rho) / p1; decreasing in rho."""
    return (copula.pns_rho(p1, p0, rho) / np.asarray(p1, dtype=float))[()]


def ps_rho(p1: ArrayLike, p0: ArrayLike, rho: ArrayLike) -> FloatArray:
    """PS(rho) = P(Y(1)=1 | Y(0)=0) = PNS(rho) / (1 - p0); decreasing in rho."""
    return (copula.pns_rho(p1, p0, rho) / (1.0 - np.asarray(p0, dtype=float)))[()]


def rho_threshold(
    p1: ArrayLike, p0: ArrayLike, kind: str = "pn", threshold: float = 0.5
) -> FloatArray:
    """Breakdown point ``rho_c``: the largest rho with PN(rho) >= threshold (or PS).

    Because PN and PS decrease in rho, the conclusion "more likely than not"
    holds exactly for ``rho <= rho_c``. Conventions for the two boundary cases:

    * ``rho_c = 1``   the conclusion holds for every rho (PN(1) >= threshold);
    * ``rho_c = nan`` the conclusion holds for no rho (PN(-1) < threshold).
    """
    if kind not in ("pn", "ps"):
        raise ValueError("kind must be 'pn' or 'ps'")
    curve = pn_rho if kind == "pn" else ps_rho
    p1_arr, p0_arr = np.broadcast_arrays(np.asarray(p1, float), np.asarray(p0, float))
    low = np.full(p1_arr.shape, -1.0)
    high = np.full(p1_arr.shape, 1.0)
    # Invariant: curve(low) >= threshold > curve(high) wherever the root is interior.
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (low + high)
        above = curve(p1_arr, p0_arr, mid) >= threshold
        low = np.where(above, mid, low)
        high = np.where(above, high, mid)
    out = 0.5 * (low + high)
    out = np.where(curve(p1_arr, p0_arr, 1.0) >= threshold, 1.0, out)
    out = np.where(curve(p1_arr, p0_arr, -1.0) < threshold, np.nan, out)
    return out[()]


def classify_against_range(rho_c: ArrayLike, r_upper: ArrayLike) -> NDArray[np.str_]:
    """Where a decreasing-in-rho conclusion holds on the plausible range [0, r].

    ``whole range``  it holds for every rho in [0, r]   (rho_c >= r)
    ``part``         it holds on [0, rho_c] only        (0 <= rho_c < r)
    ``nowhere``      it fails on all of [0, r]          (rho_c < 0 or never holds)
    """
    rho_c = np.asarray(rho_c, dtype=float)
    r_upper = np.asarray(r_upper, dtype=float)
    out = np.where(rho_c >= r_upper, "whole range", np.where(rho_c >= 0, "part", "nowhere"))
    return np.where(np.isnan(rho_c), "nowhere", out)[()]


def proportional_error_variance(values: ArrayLike, cv: float) -> float:
    """Average measurement-error variance of counts with a proportional error.

    If measured = true * (1 + e) with sd(e) = cv, the mean error variance is
    ``cv^2 * E[true^2]`` and ``E[measured^2] = (1 + cv^2) * E[true^2]``, hence
    ``sigma_e^2 = cv^2 / (1 + cv^2) * mean(measured^2)``.
    """
    if cv < 0:
        raise ValueError("cv must be non-negative")
    measured = np.asarray(values, dtype=float)
    return float(cv**2 / (1.0 + cv**2) * np.mean(measured**2))


def reliability(error_variance: ArrayLike, outcome_variance: ArrayLike) -> FloatArray:
    """Share of the outcome variance that is not measurement error: ``1 - s2e / Var``."""
    return (1.0 - np.asarray(error_variance, float) / np.asarray(outcome_variance, float))[()]


def plausible_rho_upper(reliability_treated: float, reliability_control: float) -> float:
    """Upper end ``r`` of the plausible range of rho for one subgroup.

    With measured outcome = biological response + error, and errors independent
    across the two potential worlds, Cauchy-Schwarz gives
    ``corr(Y(1), Y(0)) <= sqrt(r_1 * r_0)``: the geometric mean of the two arms'
    reliabilities. A negative reliability means the assumed error variance exceeds
    the observed outcome variance, which the model cannot accommodate.
    """
    if reliability_treated < 0 or reliability_control < 0:
        raise ValueError("negative reliability: error variance exceeds outcome variance")
    return float(np.sqrt(reliability_treated * reliability_control))


def plausible_rho_upper_from_moments(
    var_delta_treated: ArrayLike,
    var_delta_control: ArrayLike,
    mean_sq_count_treated: ArrayLike,
    mean_sq_count_control: ArrayLike,
    cv: float,
) -> FloatArray:
    """Vectorized ``r`` from arm-level moments; ``nan`` where a reliability is negative.

    Same definition as :func:`plausible_rho_upper` combined with
    :func:`proportional_error_variance`, written on moments so that it can be
    evaluated on every bootstrap resample at once.
    """
    factor = cv**2 / (1.0 + cv**2)
    rel_treated = 1.0 - factor * np.asarray(mean_sq_count_treated, float) / np.asarray(
        var_delta_treated, float
    )
    rel_control = 1.0 - factor * np.asarray(mean_sq_count_control, float) / np.asarray(
        var_delta_control, float
    )
    valid = (rel_treated >= 0) & (rel_control >= 0)
    product = np.where(valid, rel_treated * rel_control, np.nan)
    return np.sqrt(product)[()]


# Sentinel placed below -1 so that "holds for no rho" sorts before every real rho_c.
_NO_RHO = -2.0


def range_share(rho_c: ArrayLike, r_upper: ArrayLike) -> FloatArray:
    """Share of the plausible range [0, r] on which a decreasing-in-rho verdict holds.

    The verdict holds for ``rho <= rho_c``, so the share is ``clip(rho_c, 0, r) / r``;
    it is 0 when the verdict holds for no rho and 1 when ``rho_c >= r``.
    """
    rho_c = np.asarray(rho_c, dtype=float)
    r_upper = np.asarray(r_upper, dtype=float)
    held = np.clip(np.where(np.isnan(rho_c), _NO_RHO, rho_c), 0.0, r_upper)
    return (held / r_upper)[()]


def threshold_interval(boot_rho_c: FloatArray, level: float) -> tuple[FloatArray, FloatArray]:
    """Percentile interval for ``rho_c`` that respects its two boundary cases.

    Resamples where the verdict holds for no rho (``nan``) are ordered below
    ``-1`` instead of being dropped, and no interpolation is used, so the limits
    are always values that occurred. A limit of ``nan`` means "holds for no rho";
    a limit of ``1`` means "holds for every rho".
    """
    alpha = (1.0 - level) / 2.0
    filled = np.where(np.isnan(boot_rho_c), _NO_RHO, boot_rho_c)
    lower, upper = np.quantile(filled, [alpha, 1.0 - alpha], axis=0, method="inverted_cdf")
    return np.where(lower < -1.0, np.nan, lower), np.where(upper < -1.0, np.nan, upper)


def plausible_range_table(
    frame: pd.DataFrame,
    indices: NDArray[np.int64],
    candidates: list[dict],
    level: float,
    outcome: str = "delta",
    count: str = "cd420",
) -> tuple[pd.DataFrame, dict[str, FloatArray]]:
    """``r`` per subgroup for each measurement-error CV, with bootstrap intervals.

    ``candidates`` is a list of ``{"role": ..., "cv": ...}``. Returns the table and,
    per role, the ``(n_resamples, n_subgroups)`` array of resampled ``r`` values.
    Raises if a point estimate has a negative reliability.
    """
    codes = frame["subgroup"].cat.codes.to_numpy()
    labels = [str(c) for c in frame["subgroup"].cat.categories]
    n_groups = len(labels)
    treated = frame["T"].to_numpy()
    n1 = np.array([np.sum((codes == g) & (treated == 1)) for g in range(n_groups)])
    n0 = np.array([np.sum((codes == g) & (treated == 0)) for g in range(n_groups)])
    y = frame[outcome].to_numpy(dtype=float)
    c = frame[count].to_numpy(dtype=float)

    def r_for(idx: NDArray[np.int64] | None, cv: float) -> FloatArray:
        m1, m0 = level1.arm_means(y, treated, codes, n_groups, idx)
        s1, s0 = level1.arm_means(y**2, treated, codes, n_groups, idx)
        c1, c0 = level1.arm_means(c**2, treated, codes, n_groups, idx)
        var1 = (s1 - m1**2) * n1 / (n1 - 1.0)
        var0 = (s0 - m0**2) * n0 / (n0 - 1.0)
        return plausible_rho_upper_from_moments(var1, var0, c1, c0, cv)

    table = pd.DataFrame({"subgroup": labels})
    boot_by_role: dict[str, FloatArray] = {}
    alpha = (1.0 - level) / 2.0
    for candidate in candidates:
        role, cv = candidate["role"], candidate["cv"]
        point = r_for(None, cv)[0]
        if np.any(np.isnan(point)):
            raise RuntimeError(f"negative reliability for CV {cv}: stop and report")
        boot = r_for(indices, cv)
        table[f"r_{role}"] = point
        table[f"r_{role}_lo"] = np.nanquantile(boot, alpha, axis=0)
        table[f"r_{role}_hi"] = np.nanquantile(boot, 1.0 - alpha, axis=0)
        table[f"r_{role}_boot_invalid_share"] = np.isnan(boot).mean(axis=0)
        boot_by_role[role] = boot
    return table, boot_by_role


def binary_breakdown_table(
    p1: FloatArray,
    p0: FloatArray,
    p1_boot: FloatArray,
    p0_boot: FloatArray,
    labels: list[str],
    ranges: pd.DataFrame,
    range_boot: dict[str, FloatArray],
    threshold: float,
    level: float,
) -> pd.DataFrame:
    """``rho_c`` for PN and PS per group, read against each plausible range.

    The first ``len(ranges)`` groups are the subgroups that have a plausible
    range; any further group (the pooled sample) gets ``rho_c`` only.
    """
    n_sub = len(ranges)
    roles = list(range_boot)
    out = pd.DataFrame({"subgroup": labels, "p1": p1, "p0": p0})

    def padded(values: ArrayLike, fill: object = np.nan) -> np.ndarray:
        column = np.full(len(labels), fill, dtype=object if isinstance(fill, str) else float)
        column[:n_sub] = values
        return column

    for kind, curve in (("pn", pn_rho), ("ps", ps_rho)):
        point = rho_threshold(p1, p0, kind, threshold)
        boot = rho_threshold(p1_boot, p0_boot, kind, threshold)
        lower, upper = threshold_interval(boot, level)
        out[f"{kind}_at_rho_minus1"] = curve(p1, p0, -1.0)
        out[f"{kind}_at_rho_0"] = curve(p1, p0, 0.0)
        out[f"{kind}_at_rho_1"] = curve(p1, p0, 1.0)
        out[f"{kind}_rho_c"] = point
        out[f"{kind}_rho_c_lo"] = lower
        out[f"{kind}_rho_c_hi"] = upper
        # Verdicts that do not depend on rho follow from the Tian-Pearl bounds alone.
        out[f"{kind}_settled_by_bounds"] = np.isnan(point) | (point >= 1.0)
        out[f"{kind}_boot_share_every_rho"] = (boot == 1.0).mean(axis=0)
        out[f"{kind}_boot_share_no_rho"] = np.isnan(boot).mean(axis=0)
        for role in roles:
            r_point = ranges[f"r_{role}"].to_numpy()
            out[f"{kind}_class_{role}"] = padded(
                classify_against_range(point[:n_sub], r_point), fill=""
            )
            out[f"{kind}_range_share_{role}"] = padded(range_share(point[:n_sub], r_point))
            # Sampling uncertainty: rho_c and r are both recomputed on each resample.
            boot_share = range_share(boot[:, :n_sub], range_boot[role])
            alpha = (1.0 - level) / 2.0
            out[f"{kind}_range_share_{role}_lo"] = padded(np.nanquantile(boot_share, alpha, axis=0))
            out[f"{kind}_range_share_{role}_hi"] = padded(
                np.nanquantile(boot_share, 1.0 - alpha, axis=0)
            )
            boot_classes = classify_against_range(boot[:, :n_sub], range_boot[role])
            for name in ("whole range", "part", "nowhere"):
                out[f"{kind}_boot_share_{name.replace(' ', '_')}_{role}"] = padded(
                    (boot_classes == name).mean(axis=0)
                )
    for role in roles:
        for suffix in ("", "_lo", "_hi"):
            out[f"r_{role}{suffix}"] = padded(ranges[f"r_{role}{suffix}"].to_numpy())
    return out


def binary_curves(
    p1: FloatArray,
    p0: FloatArray,
    p1_boot: FloatArray,
    p0_boot: FloatArray,
    labels: list[str],
    rho: FloatArray,
    level: float,
) -> pd.DataFrame:
    """Analytic PNS, PN and PS curves in rho with pointwise bootstrap bands."""
    curves = {"pns": copula.pns_rho, "pn": pn_rho, "ps": ps_rho}
    frames = []
    for g, label in enumerate(labels):
        block = pd.DataFrame({"subgroup": label, "rho": rho})
        for name, curve in curves.items():
            block[name] = curve(p1[g], p0[g], rho)
            boot = curve(p1_boot[:, g][:, None], p0_boot[:, g][:, None], rho[None, :])
            block[f"{name}_lo"], block[f"{name}_hi"] = level1.percentile_interval(boot, level)
        frames.append(block)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Continuous outcome: per-patient probability of benefit and breakdown point.
#
# Latent scores. For a patient with observed value y, let ``own`` be the normal
# score of y in the patient's own arm and ``other`` the normal score of y in the
# other arm's distribution. Under the Gaussian copula:
#
#   treated: benefit <=> Y(0) < y <=> Z0 < other, with Z0 | Z1 = own ~ N(rho own, 1 - rho^2)
#   control: benefit <=> Y(1) > y <=> Z1 > other, with Z1 | Z0 = own ~ N(rho own, 1 - rho^2)
# ---------------------------------------------------------------------------


def benefit_probability(
    own: ArrayLike, other: ArrayLike, rho: ArrayLike, treated: ArrayLike
) -> FloatArray:
    """P(ITE > 0 | own observed value, rho) for treated and control patients.

    Treated: ``Phi((other - rho own) / sqrt(1 - rho^2))``; control: one minus it.
    At ``rho = +1`` or ``-1`` the limit is used: 1, 0, or 0.5 on an exact tie.
    """
    own, other, rho, treated = np.broadcast_arrays(
        np.asarray(own, float),
        np.asarray(other, float),
        np.asarray(rho, float),
        np.asarray(treated, bool),
    )
    gap = other - rho * own
    interior = np.abs(rho) < 1.0
    scale = np.sqrt(np.where(interior, 1.0 - rho**2, 1.0))
    below = norm.cdf(gap / scale)
    limit = np.where(gap > 0, 1.0, np.where(gap < 0, 0.0, 0.5))
    below = np.where(interior, below, limit)
    return np.where(treated, below, 1.0 - below)[()]


def verdict_terms(
    own: ArrayLike, other: ArrayLike, treated: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Intercept ``c`` and slope ``d`` such that benefit is more likely iff ``c + rho d >= 0``.

    With the 0.5 threshold the verdict is linear in rho: for a treated patient
    ``other - rho own >= 0`` (c = other, d = -own); for a control patient
    ``rho own - other >= 0`` (c = -other, d = own).
    """
    own = np.asarray(own, dtype=float)
    other = np.asarray(other, dtype=float)
    treated = np.asarray(treated, dtype=bool)
    return np.where(treated, other, -other), np.where(treated, -own, own)


def rho_star(c: ArrayLike, d: ArrayLike) -> FloatArray:
    """Breakdown point of the continuous verdict: the root ``-c / d`` of ``c + rho d``.

    ``nan`` when ``d = 0`` (the verdict does not depend on rho). For a treated
    patient this is ``a / z``; for a control patient ``a1 / z0``. The verdict holds
    for ``rho <= rho*`` when ``d < 0`` and for ``rho >= rho*`` when ``d > 0``.
    """
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d == 0, np.nan, -c / np.where(d == 0, 1.0, d))[()]


def linear_interval_share(
    c: ArrayLike, d: ArrayLike, lower: ArrayLike, upper: ArrayLike
) -> FloatArray:
    """Share of the range [lower, upper] of rho on which ``c + rho d >= 0`` holds.

    ``nan`` where the range is empty (``upper <= lower``). Because the verdict is
    linear in rho, it holds on the whole range exactly when it holds at both ends.
    """
    c, d, lower, upper = np.broadcast_arrays(
        np.asarray(c, float),
        np.asarray(d, float),
        np.asarray(lower, float),
        np.asarray(upper, float),
    )
    root = rho_star(c, d)
    root = np.where(np.isnan(root), 0.0, root)
    clipped = np.clip(root, lower, np.maximum(lower, upper))
    held_low = clipped - lower  # d < 0: holds on [lower, root]
    held_high = upper - clipped  # d > 0: holds on [root, upper]
    width = upper - lower
    constant = np.where(c >= 0, width, 0.0)
    held = np.where(d < 0, held_low, np.where(d > 0, held_high, constant))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(width > 0, held / np.where(width > 0, width, 1.0), np.nan)[()]


def linear_range_share(c: ArrayLike, d: ArrayLike, r_upper: ArrayLike) -> FloatArray:
    """Share of the plausible range [0, r] on which ``c + rho d >= 0`` holds."""
    return linear_interval_share(c, d, 0.0, r_upper)


def benefit_probability_range(
    own: ArrayLike, other: ArrayLike, treated: ArrayLike, lower: ArrayLike, upper: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Smallest and largest P(ITE > 0 | own value, rho) over rho in [lower, upper].

    The probability is ``Phi(g)`` (treated) or ``1 - Phi(g)`` (control), with
    ``g(rho) = (other - rho own) / sqrt(1 - rho^2)``. Its derivative has the sign of
    ``rho other - own``, so ``g`` has a single critical point, ``rho = own / other``;
    the extremes are therefore at the two ends or at that point, and are exact.
    """
    own, other, treated, lower, upper = np.broadcast_arrays(
        np.asarray(own, float),
        np.asarray(other, float),
        np.asarray(treated, bool),
        np.asarray(lower, float),
        np.asarray(upper, float),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        critical = np.where(other != 0, own / np.where(other != 0, other, 1.0), np.nan)
    inside = (critical > lower) & (critical < upper)
    candidates = [
        benefit_probability(own, other, lower, treated),
        benefit_probability(own, other, upper, treated),
    ]
    at_critical = benefit_probability(own, other, np.where(inside, critical, lower), treated)
    candidates.append(at_critical)
    stacked = np.stack(candidates)
    return stacked.min(axis=0)[()], stacked.max(axis=0)[()]


def holds_for_every_rho(c: ArrayLike, d: ArrayLike) -> NDArray[np.bool_]:
    """True when the verdict holds for all rho in [-1, 1], i.e. ``c >= |d|``."""
    return (np.asarray(c, float) >= np.abs(np.asarray(d, float)))[()]


def share_class(share: ArrayLike) -> NDArray[np.str_]:
    """Robustness class from the share of the plausible range: whole, part or nowhere."""
    share = np.asarray(share, dtype=float)
    return np.where(share >= 1.0, "whole range", np.where(share > 0.0, "part", "nowhere"))[()]


def continuous_scores(y_treated: ArrayLike, y_control: ArrayLike) -> dict[str, FloatArray]:
    """Normal scores of every patient in the own arm and in the other arm, one group.

    Own-arm scores use mid-ranks; other-arm scores use the clipped mid-distribution
    function, so no score is infinite.
    """
    y_treated = np.asarray(y_treated, dtype=float)
    y_control = np.asarray(y_control, dtype=float)
    own_quantile = np.concatenate(
        [rank.mid_rank_quantiles(y_treated), rank.mid_rank_quantiles(y_control)]
    )
    other_quantile = np.concatenate(
        [rank.mid_ecdf(y_control, y_treated), rank.mid_ecdf(y_treated, y_control)]
    )
    treated = np.concatenate(
        [np.ones(y_treated.size, dtype=bool), np.zeros(y_control.size, dtype=bool)]
    )
    return {
        "treated": treated,
        "own_quantile": own_quantile,
        "other_quantile": other_quantile,
        "own": norm.ppf(own_quantile),
        "other": norm.ppf(other_quantile),
    }


def implied_pearson(
    y_treated: ArrayLike, y_control: ArrayLike, rho: float, normals: tuple[FloatArray, FloatArray]
) -> float:
    """Pearson correlation of the two potential outcomes under a Gaussian copula.

    Margins are the empirical distributions (Hazen quantiles); ``normals`` is a
    pair of independent standard normal draws, reused across calls so that the
    result is a smooth function of rho.
    """
    z1, eps = normals
    z0 = rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * eps
    y1 = rank.hazen_quantile(y_treated, norm.cdf(z1))
    y0 = rank.hazen_quantile(y_control, norm.cdf(z0))
    return float(np.corrcoef(y1, y0)[0, 1])


def copula_rho_for_pearson(
    y_treated: ArrayLike,
    y_control: ArrayLike,
    pearson: float,
    normals: tuple[FloatArray, FloatArray],
) -> float:
    """Gaussian-copula rho whose implied Pearson correlation equals ``pearson``.

    The plausible range is derived on the Pearson scale; this translates its
    upper end to the copula scale for the actual margins. Returns ``nan`` if even
    rho = 1 cannot reach the requested correlation.
    """
    from scipy.optimize import brentq

    top = 1.0 - 1e-9
    if implied_pearson(y_treated, y_control, top, normals) < pearson:
        return float("nan")
    return float(
        brentq(lambda x: implied_pearson(y_treated, y_control, x, normals) - pearson, 0.0, top)
    )
