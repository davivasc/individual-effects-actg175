"""Breakdown points of individual-level conclusions and the plausible range of rho.

Binary case: PN (was the treatment necessary for this good outcome?) and PS
(would the treatment have rescued this bad outcome?) as functions of the copula
parameter rho, and the threshold ``rho_c`` at which the verdict flips.
The continuous, per-patient breakdown points are added at M5.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ite_bounds import copula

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
