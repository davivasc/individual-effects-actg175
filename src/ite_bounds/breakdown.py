"""Breakdown points of individual-level conclusions and the plausible range of rho.

This file currently holds the plausible range only; PN, PS and the individual
breakdown points are added at M2 and M5.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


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
