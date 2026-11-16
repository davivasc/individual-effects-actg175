"""Empirical distribution helpers and the rank-preserved individual effect.

Conventions used everywhere in the project:

* a patient's own quantile is the mid-rank, ``(rank - 0.5) / n`` (average ranks
  for ties);
* quantile functions use the Hazen rule, ``np.quantile(..., method="hazen")``,
  which passes through the points ``((i - 0.5) / n, y_(i))`` and is therefore
  the inverse of the mid-rank at the sample points;
* a value from the other arm is located with the mid-distribution function,
  ``(n below + 0.5 * n equal) / n``, kept inside ``[0.5 / n, 1 - 0.5 / n]``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata

FloatArray = NDArray[np.float64]


def mid_rank_quantiles(values: ArrayLike) -> FloatArray:
    """Own-sample quantile of each value: ``(average rank - 0.5) / n``."""
    values = np.asarray(values, dtype=float)
    return (rankdata(values, method="average") - 0.5) / values.size


def mid_ecdf(sample: ArrayLike, y: ArrayLike) -> FloatArray:
    """Mid-distribution function of ``sample`` at ``y``, clipped away from 0 and 1."""
    sample = np.sort(np.asarray(sample, dtype=float))
    y = np.asarray(y, dtype=float)
    n = sample.size
    below = np.searchsorted(sample, y, side="left")
    below_or_equal = np.searchsorted(sample, y, side="right")
    value = (below + 0.5 * (below_or_equal - below)) / n
    return np.clip(value, 0.5 / n, 1.0 - 0.5 / n)


def hazen_quantile(sample: ArrayLike, q: ArrayLike) -> FloatArray:
    """Quantile function of ``sample`` with the Hazen rule."""
    return np.quantile(np.asarray(sample, dtype=float), q, method="hazen")


def rank_preserved_ite(y_treated: ArrayLike, y_control: ArrayLike) -> dict[str, FloatArray]:
    """Individual effects under rank preservation (rho = 1), within one group.

    A treated patient keeps the same quantile in the control distribution:
    ``Y_i(0) = F_0^{-1}(F_1(y_i))`` and ``ITE_i = y_i - Y_i(0)``. For a control
    patient, symmetrically, ``ITE_i = F_1^{-1}(F_0(y_i)) - y_i``.
    """
    y_treated = np.asarray(y_treated, dtype=float)
    y_control = np.asarray(y_control, dtype=float)
    q_treated = mid_rank_quantiles(y_treated)
    q_control = mid_rank_quantiles(y_control)
    counterfactual_treated = hazen_quantile(y_control, q_treated)
    counterfactual_control = hazen_quantile(y_treated, q_control)
    return {
        "quantile_treated": q_treated,
        "quantile_control": q_control,
        "counterfactual_treated": counterfactual_treated,
        "counterfactual_control": counterfactual_control,
        "ite_treated": y_treated - counterfactual_treated,
        "ite_control": counterfactual_control - y_control,
    }
