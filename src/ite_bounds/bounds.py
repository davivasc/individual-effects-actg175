"""Tian-Pearl bounds on probabilities of causation from experimental data.

Notation: ``p1 = P(Y(1) = 1)`` and ``p0 = P(Y(0) = 1)``, where ``Y = 1`` is the
good outcome. In a randomized trial these are the arm-specific event rates.
All functions are vectorized and accept scalars or arrays.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _as_probabilities(p1: ArrayLike, p0: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Broadcast two probability inputs and check they lie in [0, 1]."""
    a, b = np.broadcast_arrays(np.asarray(p1, dtype=float), np.asarray(p0, dtype=float))
    if np.any((a < 0) | (a > 1) | (b < 0) | (b > 1)):
        raise ValueError("p1 and p0 must lie in [0, 1]")
    return a, b


def cate(p1: ArrayLike, p0: ArrayLike) -> FloatArray:
    """Average effect ``tau = p1 - p0`` (also equal to PNS - Harm)."""
    a, b = _as_probabilities(p1, p0)
    return (a - b)[()]


def pns_bounds(p1: ArrayLike, p0: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Sharp bounds on PNS = P(Y(1)=1, Y(0)=0): the probability of benefit."""
    a, b = _as_probabilities(p1, p0)
    lower = np.maximum(0.0, a - b)
    upper = np.minimum(a, 1.0 - b)
    return lower[()], upper[()]


def harm_bounds(p1: ArrayLike, p0: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Sharp bounds on Harm = P(Y(1)=0, Y(0)=1): the probability of harm."""
    a, b = _as_probabilities(p1, p0)
    lower = np.maximum(0.0, b - a)
    upper = np.minimum(b, 1.0 - a)
    return lower[()], upper[()]


def bounds_width(p1: ArrayLike, p0: ArrayLike) -> FloatArray:
    """Width ``U - L`` of the identification interval (the nonID uncertainty).

    The same width applies to PNS and to Harm, and it does not depend on the
    sample size: ``U - L = min(p1, p0, 1 - p1, 1 - p0)``.
    """
    a, b = _as_probabilities(p1, p0)
    return np.minimum.reduce([a, b, 1.0 - a, 1.0 - b])[()]


def pn_bounds(p1: ArrayLike, p0: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Bounds on PN = P(Y(0)=0 | Y(1)=1): the PNS bounds divided by ``p1``."""
    a, b = _as_probabilities(p1, p0)
    if np.any(a <= 0):
        raise ValueError("PN is undefined when p1 = 0")
    lower, upper = pns_bounds(a, b)
    return (lower / a)[()], (upper / a)[()]


def ps_bounds(p1: ArrayLike, p0: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Bounds on PS = P(Y(1)=1 | Y(0)=0): the PNS bounds divided by ``1 - p0``."""
    a, b = _as_probabilities(p1, p0)
    if np.any(b >= 1):
        raise ValueError("PS is undefined when p0 = 1")
    lower, upper = pns_bounds(a, b)
    return (lower / (1.0 - b))[()], (upper / (1.0 - b))[()]
