"""Gaussian copula linking the two potential outcomes.

The copula parameter ``rho`` is the only quantity the data cannot identify.
This module has no dependency on the rest of the package so that it can be
imported on its own.

Orientation: a high uniform ``U_t`` means a good outcome, for both the binary
case, ``Y(t) = 1{U_t > 1 - p_t}``, and the continuous case, ``Y(t) = F_t^{-1}(U_t)``.
By the radial symmetry of the Gaussian copula,
``P(Y(1)=1, Y(0)=1) = C_rho(p1, p0)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]

# Gauss-Legendre rule used for the bivariate normal integral below.
_GL_ORDER = 96
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(_GL_ORDER)


def gaussian_copula_cdf(u: ArrayLike, v: ArrayLike, rho: ArrayLike) -> FloatArray:
    """Gaussian copula ``C_rho(u, v) = Phi_2(Phi^{-1}(u), Phi^{-1}(v); rho)``.

    Uses Plackett's identity, ``dC/drho = phi_2(a, b; rho)``, integrated from
    independence with the substitution ``rho = sin(theta)``:

        C_rho(u, v) = u v + (1 / 2 pi) * int_0^{asin(rho)}
                      exp(-(a^2 + b^2 - 2 a b sin(theta)) / (2 cos^2(theta))) d theta

    The cases ``rho = +1`` (``min(u, v)``) and ``rho = -1`` (``max(0, u + v - 1)``)
    are returned analytically.
    """
    u_arr, v_arr, rho_arr = np.broadcast_arrays(
        np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.asarray(rho, dtype=float)
    )
    if np.any((u_arr < 0) | (u_arr > 1) | (v_arr < 0) | (v_arr > 1)):
        raise ValueError("u and v must lie in [0, 1]")
    if np.any((rho_arr < -1) | (rho_arr > 1)):
        raise ValueError("rho must lie in [-1, 1]")

    frechet_lower = np.maximum(0.0, u_arr + v_arr - 1.0)
    frechet_upper = np.minimum(u_arr, v_arr)

    # Margins equal to 0 or 1 have closed forms; keep them out of the integral.
    degenerate = (u_arr == 0) | (u_arr == 1) | (v_arr == 0) | (v_arr == 1)
    a = norm.ppf(np.where(degenerate, 0.5, u_arr))
    b = norm.ppf(np.where(degenerate, 0.5, v_arr))

    theta_max = np.arcsin(np.clip(rho_arr, -1.0, 1.0))
    theta = 0.5 * theta_max[..., None] * (_GL_NODES + 1.0)
    sin_t = np.sin(theta)
    cos2_t = np.cos(theta) ** 2
    a_, b_ = a[..., None], b[..., None]
    integrand = np.exp(-(a_**2 + b_**2 - 2.0 * a_ * b_ * sin_t) / (2.0 * cos2_t))
    integral = 0.5 * theta_max * np.sum(_GL_WEIGHTS * integrand, axis=-1)
    out = u_arr * v_arr + integral / (2.0 * np.pi)

    out = np.clip(out, frechet_lower, frechet_upper)
    out = np.where(rho_arr == 1.0, frechet_upper, out)
    out = np.where(rho_arr == -1.0, frechet_lower, out)
    # With a margin at 0 or 1 both Frechet bounds coincide with the exact value.
    out = np.where(degenerate, frechet_upper, out)
    return out[()]


def pns_rho(p1: ArrayLike, p0: ArrayLike, rho: ArrayLike) -> FloatArray:
    """PNS under the Gaussian copula: ``p1 - C_rho(p1, p0)``; decreasing in rho."""
    return (np.asarray(p1, dtype=float) - gaussian_copula_cdf(p1, p0, rho))[()]


def harm_rho(p1: ArrayLike, p0: ArrayLike, rho: ArrayLike) -> FloatArray:
    """Harm under the Gaussian copula: ``p0 - C_rho(p1, p0)``; decreasing in rho."""
    return (np.asarray(p0, dtype=float) - gaussian_copula_cdf(p1, p0, rho))[()]


def sample_copula_uniforms(
    n: int, rho: float, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Draw ``n`` pairs ``(U1, U0)`` from the Gaussian copula with parameter rho.

    The comonotone (``rho = 1``) and countermonotone (``rho = -1``) cases are
    constructed exactly rather than approached as a limit.
    """
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    z1 = rng.standard_normal(n)
    if rho == 1.0:
        z0 = z1
    elif rho == -1.0:
        z0 = -z1
    else:
        z0 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    return norm.cdf(z1), norm.cdf(z0)


def binary_potential_outcomes(
    u1: ArrayLike, u0: ArrayLike, p1: ArrayLike, p0: ArrayLike
) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
    """Map copula uniforms to binary potential outcomes with margins p1 and p0."""
    y1 = (np.asarray(u1) > 1.0 - np.asarray(p1)).astype(np.int8)
    y0 = (np.asarray(u0) > 1.0 - np.asarray(p0)).astype(np.int8)
    return y1, y0
