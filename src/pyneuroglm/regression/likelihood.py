"""
Likelihood functions for GLMs.

This module implements distribution-specific log-likelihoods and their
first and second derivatives for optimization-based fitting.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import xlogy

from . import nonlinearity


def poisson_exp_loglik(eta, y) -> float:
    r"""
    Compute the canonical exponential-link Poisson log-likelihood.

    Evaluates :math:`\sum_i (y_i \eta_i - e^{\eta_i})` (up to the constant
    :math:`-\sum_i \log(y_i!)`).

    Parameters
    ----------
    eta : array-like of shape (n,)
        Linear predictor :math:`X w`.
    y : array-like of shape (n,)
        Observed non-negative counts.

    Returns
    -------
    float
        Log-likelihood value.
    """
    with np.errstate(over="ignore"):
        lam = np.exp(eta)
    return float(np.dot(y, eta) - np.sum(lam))


def poisson(
    w, X, y, inverse_link=nonlinearity.exp, subset_inds=None
) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    r"""
    Compute the log-likelihood, gradient, and Hessian for a Poisson GLM.

    Parameters
    ----------
    w : array-like of shape (p,)
        Regression weights.
    X : array-like of shape (n, p)
        Design matrix.
    y : array-like of shape (n,)
        Observed non-negative counts.
    inverse_link : callable or None, default=nonlinearity.exp
        Inverse link function that returns ``(f, df, ddf)`` for input ``X @ w``.
        When ``None`` or :func:`pyneuroglm.regression.nonlinearity.exp`, the
        canonical exponential-link fast path is used.
    subset_inds : array-like or None, optional
        Indices to subset the data. If None, use all data.

    Returns
    -------
    L : float
        Log-likelihood (up to the constant :math:`-\sum_i \log(y_i!)`).
    dL : numpy.ndarray
        Gradient of the log-likelihood with respect to `w`.
    H : numpy.ndarray
        Hessian of the log-likelihood with respect to `w`.

    Raises
    ------
    ValueError
        If `y` contains negative values or if `inverse_link` produces negative rates.

    Notes
    -----
    When `inverse_link` is ``None`` or :func:`pyneuroglm.regression.nonlinearity.exp`,
    the canonical exponential-link identities (:math:`L = y^\top\eta - \sum e^\eta`,
    :math:`\nabla L = X^\top(y - \lambda)`, :math:`\nabla^2 L = -X^\top\mathrm{diag}(\lambda)X`)
    are used directly to prevent catastrophic cancellation, premature overflow in
    :math:`\dot{\lambda}^2`, and underflow sign flips.
    """
    if subset_inds is not None:
        X = X[subset_inds]
        y = y[subset_inds]

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    if np.any(y < 0):
        raise ValueError("Observed counts y must be non-negative.")

    eta = X @ w

    # Canonical exponential inverse link fast path (numerically exact & stable)
    if inverse_link is None or inverse_link is nonlinearity.exp:
        with np.errstate(over="ignore"):
            lam = np.exp(eta)
        L = float(np.dot(y, eta) - np.sum(lam))
        dL = X.T @ (y - lam)
        ddL = -(X.T * lam) @ X
        return L, dL, ddL

    lam, dlam, ddlam = inverse_link(eta)  # rate (lambda) and derivatives
    if np.any(lam < 0):
        raise ValueError("Inverse link function produced negative rates.")

    nz = lam > 0
    if np.any(y[~nz] > 0):
        p = X.shape[1]
        return -np.inf, np.full(p, np.nan), np.full((p, p), np.nan)

    L = float(np.sum(xlogy(y, lam)) - np.sum(lam))  # x*log(lam) = 0 when x = 0

    safe_lam = np.where(nz, lam, 1.0)
    ylam = np.where(nz, y / safe_lam, 0.0)
    d = (ylam - 1.0) * dlam
    dL = X.T @ d

    # Hessian diagonal: h = (y/lam - 1)*g'' - y*(g'/lam)^2
    # Form dlam/lam before squaring to avoid premature overflow/underflow
    dlam_over_lam = np.where(nz, dlam / safe_lam, 0.0)
    h = (ylam - 1.0) * ddlam - y * np.square(dlam_over_lam)
    ddL = (X.T * h) @ X

    return L, dL, ddL
