"""
Prior specifications for GLM weights.

This module provides simple Gaussian priors and helpers that return the
log-prior, its gradient, and Hessian in NumPy-friendly forms.
"""

import numpy as np


def none_Cinv(rho, nx):
    """
    Return a zero (no prior) inverse covariance matrix.

    Parameters
    ----------
    rho : float
        Regularization parameter (ignored).
    nx : int
        Number of parameters.

    Returns
    -------
    numpy.ndarray
        Zero matrix of shape (nx, nx).
    """
    return np.zeros((nx, nx))


def ridge_Cinv(rho, nx, intercept_prepended=False):
    """
    Return a ridge (L2) prior inverse covariance matrix.

    Parameters
    ----------
    rho : float
        Non-negative regularization parameter.
    nx : int
        Number of weights.
    intercept_prepended : bool, optional
        If True, do not regularize the first parameter (intercept).

    Returns
    -------
    numpy.ndarray
        Diagonal matrix of shape (nx, nx).

    Raises
    ------
    ValueError
        If `rho` is negative.
    """
    if rho < 0:
        raise ValueError(f"Regularization parameter rho must be non-negative, got {rho}.")

    d = np.ones(nx)
    if intercept_prepended and nx > 0:
        d[0] = 0

    return np.diag(d * rho)


def gaussian_zero_mean_inv(w, Cinv, include_logdet=True):
    r"""
    Evaluate the zero-mean Gaussian log-prior, gradient, and Hessian.

    Computes

    .. math::

        P(w) = -\tfrac{1}{2} w^\top C^{-1} w + \tfrac{1}{2} \log |C^{-1}|_+

    up to the hyperparameter-independent constant :math:`-\tfrac{k}{2}\log(2\pi)`,
    where :math:`|C^{-1}|_+` is the pseudo-determinant over the strictly positive
    eigenvalues of :math:`C^{-1}`. Using the pseudo-determinant handles partially
    improper priors such as an unpenalized intercept (``Cinv[0, 0] == 0``).

    Parameters
    ----------
    w : array-like of shape (m,)
        Parameter vector. If an intercept is included, it is expected at index 0
        with ``Cinv[0, 0] == 0`` when unpenalized.
    Cinv : array-like of shape (m, m)
        Symmetric positive semidefinite Gaussian precision (inverse covariance)
        matrix.
    include_logdet : bool, default=True
        If True, include the :math:`+\tfrac{1}{2} \log |C^{-1}|_+` normalizing
        term required for Empirical Bayes / hyperparameter comparison. Set to
        False to evaluate only the quadratic penalty :math:`-\tfrac{1}{2} w^\top C^{-1} w`.

    Returns
    -------
    P : float
        Log-prior (up to :math:`-\tfrac{k}{2}\log(2\pi)`).
    dP : numpy.ndarray of shape (m,)
        Gradient of the log-prior (:math:`-C^{-1} w`).
    ddP : numpy.ndarray of shape (m, m)
        Hessian of the log-prior (:math:`-C^{-1}`).

    Raises
    ------
    ValueError
        If `Cinv` is not square, does not match `len(w)`, or has negative
        eigenvalues when ``include_logdet=True``.
    """
    w = np.asarray(w, dtype=float)
    Cinv = np.asarray(Cinv, dtype=float)
    if Cinv.ndim != 2 or Cinv.shape[0] != Cinv.shape[1] or len(w) != Cinv.shape[0]:
        raise ValueError(
            "Unmatched size of weights and precision matrix: "
            f"len(w)={len(w)}, Cinv.shape={Cinv.shape}."
        )

    ddP = -Cinv
    dP = ddP @ w
    P = 0.5 * float(np.inner(w, dP))

    if include_logdet and Cinv.shape[0] > 0:
        Cinv_sym = 0.5 * (Cinv + Cinv.T)
        eigvals = np.linalg.eigvalsh(Cinv_sym)
        scale = max(float(np.max(np.abs(eigvals))), 1.0)
        tol = max(Cinv.shape) * np.finfo(float).eps * scale
        if np.any(eigvals < -tol):
            raise ValueError("Precision matrix Cinv must be positive semidefinite.")
        pos = eigvals[eigvals > tol]
        if pos.size > 0:
            P += 0.5 * float(np.sum(np.log(pos)))

    return P, dP, ddP
