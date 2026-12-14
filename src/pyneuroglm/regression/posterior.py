"""
Posterior objectives and fitting routines.

Provides helpers to compose log-likelihoods with Gaussian priors and
fit GLMs via damped Newton-Cholesky optimization, returning MAP weights
and Laplace posterior uncertainty.
"""

from collections.abc import Callable
from typing import Any
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from . import nonlinearity, likelihood, prior, optim


def poisson(w, X, y, Cinv, nlfun, inds):
    """
    Compute the log-posterior, gradient, and Hessian for a Poisson GLM with Gaussian prior.

    Parameters
    ----------
    w : array-like
        Regression weights.
    X : array-like
        Design matrix.
    y : array-like
        Observed counts.
    Cinv : array-like
        Inverse covariance matrix for the Gaussian prior.
    nlfun : callable
        Nonlinearity function.
    inds : array-like
        Array of indices to subset the data for computation.

    Returns
    -------
    L : float
        Log-posterior.
    dL : numpy.ndarray
        Gradient of the log-posterior.
    ddL : numpy.ndarray
        Hessian of the log-posterior.
    """
    L, dL, ddL = likelihood.poisson(w, X, y, nlfun, inds)
    P, dP, ddP = prior.gaussian_zero_mean_inv(w, Cinv)
    return L + P, dL + dP, ddL + ddP


def bernoulli(w, X, y, Cinv, inds):
    """
    Compute the Bernoulli log-posterior with Gaussian prior (not implemented).

    Parameters
    ----------
    w : array-like
        Regression weights.
    X : array-like
        Design matrix.
    y : array-like
        Observed binary outcomes.
    Cinv : array-like
        Inverse covariance matrix for the Gaussian prior.
    inds : array-like
        Indices selecting rows of `X` and `y` to include.

    Returns
    -------
    tuple[float, numpy.ndarray, numpy.ndarray]
        Tuple containing the log-posterior, gradient, and Hessian.

    Raises
    ------
    NotImplementedError
        This function is not implemented.
    """
    raise NotImplementedError


def get_posterior_function(dist) -> Callable:
    """
    Get a posterior function for the specified distribution.

    Parameters
    ----------
    dist : str
        Distribution name ("poisson", ...).

    Returns
    -------
    callable
        Posterior function for the specified distribution.

    Raises
    ------
    NotImplementedError
        If the distribution is not supported.
    """
    match dist:
        case "poisson":
            nlfun = nonlinearity.exp
            return lambda w, X, y, Cinv, inds: poisson(w, X, y, Cinv, nlfun, inds)
        case _:
            raise NotImplementedError(f"{dist=}")
        # case "bernoulli":
        # return lambda w, X, y, Cinv, inds: bernoulli_neg_log_posterior(
        #     w, X, y, Cinv, inds
        # )


def get_likelihood_function(dist, **kwargs):
    """
    Get a likelihood function for the specified distribution.

    Parameters
    ----------
    dist : str
        Distribution name ("poisson", ...).
    **kwargs
        Additional keyword arguments.

    Returns
    -------
    callable
        Likelihood function for the specified distribution.

    Raises
    ------
    NotImplementedError
        If the distribution is not supported.
    """
    match dist:
        case "poisson":
            nlfun = nonlinearity.exp
            return lambda w, X, y, Cinv, inds: likelihood.poisson(w, X, y, nlfun, inds)
        case _:
            raise NotImplementedError(f"{dist=}")


def initialize_lstsq(X, y, Cinv, cvfolds=None):
    """
    Initialize weights using least squares.

    Parameters
    ----------
    X : array-like
        Design matrix.
    y : array-like
        Response vector.
    Cinv : array-like
        Inverse covariance matrix for the prior.
    cvfolds : any, optional
        Cross-validation folds (not implemented).

    Returns
    -------
    numpy.ndarray
        Initial weights.

    Raises
    ------
    NotImplementedError
        If cross-validation is requested.
    """
    if cvfolds is None:
        w0 = np.linalg.lstsq(X.T @ X + Cinv, X.T @ y)[0]
    else:
        raise NotImplementedError
    return w0


def initialize_zero(X, y, Cinv, cvfolds=None, bias=True, nlin=None):
    """
    Initialize weights using zeros or mean for bias.

    Parameters
    ----------
    X : array-like
        Design matrix.
    y : array-like
        Response vector.
    Cinv : array-like
        Inverse covariance matrix for the prior.
    cvfolds : any, optional
        Cross-validation folds (not implemented).
    bias : bool, optional
        If True, initialize the first weight as the mean of y (optionally
        transformed by `nlin`).
    nlin : callable or None, optional
        Link function (e.g., ``np.log`` for Poisson) applied to ``mean(y)`` to
        map the expected response onto the linear predictor scale.

    Returns
    -------
    numpy.ndarray
        Initial weights.
    """
    w = np.zeros(X.shape[1])
    if bias and X.shape[1] > 0:
        w0 = float(np.mean(y))
        if nlin is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                w0_trans = nlin(w0)
            if not np.isfinite(w0_trans):
                w0_trans = nlin(max(w0, 1e-10))
            w0 = w0_trans
        w[0] = w0
    return w


def _newton_cholesky(
    obj: optim.Objective,
    w0: np.ndarray,
    args: tuple,
    gtol: float = 1e-6,
    max_iter: int = 100,
) -> tuple[np.ndarray, bool]:
    """
    Minimize a smooth convex objective using damped Newton-Cholesky.

    Solves :math:`H p = -g` via Cholesky factorization with Levenberg-Marquardt
    damping if :math:`H` is not positive definite, followed by Armijo
    backtracking line search.

    Parameters
    ----------
    obj : optim.Objective
        Objective wrapper returning value, gradient, and Hessian.
    w0 : numpy.ndarray of shape (p,)
        Initial parameter vector.
    args : tuple
        Extra positional arguments forwarded to `obj`.
    gtol : float, default=1e-6
        Infinity-norm gradient convergence tolerance.
    max_iter : int, default=100
        Maximum number of Newton iterations.

    Returns
    -------
    w : numpy.ndarray of shape (p,)
        Optimized parameter vector.
    converged : bool
        Whether the optimality criteria were satisfied.
    """
    w = np.asarray(w0, dtype=float).copy()
    p_dim = w.shape[0]
    eye = np.eye(p_dim)
    c1 = 1e-4

    for _ in range(max_iter):
        f = float(obj.function(w, *args))
        g = np.asarray(obj.gradient(w, *args), dtype=float)
        H = np.asarray(obj.hessian(w, *args), dtype=float)

        g_inf = float(np.max(np.abs(g))) if p_dim > 0 else 0.0
        if g_inf <= gtol:
            return w, True

        H_sym = 0.5 * (H + H.T)
        # Solve H p = -g via Cholesky; add adaptive diagonal damping if H is not SPD
        p = None
        try:
            c, lower = cho_factor(H_sym)
            p = cho_solve((c, lower), -g)
        except np.linalg.LinAlgError:
            diag_scale = max(float(np.max(np.abs(np.diag(H_sym)))), 1.0)
            reg = 1e-8 * diag_scale
            for _ in range(12):
                try:
                    c, lower = cho_factor(H_sym + reg * eye)
                    p = cho_solve((c, lower), -g)
                    break
                except np.linalg.LinAlgError:
                    reg *= 10.0

        if p is None or not np.all(np.isfinite(p)):
            p = -g

        g_dot_p = float(np.dot(g, p))
        if g_dot_p >= 0.0:
            p = -g
            g_dot_p = -float(np.dot(g, g))

        newton_dec = 0.5 * (-g_dot_p)
        f_scale = max(1.0, abs(f))

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        while step >= 1e-12:
            w_new = w + step * p
            f_new = float(obj.function(w_new, *args))
            if np.isfinite(f_new) and f_new <= f + c1 * step * g_dot_p:
                w = w_new
                accepted = True
                break
            step *= 0.5

        if not accepted:
            # At float64 precision floor where f(w) - f(w + step*p) cannot be resolved
            if newton_dec <= 1e-11 * f_scale or g_inf <= 1e-5:
                return w, True
            return w, False

    g_final = np.asarray(obj.gradient(w, *args), dtype=float)
    return w, bool(p_dim == 0 or np.max(np.abs(g_final)) <= gtol)


def get_posterior_weights(
    X,
    y,
    Cinv,
    dist="poisson",
    cvfolds=None,
    initialize=initialize_lstsq,
    init_kwargs=None,
):
    """
    Maximize the posterior and return MAP weights, standard deviations, and inverse Hessian.

    Parameters
    ----------
    X : array-like
        Design matrix.
    y : array-like
        Response vector.
    Cinv : array-like
        Inverse covariance matrix for the prior.
    dist : str, optional
        Distribution name ("poisson", ...).
    cvfolds : any, optional
        Cross-validation folds (not implemented).
    initialize : callable, optional
        Initialization function.
    init_kwargs : dict or None, optional
        Additional keyword arguments for initialization.

    Returns
    -------
    w : numpy.ndarray
        MAP weights.
    sd : numpy.ndarray
        Marginal posterior standard deviations (Laplace approximation).
    invH : numpy.ndarray
        Inverse negative Hessian at the MAP weights (approximate posterior covariance).

    Raises
    ------
    NotImplementedError
        If cross-validation is requested.
    """
    if cvfolds is None:
        if init_kwargs is None:
            init_kwargs = {}
        w0 = initialize(X, y, Cinv, cvfolds, **init_kwargs)
        args = (X, y, Cinv, np.arange(len(y)))
        obj = get_posterior_function(dist)
        obj = optim.Objective(obj, flip_sign=True)

        # Guard against non-finite initial evaluations (e.g., exp(X @ w0) overflow
        # when linear least squares is used on large Poisson counts)
        f0 = obj.function(w0, *args)
        g0 = obj.gradient(w0, *args)
        h0 = obj.hessian(w0, *args)
        if not np.isfinite(f0) or not np.all(np.isfinite(g0)) or not np.all(np.isfinite(h0)):
            warnings.warn(
                "Initial weights produced non-finite objective, gradient, or Hessian; "
                "falling back to safe zero initialization."
            )
            fallback_nlin = np.log if dist == "poisson" else None
            has_bias = X.shape[1] > 0 and bool(np.all(X[:, 0] == 1.0))
            w0 = initialize_zero(X, y, Cinv, cvfolds, bias=has_bias, nlin=fallback_nlin)

        w, converged = _newton_cholesky(obj, w0, args, gtol=1e-6)
        if not converged:
            warnings.warn("Optimization did not converge")
        H: Any = obj.hessian(w, *args)  # negative Hessian
        H_sym = 0.5 * (H + H.T)
        try:
            c, lower = cho_factor(H_sym)
            invH = cho_solve((c, lower), np.eye(H_sym.shape[0]))
            invH = 0.5 * (invH + invH.T)
            sd = np.sqrt(np.maximum(invH.diagonal(), 0.0))
        except np.linalg.LinAlgError as e:
            warnings.warn(f"Hessian inversion failed: {e}")
            invH = np.full(H.shape, np.nan)
            sd = np.full(H.shape[0], np.nan)
    else:
        raise NotImplementedError

    return w, sd, invH
