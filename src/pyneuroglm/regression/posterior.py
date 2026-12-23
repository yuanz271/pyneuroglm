"""
Posterior objectives and fitting routines.

Provides helpers to compose log-likelihoods with Gaussian priors and
fit GLMs via damped Newton-Cholesky optimization, returning MAP weights
and Laplace posterior uncertainty.
"""

from collections.abc import Callable
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

from . import likelihood, nonlinearity, prior


def poisson(w, X, y, Cinv, nlfun=nonlinearity.exp, inds=None, include_logdet=True):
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
    nlfun : callable, default=nonlinearity.exp
        Inverse link (nonlinearity) function.
    inds : array-like or None, optional
        Array of indices to subset the data for computation. If None, use all rows.
    include_logdet : bool, default=True
        Whether to include the prior pseudo-log-determinant in the returned
        log-posterior value.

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
    P, dP, ddP = prior.gaussian_zero_mean_inv(w, Cinv, include_logdet=include_logdet)
    return L + P, dL + dP, ddL + ddP


def get_posterior_function(dist) -> Callable:
    """
    Get a posterior function for the specified distribution.

    Parameters
    ----------
    dist : str
        Distribution name ("poisson").

    Returns
    -------
    callable
        Posterior function ``(w, X, y, Cinv, inds) -> (L, dL, ddL)``.

    Raises
    ------
    NotImplementedError
        If the distribution is not supported.
    """
    match dist:
        case "poisson":
            return lambda w, X, y, Cinv, inds=None: poisson(
                w, X, y, Cinv, nonlinearity.exp, inds
            )
        case _:
            raise NotImplementedError(f"{dist=}")


def initialize_lstsq(X, y, Cinv, cvfolds=None):
    r"""
    Initialize weights using regularized least squares via stacked QR/SVD.

    Solves :math:`\min_w \|Xw - y\|_2^2 + w^\top C^{-1} w` by factoring the
    symmetric positive semidefinite precision matrix :math:`C^{-1} = R^\top R`
    and solving the augmented linear least-squares system rather than forming
    normal equations :math:`X^\top X + C^{-1}`, avoiding squaring the condition
    number of :math:`X`.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Design matrix.
    y : array-like of shape (n_samples,)
        Response vector.
    Cinv : array-like of shape (n_features, n_features)
        Symmetric positive semidefinite inverse covariance matrix for the prior.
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
    ValueError
        If `Cinv` has incompatible shape, is not symmetric, or is not positive
        semidefinite.
    """
    if cvfolds is not None:
        raise NotImplementedError

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Cinv = np.asarray(Cinv, dtype=float)

    if Cinv.ndim != 2 or Cinv.shape[0] != Cinv.shape[1] or Cinv.shape[0] != X.shape[1]:
        raise ValueError(
            f"Cinv must be square matching X.shape[1]={X.shape[1]}, got {Cinv.shape}."
        )
    if Cinv.shape[0] > 0 and not np.allclose(Cinv, Cinv.T, rtol=1e-8, atol=1e-10):
        raise ValueError("Precision matrix Cinv must be symmetric.")

    if Cinv.shape[0] == 0:
        return np.linalg.lstsq(X, y, rcond=None)[0]

    Cinv_sym = 0.5 * (Cinv + Cinv.T)
    eigvals, eigvecs = np.linalg.eigh(Cinv_sym)
    scale = float(np.max(np.abs(eigvals)))
    tol = max(Cinv_sym.shape) * np.finfo(float).eps * scale
    if np.any(eigvals < -tol):
        raise ValueError("Precision matrix Cinv must be positive semidefinite.")

    pos = eigvals > tol
    if np.any(pos):
        R = np.sqrt(eigvals[pos])[:, None] * eigvecs[:, pos].T
        A = np.vstack([X, R])
        b = np.concatenate([y, np.zeros((R.shape[0],) + y.shape[1:], dtype=float)], axis=0)
    else:
        A = X
        b = y

    return np.linalg.lstsq(A, b, rcond=None)[0]


def initialize_zero(X, y, Cinv, cvfolds=None, bias=True, nlin=None):
    """
    Initialize weights using zeros or transformed mean for bias.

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
        If True, initialize the first weight as the mean of `y` (optionally
        transformed by `nlin`).
    nlin : callable or None, optional
        Link function (e.g., ``np.log`` for Poisson) applied to ``mean(y)`` to
        map the expected response onto the linear predictor scale.

    Returns
    -------
    numpy.ndarray
        Initial weights.

    Raises
    ------
    NotImplementedError
        If cross-validation is requested.
    """
    if cvfolds is not None:
        raise NotImplementedError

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


def _solve_newton_step(H_sym: NDArray, g: NDArray) -> tuple[NDArray, bool]:
    """
    Compute a descent direction for ``H_sym @ p = -g`` via Cholesky.

    Falls back to adaptive Levenberg-Marquardt damping if `H_sym` is not
    strictly positive definite, and finally to steepest descent ``-g``.

    Returns
    -------
    p : numpy.ndarray
        Descent direction.
    is_exact_newton : bool
        True only when `p` came from an undamped Cholesky solve of `H_sym`.
    """
    try:
        c, lower = cho_factor(H_sym)
        p = cho_solve((c, lower), -g)
        if np.all(np.isfinite(p)) and float(np.dot(g, p)) < 0.0:
            return p, True
    except np.linalg.LinAlgError:
        pass

    eye = np.eye(H_sym.shape[0])
    reg = 1e-8 * max(float(np.max(np.abs(np.diag(H_sym)))), 1.0)
    for _ in range(12):
        try:
            c, lower = cho_factor(H_sym + reg * eye)
            p = cho_solve((c, lower), -g)
            if np.all(np.isfinite(p)) and float(np.dot(g, p)) < 0.0:
                return p, False
        except np.linalg.LinAlgError:
            pass
        reg *= 10.0

    return -g, False


def _armijo_backtrack(
    eval_f: Callable[[NDArray], float],
    w: NDArray,
    f: float,
    p: NDArray,
    g_dot_p: float,
    c1: float = 1e-4,
) -> tuple[NDArray, bool]:
    """Perform Armijo backtracking line search along descent direction `p`."""
    step = 1.0
    while step >= 1e-12:
        w_new = w + step * p
        f_new = float(eval_f(w_new))
        if np.isfinite(f_new) and f_new <= f + c1 * step * g_dot_p:
            return w_new, True
        step *= 0.5
    return w, False


def _newton_cholesky(
    eval_fgh: Callable[[NDArray], tuple[float, NDArray, NDArray]],
    w0: NDArray,
    eval_f: Callable[[NDArray], float] | None = None,
    gtol: float = 1e-6,
    max_iter: int = 100,
) -> tuple[NDArray, NDArray, bool]:
    """
    Minimize a smooth convex objective using damped Newton-Cholesky.

    Parameters
    ----------
    eval_fgh : callable
        Function mapping ``w -> (f, g, H)`` (value, gradient, Hessian).
    w0 : numpy.ndarray of shape (p,)
        Initial parameter vector.
    eval_f : callable or None, optional
        Optional fast value-only evaluator ``w -> f`` used during Armijo
        backtracking. Defaults to ``lambda w: eval_fgh(w)[0]``.
    gtol : float, default=1e-6
        Infinity-norm gradient convergence tolerance.
    max_iter : int, default=100
        Maximum number of Newton iterations.

    Returns
    -------
    w : numpy.ndarray of shape (p,)
        Optimized parameter vector.
    H : numpy.ndarray of shape (p, p)
        Hessian evaluated at `w`.
    converged : bool
        Whether the optimality criteria were satisfied.
    """
    w = np.asarray(w0, dtype=float).copy()
    if eval_f is None:
        eval_f = lambda x: float(eval_fgh(x)[0])  # noqa: E731

    f, g, H = eval_fgh(w)
    g = np.asarray(g, dtype=float)
    H = np.asarray(H, dtype=float)

    for _ in range(max_iter):
        g_inf = float(np.max(np.abs(g))) if w.size > 0 else 0.0
        if g_inf <= gtol:
            return w, H, True

        H_sym = 0.5 * (H + H.T)
        p, is_exact_newton = _solve_newton_step(H_sym, g)
        g_dot_p = float(np.dot(g, p))
        newton_dec = 0.5 * (-g_dot_p)

        w_next, accepted = _armijo_backtrack(eval_f, w, float(f), p, g_dot_p)
        if not accepted:
            f_scale = max(1.0, abs(float(f)))
            converged = (is_exact_newton and newton_dec <= 1e-11 * f_scale) or g_inf <= 1e-5
            return w, H, converged

        w = w_next
        f, g, H = eval_fgh(w)
        g = np.asarray(g, dtype=float)
        H = np.asarray(H, dtype=float)

    g_inf = float(np.max(np.abs(g))) if w.size > 0 else 0.0
    return w, H, g_inf <= gtol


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
        Distribution name ("poisson").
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
        If `dist` is unsupported or cross-validation is requested.
    """
    if cvfolds is not None:
        raise NotImplementedError
    if dist != "poisson":
        raise NotImplementedError(f"{dist=}")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Cinv = np.asarray(Cinv, dtype=float)

    init_kwargs = {} if init_kwargs is None else init_kwargs
    w0 = initialize(X, y, Cinv, cvfolds, **init_kwargs)

    # Optimize negative log-posterior without recomputing constant log|Cinv|_+
    def eval_fgh(w):
        L, dL, ddL = poisson(w, X, y, Cinv, nonlinearity.exp, inds=None, include_logdet=False)
        return -L, -dL, -ddL

    def eval_f(w):
        L = likelihood.poisson_exp_loglik(X @ w, y)
        P = -0.5 * float(np.inner(w, Cinv @ w))
        return -(L + P)

    f0, g0, h0 = eval_fgh(w0)
    if not np.isfinite(f0) or not np.all(np.isfinite(g0)) or not np.all(np.isfinite(h0)):
        warnings.warn(
            "Initial weights produced non-finite objective, gradient, or Hessian; "
            "falling back to safe zero initialization."
        )
        has_bias = X.shape[1] > 0 and bool(np.all(X[:, 0] == 1.0))
        w0 = initialize_zero(X, y, Cinv, cvfolds, bias=has_bias, nlin=np.log)

    w, H, converged = _newton_cholesky(eval_fgh, w0, eval_f=eval_f, gtol=1e-6)
    if not converged:
        warnings.warn("Optimization did not converge")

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

    return w, sd, invH
