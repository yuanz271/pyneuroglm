"""Tests for pyneuroglm.regression.posterior."""

import numpy as np
import pytest

from pyneuroglm.regression.posterior import (
    _newton_cholesky,
    get_posterior_weights,
    initialize_lstsq,
)
from pyneuroglm.regression.posterior import poisson as poisson_posterior
from pyneuroglm.regression.prior import none_Cinv, ridge_Cinv


def _neg_poisson_posterior(X, y, Cinv):
    """Build a negative log-posterior (f, g, H) callable for testing."""

    def eval_fgh(w):
        L, dL, ddL = poisson_posterior(w, X, y, Cinv, include_logdet=False)
        return -L, -dL, -ddL

    return eval_fgh


def test_newton_cholesky_handles_collinear_singular_hessian():
    """LM damping handles singular Hessians (collinear features with zero prior)."""
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((120, 1))
    X = np.hstack([np.ones((120, 1)), x0, x0])
    y = rng.poisson(np.exp(0.2 + 0.4 * x0.ravel()))
    Cinv = none_Cinv(0.0, X.shape[1])

    eval_fgh = _neg_poisson_posterior(X, y, Cinv)
    w, _, converged = _newton_cholesky(eval_fgh, np.zeros(X.shape[1]), gtol=1e-6)

    assert converged
    assert np.all(np.isfinite(w))
    assert np.max(np.abs(eval_fgh(w)[1])) < 1e-5

    # get_posterior_weights should warn on singular covariance inversion and return NaN cov
    with pytest.warns(UserWarning, match="Hessian inversion failed"):
        w_fit, sd, invH = get_posterior_weights(X, y, Cinv)
    assert np.all(np.isfinite(w_fit))
    assert np.all(np.isnan(sd))
    assert np.all(np.isnan(invH))


def test_newton_cholesky_reports_non_convergence_when_max_iter_exhausted():
    """_newton_cholesky returns converged=False when max_iter is insufficient."""
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(100), rng.standard_normal((100, 3))])
    y = rng.poisson(np.exp(0.5 + X[:, 1:] @ np.array([0.8, -0.6, 0.5])))
    Cinv = ridge_Cinv(1.0, X.shape[1], intercept_prepended=True)

    eval_fgh = _neg_poisson_posterior(X, y, Cinv)
    _, _, converged = _newton_cholesky(eval_fgh, np.zeros(X.shape[1]), gtol=1e-8, max_iter=1)

    assert not converged


def test_newton_cholesky_steepest_descent_fallback_does_not_falsely_converge():
    """Steepest-descent fallback must not use Newton-decrement floor to report convergence."""

    def bad_hessian_obj(w):
        # Huge constant offset with non-zero gradient and non-decreasing objective on any step,
        # plus an indefinite Hessian that forces the steepest-descent fallback.
        val = 1e12 if np.all(w == 0.0) else 1e12 + 1.0
        grad = np.array([1e-2])
        hess = np.array([[-1e20]])
        return val, grad, hess

    _, _, converged = _newton_cholesky(bad_hessian_obj, np.zeros(1), gtol=1e-6)

    assert not converged


def test_initialize_lstsq_handles_ill_conditioned_design_matrix():
    """Stacked QR/SVD avoids squaring cond(X) on a Lauchli-like design matrix."""
    eps = 1e-8  # eps^2 = 1e-16 < float64 machine epsilon, so X.T @ X loses rank
    X = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]])
    w_true = np.array([1.0, 2.0])
    y = X @ w_true

    w_est = initialize_lstsq(X, y, np.zeros((2, 2)))
    assert np.allclose(w_est, w_true, rtol=1e-6, atol=1e-6)

    # Weak nonzero PSD prior exercises the stacked [X; R] path under ill-conditioning
    w_est_reg = initialize_lstsq(X, y, np.diag([0.0, 1e-24]))
    assert np.allclose(w_est_reg, w_true, rtol=1e-6, atol=1e-6)


def test_initialize_lstsq_matches_normal_equations_for_psd_prior():
    """Stacked QR/SVD matches normal equations for general symmetric PSD Cinv."""
    rng = np.random.default_rng(42)
    X = np.column_stack([np.ones(80), rng.standard_normal((80, 4))])
    y = rng.standard_normal(80)

    # Rank-deficient non-diagonal symmetric PSD prior (unpenalized intercept at index 0)
    A = rng.standard_normal((3, 4))
    Cinv = np.zeros((5, 5))
    Cinv[1:, 1:] = A.T @ A

    w_qr = initialize_lstsq(X, y, Cinv)
    w_ne = np.linalg.solve(X.T @ X + Cinv, X.T @ y)
    assert np.allclose(w_qr, w_ne, rtol=1e-12, atol=1e-12)


def test_initialize_lstsq_validates_cinv():
    """initialize_lstsq rejects wrong-shape, asymmetric, or indefinite Cinv."""
    X = np.ones((10, 2))
    y = np.ones(10)

    with pytest.raises(ValueError, match="square matching"):
        initialize_lstsq(X, y, np.eye(3))
    with pytest.raises(ValueError, match="symmetric"):
        initialize_lstsq(X, y, np.array([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="positive semidefinite"):
        initialize_lstsq(X, y, np.diag([1.0, -0.5]))
