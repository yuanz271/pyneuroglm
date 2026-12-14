"""Tests for pyneuroglm.regression.posterior."""

import numpy as np
import pytest

from pyneuroglm.regression.posterior import (
    _newton_cholesky,
    get_posterior_weights,
    poisson as poisson_posterior,
)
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
