"""Tests for pyneuroglm.regression.likelihood."""

import numpy as np
import pytest

from pyneuroglm.regression.likelihood import poisson as poisson_loglik
from pyneuroglm.regression.nonlinearity import exp as exp_nonlinearity

TOL_LOGLIK = 1e-8
TOL_GRADIENT = 1e-8
TOL_HESSIAN = 1e-7


class TestPoissonLikelihoodParity:
    """Poisson likelihood parity tests against MATLAB reference implementation."""

    @pytest.fixture
    def data(self, matlab_regression_data):
        return matlab_regression_data

    def test_likelihood_at_zero_weights(self, data, reference_poisson_negloglik):
        """Verify likelihood, gradient, and Hessian parity at w = 0."""
        X, y = data
        w = np.zeros(X.shape[1])

        L_ref, dL_ref, H_ref = reference_poisson_negloglik(w, X, y)
        L_py, dL_py, H_py = poisson_loglik(w, X, y, exp_nonlinearity)

        assert np.isclose(L_py, -L_ref, rtol=1e-12, atol=TOL_LOGLIK)
        assert np.allclose(dL_py, -dL_ref, rtol=1e-12, atol=TOL_GRADIENT)
        assert np.allclose(H_py, -H_ref, rtol=1e-12, atol=TOL_HESSIAN)

    def test_likelihood_at_random_weights(self, data, reference_poisson_negloglik):
        """Verify parity at random (small) weights."""
        X, y = data
        rng = np.random.default_rng(42)
        w = rng.standard_normal(X.shape[1]) * 0.01

        L_ref, dL_ref, H_ref = reference_poisson_negloglik(w, X, y)
        L_py, dL_py, H_py = poisson_loglik(w, X, y, exp_nonlinearity)

        assert np.isclose(L_py, -L_ref, rtol=1e-12, atol=TOL_LOGLIK)
        assert np.allclose(dL_py, -dL_ref, rtol=1e-12, atol=TOL_GRADIENT)
        assert np.allclose(H_py, -H_ref, rtol=1e-12, atol=TOL_HESSIAN)

    def test_gradient_finite_difference(self, data):
        """Verify gradient via central finite differences."""
        X, y = data
        w = np.zeros(X.shape[1])

        _, dL, _ = poisson_loglik(w, X, y, exp_nonlinearity)

        eps = 1e-6
        dL_fd = np.zeros_like(w)
        for i in range(len(w)):
            w_plus = w.copy(); w_plus[i] += eps
            w_minus = w.copy(); w_minus[i] -= eps
            L_plus = poisson_loglik(w_plus, X, y, exp_nonlinearity)[0]
            L_minus = poisson_loglik(w_minus, X, y, exp_nonlinearity)[0]
            dL_fd[i] = (L_plus - L_minus) / (2 * eps)

        rel_diff = np.max(np.abs(dL - dL_fd)) / (np.max(np.abs(dL)) + 1e-10)
        assert rel_diff < 1e-4

    def test_hessian_finite_difference(self, data):
        """Verify Hessian via finite differences on gradient (subset of entries)."""
        X, y = data
        w = np.zeros(X.shape[1])

        _, _, H = poisson_loglik(w, X, y, exp_nonlinearity)

        eps = 1e-6
        check = list(range(min(10, len(w))))
        max_diff = 0.0
        for i in check:
            w_plus = w.copy(); w_plus[i] += eps
            w_minus = w.copy(); w_minus[i] -= eps
            dL_plus = poisson_loglik(w_plus, X, y, exp_nonlinearity)[1]
            dL_minus = poisson_loglik(w_minus, X, y, exp_nonlinearity)[1]
            H_fd_row = (dL_plus - dL_minus) / (2 * eps)
            for j in check:
                max_diff = max(max_diff, abs(H[i, j] - H_fd_row[j]))

        assert max_diff < 1e-3


@pytest.mark.parametrize("eta_val", [-800.0, -400.0, -37.0, 0.0, 360.0, 700.0])
def test_poisson_canonical_exp_numerical_stability(eta_val):
    """Canonical exp link stays finite, accurate, and concave across extreme eta."""
    X = np.array([[1.0], [1.0]])
    y = np.array([0.0, 1.0])
    w = np.array([eta_val])

    L, dL, H = poisson_loglik(w, X, y, exp_nonlinearity)

    lam = np.exp(eta_val)
    assert np.isfinite(L)
    assert np.all(np.isfinite(dL))
    assert np.all(np.isfinite(H))
    assert np.isclose(L, eta_val - 2.0 * lam, rtol=1e-12, atol=1e-12)
    assert np.isclose(dL[0], 1.0 - 2.0 * lam, rtol=1e-12, atol=1e-12)
    assert H[0, 0] <= 0.0
    assert np.isclose(H[0, 0], -2.0 * lam, rtol=1e-12, atol=0.0)


def test_poisson_general_inverse_link_stability():
    """General inverse link path avoids premature dlam**2 overflow and matches exact derivatives."""

    def softplus_link(eta):
        # Smooth positive non-canonical link: f(eta) = log(1 + exp(eta))
        f = np.logaddexp(0.0, eta)
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))
        df = sig
        ddf = sig * (1.0 - sig)
        return f, df, ddf

    rng = np.random.default_rng(7)
    X = rng.standard_normal((50, 3))
    w = np.array([0.3, -0.5, 0.2])
    f, _, _ = softplus_link(X @ w)
    y = rng.poisson(f)

    _, dL, H = poisson_loglik(w, X, y, softplus_link)

    eps = 1e-6
    for i in range(len(w)):
        wp = w.copy()
        wm = w.copy()
        wp[i] += eps
        wm[i] -= eps
        Lp, dLp, _ = poisson_loglik(wp, X, y, softplus_link)
        Lm, dLm, _ = poisson_loglik(wm, X, y, softplus_link)
        assert np.isclose(dL[i], (Lp - Lm) / (2 * eps), rtol=1e-5, atol=1e-6)
        assert np.allclose(H[i], (dLp - dLm) / (2 * eps), rtol=1e-4, atol=1e-5)

    # Custom exp wrapper going through the general path must not overflow at eta=360
    def custom_exp(eta):
        lam = np.exp(eta)
        return lam, lam, lam

    X1 = np.array([[1.0], [1.0]])
    y1 = np.array([0.0, 1.0])
    _, _, H_gen = poisson_loglik(np.array([360.0]), X1, y1, custom_exp)
    assert np.all(np.isfinite(H_gen))
    assert np.isclose(H_gen[0, 0], -2.0 * np.exp(360.0), rtol=1e-12)


def test_poisson_rejects_negative_counts():
    """Poisson log-likelihood must reject negative y values."""
    X = np.ones((5, 1))
    y = np.array([0.0, 1.0, -1.0, 2.0, 0.0])
    with pytest.raises(ValueError, match="non-negative"):
        poisson_loglik(np.zeros(1), X, y, exp_nonlinearity)
