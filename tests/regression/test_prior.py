"""Tests for pyneuroglm.regression.prior."""

import numpy as np
import pytest

from pyneuroglm.regression.prior import ridge_Cinv, gaussian_zero_mean_inv


def test_ridge_cinv():
    """Verify ridge_Cinv produces rho * I and zeros out intercept when requested."""
    rho = 2.5
    nx = 10

    # Without intercept
    Cinv = ridge_Cinv(rho, nx)
    assert np.allclose(Cinv, rho * np.eye(nx))

    # With intercept
    Cinv = ridge_Cinv(rho, nx, intercept_prepended=True)
    assert Cinv[0, 0] == 0
    assert np.allclose(np.diag(Cinv)[1:], rho)


def test_ridge_cinv_rejects_negative_rho():
    """ridge_Cinv must reject negative regularization strength."""
    with pytest.raises(ValueError, match="non-negative"):
        ridge_Cinv(-1.0, 5)


def test_gaussian_prior_parity():
    """Verify gaussian_zero_mean_inv matches MATLAB quadratic term and adds logdet by default."""
    rng = np.random.default_rng(789)
    nx = 15
    rho = 1.5
    w = rng.standard_normal(nx)
    Cinv = ridge_Cinv(rho, nx)

    # Raw quadratic term matches MATLAB sign convention
    P_quad, dP_quad, ddP_quad = gaussian_zero_mean_inv(w, Cinv, include_logdet=False)
    p_matlab = 0.5 * w @ Cinv @ w
    assert np.isclose(P_quad, -p_matlab, atol=1e-10)
    assert np.allclose(dP_quad, -Cinv @ w, atol=1e-10)
    assert np.allclose(ddP_quad, -Cinv, atol=1e-10)

    # Default includes +0.5 * log|Cinv|_+
    P_norm, dP_norm, ddP_norm = gaussian_zero_mean_inv(w, Cinv)
    expected_logdet = 0.5 * nx * np.log(rho)
    assert np.isclose(P_norm, -p_matlab + expected_logdet, atol=1e-10)
    assert np.allclose(dP_norm, dP_quad, atol=1e-10)
    assert np.allclose(ddP_norm, ddP_quad, atol=1e-10)


def test_gaussian_prior_pseudo_logdet_with_unpenalized_intercept():
    """Unpenalized intercept (Cinv[0, 0] == 0) uses pseudo-determinant over penalized dims."""
    w = np.array([2.0, 0.5, -0.5, 1.0])
    rho = 3.0
    Cinv = ridge_Cinv(rho, len(w), intercept_prepended=True)

    P, _, _ = gaussian_zero_mean_inv(w, Cinv)
    expected = -0.5 * w @ Cinv @ w + 0.5 * (len(w) - 1) * np.log(rho)
    assert np.isclose(P, expected, atol=1e-10)


def test_gaussian_prior_rejects_indefinite_cinv():
    """gaussian_zero_mean_inv must reject precision matrices with negative eigenvalues."""
    w = np.ones(2)
    Cinv = np.diag([1.0, -2.0])
    with pytest.raises(ValueError, match="positive semidefinite"):
        gaussian_zero_mean_inv(w, Cinv)

    # Even tiny negative-definite precision matrices must be rejected
    with pytest.raises(ValueError, match="positive semidefinite"):
        gaussian_zero_mean_inv(np.zeros(5), -1e-16 * np.eye(5))


def test_gaussian_prior_tiny_alpha_continuity():
    """Very small positive alpha must keep +0.5*p*log(alpha) without jumping to 0."""
    w = np.zeros(5)
    for alpha in [1e-14, 1e-16, 1e-30]:
        P, _, _ = gaussian_zero_mean_inv(w, alpha * np.eye(5))
        assert np.isclose(P, 0.5 * 5 * np.log(alpha), rtol=1e-12)

    # Zero precision matrix adds 0.0 log-determinant
    P_zero, _, _ = gaussian_zero_mean_inv(w, np.zeros((5, 5)))
    assert P_zero == 0.0


def test_gaussian_prior_rejects_asymmetric_cinv():
    """gaussian_zero_mean_inv must reject non-symmetric precision matrices."""
    w = np.array([1.0, 2.0])
    Cinv_asym = np.array([[2.0, 1.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="symmetric"):
        gaussian_zero_mean_inv(w, Cinv_asym)
