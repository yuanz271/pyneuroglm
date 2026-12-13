"""Tests for pyneuroglm.regression.empirical_bayes."""

import numpy as np
import pytest
from scipy.special import logsumexp

from pyneuroglm.regression.empirical_bayes import log_evidence
from pyneuroglm.regression.likelihood import poisson as poisson_loglik
from pyneuroglm.regression.nonlinearity import exp as exp_nlfun
from pyneuroglm.regression.posterior import get_posterior_weights, initialize_lstsq
from pyneuroglm.regression.prior import gaussian_zero_mean_inv
from pyneuroglm.regression.sklearn import BayesianGLMRegressor


def _gaussian_loglik_factory(X, y, sigma2):
    """Create log-likelihood function for Gaussian model (up to data-only constants)."""
    XtX = X.T @ X
    Xty = X.T @ y

    def loglik(w, *args):
        r = y - X @ w
        L = -0.5 / sigma2 * (r @ r)
        dL = (Xty - XtX @ w) / sigma2
        ddL = -XtX / sigma2
        return L, dL, ddL

    return loglik


@pytest.mark.parametrize(
    "seed, n, m, sigma2, alpha",
    [
        (0, 50, 4, 0.5, 2.0),
        (42, 200, 20, 1.0, 1.0),
        (123, 100, 8, 0.25, 50.0),
    ],
    ids=["small", "larger", "strong-prior"],
)
def test_laplace_exact_for_gaussian(seed, n, m, sigma2, alpha):
    """Laplace approximation matches exact normalized Gaussian marginal likelihood."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m))
    w_true = rng.standard_normal(m)
    y = X @ w_true + rng.standard_normal(n) * np.sqrt(sigma2)

    Cinv = alpha * np.eye(m)
    loglik = _gaussian_loglik_factory(X, y, sigma2)

    A = (X.T @ X) / sigma2 + Cinv
    b = (X.T @ y) / sigma2
    w_map = np.linalg.solve(A, b)

    # Exact marginal likelihood of y ~ N(0, sigma2 I + X C X^T) up to -n/2 log(2 pi sigma2)
    L_map = loglik(w_map)[0]
    quad_prior = -0.5 * float(w_map @ Cinv @ w_map)
    _, logdetCinv = np.linalg.slogdet(Cinv)
    _, logdetA = np.linalg.slogdet(A)
    logZ_exact = L_map + quad_prior + 0.5 * logdetCinv - 0.5 * logdetA

    logZ_code = log_evidence(
        param=w_map,
        hyperparam=Cinv,
        loglik=loglik,
        llargs=(),
        logprior=gaussian_zero_mean_inv,
        lpargs=(),
    )
    # Note: -(m/2)log(2pi) from prior cancels +(m/2)log(2pi) from Laplace integral
    assert np.isclose(logZ_code, logZ_exact, atol=1e-10)


@pytest.mark.parametrize(
    "seed, n, w_true, alpha, tol",
    [
        (0, 200, np.array([0.3]), 2.0, 0.05),
        (1, 300, np.array([0.5]), 0.5, 0.1),
        (2, 200, np.array([0.2]), 10.0, 0.05),
    ],
    ids=["moderate", "weak-prior", "strong-prior"],
)
def test_laplace_close_to_quadrature_poisson_1d(seed, n, w_true, alpha, tol):
    """Laplace approximation matches 1D quadrature of normalized Poisson marginal likelihood."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 1))
    rate = np.exp(X @ w_true).ravel()
    y = rng.poisson(rate)

    Cinv = alpha * np.eye(1)

    w_map, _, _ = get_posterior_weights(
        X, y, Cinv, dist="poisson", initialize=initialize_lstsq, init_kwargs={}
    )

    _, _, ddL = poisson_loglik(w_map, X, y, exp_nlfun)
    _, _, ddP = gaussian_zero_mean_inv(w_map, Cinv)
    H = -(ddL + ddP)
    std = 1.0 / np.sqrt(H[0, 0])

    w0 = float(w_map[0])
    grid = np.linspace(w0 - 12 * std, w0 + 12 * std, 20001)
    dw = grid[1] - grid[0]

    # Normalized Gaussian prior density: (2*pi)^(-1/2) * sqrt(alpha) * exp(-0.5 * alpha * w^2)
    log_norm_2pi = -0.5 * np.log(2 * np.pi)
    logj = np.array([
        poisson_loglik(np.array([wi]), X, y, exp_nlfun)[0]
        + gaussian_zero_mean_inv(np.array([wi]), Cinv)[0]
        + log_norm_2pi
        for wi in grid
    ])
    logZ_numeric = logsumexp(logj) + np.log(dw)

    logZ_laplace = log_evidence(
        param=w_map,
        hyperparam=Cinv,
        loglik=lambda w, *args: poisson_loglik(w, X, y, exp_nlfun),
        llargs=(),
        logprior=gaussian_zero_mean_inv,
        lpargs=(),
    )

    assert abs(logZ_laplace - logZ_numeric) < tol


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_log_evidence_has_interior_alpha_maximum(fit_intercept):
    """Laplace log-evidence must peak at a finite alpha > 0 rather than monotonically favoring 0."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5))
    w_true = np.array([0.4, -0.3, 0.2, 0.0, 0.0])
    intercept = 0.2 if fit_intercept else 0.0
    y = rng.poisson(np.exp(intercept + X @ w_true))

    alphas = [1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e4]
    evidences = []
    for a in alphas:
        model = BayesianGLMRegressor(alpha=a, fit_intercept=fit_intercept).fit(X, y)
        evidences.append(model.log_evidence_)

    best_idx = int(np.argmax(evidences))
    assert 0 < best_idx < len(alphas) - 1, (
        f"Expected interior optimum in alpha, got best alpha={alphas[best_idx]} "
        f"with evidences={evidences}"
    )


def test_log_evidence_rejects_negative_definite_even_dimension():
    """log_evidence must reject negative-definite 2x2 Sinv (even though det > 0)."""

    def fake_loglik(w):
        return 0.0, np.zeros_like(w), np.eye(2)  # ddL = +I -> Sinv = -I

    def fake_logprior(w, h):
        return 0.0, np.zeros_like(w), np.zeros((2, 2))

    with pytest.raises(ValueError, match="positive definite"):
        log_evidence(np.zeros(2), None, fake_loglik, (), fake_logprior, ())
