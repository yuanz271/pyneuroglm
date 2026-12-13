"""Empirical Bayes utilities for GLM evidence approximation."""

import numpy as np


def log_evidence(param, hyperparam, loglik, llargs, logprior, lpargs):
    r"""
    Compute the log-evidence under a Generalized Linear Model (GLM) using the Laplace approximation.

    Parameters
    ----------
    param : numpy.ndarray of shape (m,)
        Regression weights (MAP estimate for the data passed to `loglik`).
    hyperparam : Any
        Hyperparameters for the prior.
    loglik : callable
        Function that returns ``(L, dL, ddL)``, the log-likelihood and its first and second
        derivatives at `param`.
    llargs : tuple
        Extra arguments to pass to the log-likelihood function.
    logprior : callable
        Function that returns ``(P, dP, ddP)``, the log-prior and its first and second derivatives
        at `param`. For hyperparameter comparison, `P` must include any hyperparameter-dependent
        normalizing constant (for example :math:`+\tfrac{1}{2}\log|C^{-1}|_+` for a zero-mean
        Gaussian prior).
    lpargs : tuple
        Extra arguments to pass to the log-prior function.

    Returns
    -------
    float
        Log-evidence computed via Laplace's method at the MAP weights (up to constants
        independent of `hyperparam`, such as :math:`\tfrac{d}{2}\log(2\pi)`).

    Raises
    ------
    ValueError
        If the negative posterior Hessian at `param` is not strictly positive definite.

    Notes
    -----
    The Laplace approximation assumes `param` is a stationary point of ``L + P``
    (i.e. :math:`\nabla L(\hat{w}) + \nabla P(\hat{w}) = 0`) on the same data used to
    evaluate `loglik`.
    """
    L, _, ddL = loglik(param, *llargs)
    P, _, ddP = logprior(param, hyperparam, *lpargs)

    # Laplace: log Z ≈ L + P - 0.5*log|Sinv| where Sinv = -(ddL + ddP)
    Sinv = -(ddL + ddP)
    Sinv_sym = 0.5 * (Sinv + Sinv.T)
    try:
        L_chol = np.linalg.cholesky(Sinv_sym)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Negative Hessian must be positive definite at MAP.") from exc

    logdetSinv = 2.0 * float(np.sum(np.log(np.diag(L_chol))))
    return float(L + P - 0.5 * logdetSinv)
