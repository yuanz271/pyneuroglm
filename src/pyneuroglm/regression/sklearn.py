"""scikit-learn-compatible wrappers around pyneuroglm regressors."""

# https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/linear_model/_linear_loss.py#L207
# L2 penalty term l2_reg_strength/2 *||w||_2^2.

import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .empirical_bayes import log_evidence
from .likelihood import poisson as poisson_loglik
from .likelihood import poisson_exp_loglik
from .posterior import get_posterior_weights, initialize_lstsq, initialize_zero
from .prior import gaussian_zero_mean_inv, ridge_Cinv

_INITIALIZERS = {
    "zero": initialize_zero,
    "lstsq": initialize_lstsq,
}


def log_evidence_scorer(estimator, X, y):
    r"""
    Compute the Empirical Bayes Laplace log-evidence for a fitted estimator.

    Parameters
    ----------
    estimator : BayesianGLMRegressor
        Fitted estimator with `coef_`, `alpha`, `fit_intercept`, and optionally
        `intercept_` attributes.
    X : array-like of shape (n_samples, n_features)
        Training feature matrix used to fit `estimator`.
    y : array-like of shape (n_samples,)
        Training target values used to fit `estimator`.

    Returns
    -------
    float
        Laplace log-evidence score (higher is better).

    Notes
    -----
    Only supports `BayesianGLMRegressor` and similar estimators with `coef_`,
    `alpha`, and `fit_intercept` attributes.

    Because the Laplace approximation assumes the weights are at the MAP
    stationary point (:math:`\nabla L(\hat{w}) + \nabla P(\hat{w}) = 0`),
    `X` and `y` must be the **training** data used to fit `estimator`, not a
    held-out test fold. For cross-validation or held-out scoring, use
    ``estimator.score(X_test, y_test)`` instead.
    """
    check_is_fitted(estimator, attributes=["coef_"])
    X, y = check_X_y(X, y, accept_sparse=False, y_numeric=True)

    w = np.asarray(estimator.coef_, dtype=float).ravel()
    X_ = X
    has_intercept = bool(getattr(estimator, "fit_intercept", False))
    if has_intercept:
        w = np.concatenate([[estimator.intercept_], w])
        X_ = np.column_stack((np.ones(X.shape[0]), X))

    alpha = getattr(estimator, "alpha", 1.0)
    Cinv = ridge_Cinv(alpha, X_.shape[1], has_intercept)

    return float(
        log_evidence(
            param=w,
            hyperparam=Cinv,
            loglik=lambda w_: poisson_loglik(w_, X_, y),
            llargs=(),
            logprior=gaussian_zero_mean_inv,
            lpargs=(),
        )
    )


class BayesianGLMRegressor(RegressorMixin, BaseEstimator):
    r"""
    Bayesian Generalized Linear Model Regressor using MAP estimation.

    This class wraps the `get_posterior_weights` function to provide a
    scikit-learn compatible interface for Bayesian GLM fitting with
    uncertainty quantification.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength for the ridge (L2) prior. Higher values
        specify stronger regularization. Because this estimator optimizes the
        unaveraged Bayesian negative log-posterior
        :math:`-\sum_i \log p(y_i \mid x_i, w) + \tfrac{\alpha}{2}\|w\|_2^2`,
        ``BayesianGLMRegressor(alpha=a)`` corresponds to
        ``sklearn.linear_model.PoissonRegressor(alpha=a / n_samples)``.
    dist : {'poisson'}, default='poisson'
        Distribution family for the GLM. Currently only 'poisson' is supported.
    fit_intercept : bool, default=True
        Whether to fit an intercept term.
    initialize : {'zero', 'lstsq'}, default='lstsq'
        Initialization strategy for the optimization.
        - 'zero' : Initialize with zeros
        - 'lstsq' : Initialize with least squares solution
    init_kwargs : dict, default=None
        Additional keyword arguments for the initialization function.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted coefficients (excluding intercept if fit_intercept=True).
    intercept_ : float
        Fitted intercept term (set to ``0.0`` when ``fit_intercept=False``).
    coef_std_ : ndarray of shape (n_features,)
        Posterior standard deviations of the fitted coefficients.
    intercept_std_ : float
        Posterior standard deviation of the intercept (set to ``0.0`` when
        ``fit_intercept=False``).
    hessian_inv_ : ndarray of shape (n_features, n_features) or (n_features + 1, n_features + 1)
        Full inverse Hessian at the MAP estimate (includes intercept dimension
        when fit_intercept=True).
    log_evidence_ : float
        Laplace approximation to the training-data log marginal likelihood
        (log evidence) evaluated at the MAP estimate, or ``nan`` if the
        negative posterior Hessian is not positive definite.
    n_features_in_ : int
        Number of features seen during fit.

    Examples
    --------
    >>> import numpy as np
    >>> from pyneuroglm.regression.sklearn import BayesianGLMRegressor
    >>> X = np.random.randn(100, 5)
    >>> y = np.random.poisson(np.exp(X @ np.random.randn(5)))
    >>> model = BayesianGLMRegressor(alpha=1.0)
    >>> model.fit(X, y)
    >>> y_pred = model.predict(X)

    Notes
    -----
    This implementation uses Maximum A Posteriori (MAP) estimation with
    a Gaussian prior on the coefficients. The inverse Hessian provides
    uncertainty estimates for predictions.
    """

    def __init__(
        self, alpha=1.0, dist="poisson", fit_intercept=True, initialize="lstsq", init_kwargs=None
    ):
        """
        Initialize the regressor with prior strength and optimization choices.

        Parameters
        ----------
        alpha : float, default=1.0
            Regularization strength for the ridge prior applied to the weights.
        dist : {'poisson'}, default='poisson'
            Response distribution to fit. Currently only Poisson is supported.
        fit_intercept : bool, default=True
            If True, prepend a bias column to the design matrix and fit an intercept.
        initialize : {'zero', 'lstsq'}, default='lstsq'
            Strategy used to initialize the weight vector before optimization.
        init_kwargs : dict or None, optional
            Extra keyword arguments forwarded to the initialization routine.

        Raises
        ------
        ValueError
            If an unsupported distribution, negative alpha, or unknown
            initialization method is supplied.
        """
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}.")
        if dist != "poisson":
            raise ValueError(
                f"Unsupported distribution: {dist}. Supported distributions: ['poisson']"
            )
        if initialize not in _INITIALIZERS:
            raise ValueError(
                f"Unsupported initialization: {initialize}. "
                f"Supported methods: {list(_INITIALIZERS)}"
            )

        self.alpha = alpha
        self.dist = dist
        self.fit_intercept = fit_intercept
        self.initialize = initialize
        self.init_kwargs = init_kwargs

    def _validate_X(self, X):
        """Validate fitted state and feature dimensionality of `X`."""
        check_is_fitted(self)
        X = check_array(X, accept_sparse=False)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but this regressor "
                f"was fitted with {self.n_features_in_} features."
            )
        return X

    def _linear_predictor(self, X):
        """Compute the linear predictor ``X @ coef_ + intercept_``."""
        eta = X @ self.coef_
        return eta + self.intercept_ if self.fit_intercept else eta

    def fit(self, X, y):
        """
        Fit the Bayesian GLM model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data feature matrix.
        y : array-like of shape (n_samples,)
            Target values. For Poisson distribution, should be non-negative
            counts.

        Returns
        -------
        self : BayesianGLMRegressor
            Fitted estimator instance.

        Raises
        ------
        ValueError
            If parameters or input arrays are invalid.
        """
        if self.alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha}.")
        if self.initialize not in _INITIALIZERS:
            raise ValueError(f"Unknown initialization method: {self.initialize}")

        X, y = check_X_y(X, y, accept_sparse=False, y_numeric=True)
        if self.dist == "poisson" and np.any(y < 0):
            raise ValueError("Target values y must be non-negative for Poisson distribution.")
        self.n_features_in_ = X.shape[1]

        X_ = np.column_stack((np.ones(X.shape[0]), X)) if self.fit_intercept else X
        Cinv = ridge_Cinv(self.alpha, X_.shape[1], self.fit_intercept)

        init_func = _INITIALIZERS[self.initialize]
        init_kwargs = dict(self.init_kwargs) if self.init_kwargs is not None else {}
        if self.initialize == "zero":
            init_kwargs.setdefault("bias", self.fit_intercept)
            if self.dist == "poisson":
                init_kwargs.setdefault("nlin", np.log)

        w, sd, invH = get_posterior_weights(
            X_, y, Cinv, dist=self.dist, initialize=init_func, init_kwargs=init_kwargs
        )

        if self.fit_intercept:
            self.intercept_, self.coef_ = w[0], w[1:]
            self.intercept_std_, self.coef_std_ = sd[0], sd[1:]
        else:
            self.intercept_, self.coef_ = 0.0, w
            self.intercept_std_, self.coef_std_ = 0.0, sd
        self.hessian_inv_ = invH

        try:
            self.log_evidence_ = self.log_evidence(X, y)
        except ValueError as e:
            warnings.warn(f"Log evidence computation failed: {e}")
            self.log_evidence_ = float("nan")

        return self

    def predict(self, X):
        """
        Predict using the fitted model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples for prediction.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted mean values. For Poisson distribution, these are
            the expected counts (lambda parameter).

        Raises
        ------
        NotFittedError
            If the model has not been fitted yet.
        ValueError
            If `X` has a different number of features than during training.
        """
        X = self._validate_X(X)
        if self.dist != "poisson":
            raise NotImplementedError(f"Prediction for distribution '{self.dist}' not implemented")
        return np.exp(self._linear_predictor(X))

    def log_evidence(self, X, y):
        """
        Compute the Laplace log-evidence on the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature matrix used to fit this estimator.
        y : array-like of shape (n_samples,)
            Training target values used to fit this estimator.

        Returns
        -------
        float
            Laplace log-evidence (higher is better).

        Notes
        -----
        This must be evaluated on the **training** data at which the MAP weights
        were fitted. The value computed during ``fit`` is also available as
        ``self.log_evidence_``.
        """
        return log_evidence_scorer(self, X, y)

    def score(self, X, y, sample_weight=None):
        r"""
        Return the predictive Poisson log-likelihood on `(X, y)`.

        Computes :math:`\sum_i (y_i \eta_i - e^{\eta_i})` (up to the
        model-independent constant :math:`-\sum_i \log(y_i!)`), which is valid
        for held-out evaluation and cross-validation (e.g., ``GridSearchCV``).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Evaluation samples.
        y : array-like of shape (n_samples,)
            True non-negative count values for `X`.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. Not currently implemented.

        Returns
        -------
        score : float
            Predictive Poisson log-likelihood (higher is better).

        Raises
        ------
        NotImplementedError
            If `sample_weight` is provided or `dist` is unsupported.
        ValueError
            If `X` has a mismatched feature count or `y` contains negative values.

        Notes
        -----
        For Empirical Bayes hyperparameter selection via Laplace marginal
        likelihood on training data, use ``self.log_evidence_`` or
        ``self.log_evidence(X_train, y_train)``.
        """
        if sample_weight is not None:
            raise NotImplementedError("Sample weights not supported")

        X = self._validate_X(X)
        _, y = check_X_y(X, y, accept_sparse=False, y_numeric=True)

        if self.dist != "poisson":
            raise NotImplementedError(f"Scoring for distribution '{self.dist}' not implemented")
        if np.any(y < 0):
            raise ValueError("Target values y must be non-negative for Poisson distribution.")

        return poisson_exp_loglik(self._linear_predictor(X), y)
