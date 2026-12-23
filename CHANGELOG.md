# Changelog

All notable changes to `pyneuroglm` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-23

### Changed
- **Documentation:** Upgraded `docs/MATLAB_DIFFERENCES.md` into a full MATLAB `neuroGLM` parity reference (symbol map, verified numerical tolerances, intentional differences, feature coverage matrix, and roadmap) and linked it from `README.md`.

### Fixed
- **Least-squares initialization conditioning (`regression/posterior.py`):** Replaced normal equations `(X.T @ X + Cinv) \ (X.T @ y)` in `initialize_lstsq` with an augmented QR/SVD solve via `Cinv = R.T @ R` (`eigh` over strictly positive eigenvalues), avoiding squaring $\kappa(X)$ and validating that `Cinv` is square, symmetric, and positive semidefinite.
- **Symmetric precision enforcement (`regression/prior.py`):** Validated symmetry of `Cinv` in `gaussian_zero_mean_inv` (`rtol=1e-8, atol=1e-10`) and used `0.5 * (Cinv + Cinv.T)` consistently across `P`, `dP`, `ddP`, and `eigvalsh`.
- **Basis domain validation (`basis.py`):** Validated `n_bases >= 1` and `duration > 0` in `make_smooth_temporal_basis`, and `end_points_in_ms[0] + nl_offset_in_ms > 0` in `make_nonlinear_raised_cos` so invalid log arguments raise `ValueError` instead of producing `NaN`.
- **Experiment & trial validation (`experiment.py`):** Validated `binsize > 0` in `Experiment.__post_init__`, replaced `assert` checks in `binfun` and `add_trial` with explicit `ValueError`s, and guarded timing-bound checks so empty timing arrays (`np.array([])`) are accepted cleanly.

## [0.2.0] - 2026-12-14

### Added
- `pyneuroglm.__version__` sourced from installed package metadata (`importlib.metadata`).
- `BayesianGLMRegressor.log_evidence_` attribute (computed on training data during `fit`) and `BayesianGLMRegressor.log_evidence(X, y)` method for Empirical Bayes hyperparameter selection.
- `likelihood.poisson_exp_loglik(eta, y)` canonical value-only Poisson log-likelihood helper.
- Optional `offset` parameter on `DesignMatrix.add_covariate_spike` (defaults to one bin, `experiment.binsize`, and supports arbitrary custom bases).
- `include_logdet` parameter on `prior.gaussian_zero_mean_inv` (default `True`) computing the pseudo-log-determinant $+\tfrac{1}{2}\log|C^{-1}|_+$ over positive eigenvalues so unpenalized intercepts (`Cinv[0, 0] == 0`) are supported in Laplace evidence.
- MATLAB parity documentation (`docs/MATLAB_DIFFERENCES.md`), mathematical derivations (`docs/regression/poisson_likelihood_derivation.md`), and known-issues tracking (`docs/KNOWN_ISSUES.md`).
- Comprehensive regression and MATLAB parity test suite mirrored after `src/pyneuroglm/` (`tests/test_*.py`, `tests/regression/test_*.py`), with automatic fallback to `example/exampleDM.mat` and `example/exampleData.mat`.

### Changed
- **Versioning:** Switched `pyproject.toml` from CalVer (`2025.7.18`) to Semantic Versioning (`0.2.0`).
- **Breaking (`BayesianGLMRegressor.score`):** `score(X, y)` now returns predictive Poisson log-likelihood $\sum_i (y_i \eta_i - e^{\eta_i})$ suitable for held-out evaluation and cross-validation (use `model.log_evidence_` or `model.log_evidence(X_train, y_train)` for training-data Laplace marginal likelihood).
- **Breaking (`prior.gaussian_zero_mean_inv`):** Includes $+\tfrac{1}{2}\log|C^{-1}|_+$ by default so `empirical_bayes.log_evidence` is valid for hyperparameter comparison out of the box (pass `include_logdet=False` for raw quadratic penalty parity with MATLAB).
- **Optimizer:** Replaced `scipy.optimize.minimize(..., method="trust-ncg")` in `posterior.get_posterior_weights` with a damped Newton-Cholesky solver (`_newton_cholesky`) using adaptive Levenberg-Marquardt damping, $O(np)$ Armijo backtracking, and Cholesky covariance inversion.
- **Example notebook (`example/tutorial.ipynb`):** Replaced `pymatreader` with `scipy.io.loadmat`, matched `PoissonRegressor(alpha=50.0 / n)` to Bayesian MAP regularization scaling, and refreshed saved outputs and plots.
- **License:** Added upstream MATLAB `neuroGLM` copyright attribution in `LICENSE`.

### Fixed
- **Empirical Bayes:** Fixed sign error in `empirical_bayes.log_evidence` ($S^{-1} = -(\nabla^2 L + \nabla^2 P)$), added missing $+\tfrac{1}{2}\log|C^{-1}|_+$ prior normalization, switched to Cholesky SPD verification, and respected `fit_intercept=False` in `log_evidence_scorer`.
- **Poisson likelihood stability:** Fixed Hessian formula and added a canonical exponential-link fast path preventing `exp(2*eta)` overflow at $\eta > 355$, Hessian sign flips at $\eta < -372$, and catastrophic cancellation for small rates; hardened the general inverse-link path with `(dlam / lam)^2` and BLAS matrix multiplication.
- **Initialization & optimization:** Guarded `initialize_lstsq` overflow on high Poisson counts with a safe fallback, guarded `log(0)` in `initialize_zero`, aligned `initialize_zero` `bias` with `fit_intercept` without mutating `init_kwargs`, fixed `Objective` cache invalidation on in-place array mutations and changing `*args`, and validated non-negative `alpha`, `rho`, and `y`.
- **Spike binning causality:** Unified spike binning in `DesignMatrix` (`_bin_trial_spikes`) using `Experiment.binfun` for both `add_covariate_spike` and `get_binned_spike`, eliminating lag-1 self-spike leakage on exact bin boundaries.
- **Basis & design matrix:** Fixed `make_nonlinear_raised_cos` unit mismatch when `binsize_in_ms != 1`, center offset (`- nl_offset_in_ms`), and exact MATLAB `0:dt:mxt` grid length; scaled default `add_covariate_spike` `nl_offset_in_ms` to `max(1.0, binsize_ms)`; fixed `combine_weights` z-score inversion ($w / s$) and time-axis offset; fixed `compile_design_matrix` zero-fill when `condition` excludes a covariate and reset `zstats` on recompile; composed `zstats` atomically across repeated `zscore_columns` calls; guarded `util.zscore` against constant columns; filtered negative bin indices in `delta_stim`; fixed `add_covariate_constant` `stim_label` lookup.

### Removed
- Unused `posterior.bernoulli` stub, `posterior.get_likelihood_function`, `sklearn.make_loglikelihood`, and stale `design._time2bin` helper.

## [0.0.1] - 2026-01-17

### Added
- Initial Python port of MATLAB [neuroGLM](https://github.com/pillowlab/neuroGLM):
  - `Experiment`, `Trial`, `Variable`, and `VariableType` abstractions (`experiment.py`).
  - Smooth temporal bases (`raised cosine`, `boxcar`), nonlinear stretched raised-cosine basis, stimulus helpers, and convolution (`basis.py`).
  - `DesignMatrix` and `Covariate` builders with raw, constant, timing, boxcar, and spike covariates (`design.py`).
  - Bayesian Poisson GLM regression (`regression/`) with Gaussian/ridge priors, Laplace posterior uncertainty, Empirical Bayes log-evidence, and `BayesianGLMRegressor` scikit-learn interface.
  - Tutorial documentation (`tutorial.md`) and example notebook (`example/tutorial.ipynb`).

[0.2.1]: https://github.com/yuanz271/pyneuroglm/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/yuanz271/pyneuroglm/compare/v0.0.1...v0.2.0
[0.0.1]: https://github.com/yuanz271/pyneuroglm/releases/tag/v0.0.1
