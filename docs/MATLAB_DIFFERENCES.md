# MATLAB neuroGLM Parity & Differences

`pyneuroglm` is a Python port of MATLAB [neuroGLM](https://github.com/pillowlab/neuroGLM) (Pillow et al.). The core modeling framework is preserved, while several implementation details, defaults, and APIs differ deliberately.

---

## 1. MATLAB → Python Symbol Map

| MATLAB `neuroGLM` | `pyneuroglm` | Notes |
|---|---|---|
| `buildGLM.initExperiment` | `pyneuroglm.Experiment` | Dataclass; `binfun()` is a method on `Experiment` |
| `buildGLM.register{Continuous,Timing,SpikeTrain,Value}` | `Experiment.register_{continuous,timing,spike_train,value}` | |
| `buildGLM.newTrial` / `addTrial` | `pyneuroglm.Trial` / `Experiment.add_trial` | |
| `buildGLM.initDesignSpec` | `pyneuroglm.DesignMatrix` | |
| `buildGLM.addCovariate*` | `DesignMatrix.add_covariate_*` | `raw`, `constant`, `timing`, `boxcar`, `spike` |
| `buildGLM.compileSparseDesignMatrix` | `DesignMatrix.compile_design_matrix` | Dense NumPy array (not sparse) |
| `buildGLM.getBinnedSpikeTrain` | `DesignMatrix.get_binned_spike` | Uses `Experiment.binfun` (matches `add_covariate_spike`) |
| `buildGLM.zscoreDesignMatrix` | `DesignMatrix.zscore_columns` | Composes `zstats` across repeated calls; guards constant columns |
| `buildGLM.combineWeights` | `DesignMatrix.combine_weights` | Fixes MATLAB `w .* sigma + mu` → `w / sigma` |
| `buildGLM.getDesignMatrixColIndices` | `DesignMatrix.get_design_matrix_col_indices` | |
| `basisFactory.makeSmoothTemporalBasis` | `basis.make_smooth_temporal_basis` | `raised cosine` and `boxcar` |
| `basisFactory.makeNonlinearRaisedCos` | `basis.make_nonlinear_raised_cos` | Evaluates in ms; `centers` on `[first_peak, last_peak]` |
| `basisFactory.convBasis` | `basis.conv_basis` | |
| `basisFactory.deltaStim` / `boxcarStim` | `basis.delta_stim` / `basis.boxcar_stim` | `delta_stim` also filters negative indices |
| `glms.neglog.poisson` (`matRegress`) | `regression.likelihood.poisson` | **Sign convention:** Python returns **positive** `(L, dL, H)`; MATLAB returns negative |
| `gpriors.ridge` (`matRegress`) | `regression.prior.ridge_Cinv` + `gaussian_zero_mean_inv` | Python returns positive log-prior with `+\tfrac{1}{2}\log\|C^{-1}\|_+` by default |
| `fminunc` / posterior MAP | `regression.posterior.get_posterior_weights` / `regression.sklearn.BayesianGLMRegressor` | Damped Newton-Cholesky + Laplace covariance |

> **Import note:** `pyneuroglm.regression` is a namespace package (no `__init__.py`). Import submodules explicitly, e.g. `from pyneuroglm.regression.sklearn import BayesianGLMRegressor`.

---

## 2. Verified Numerical Parity

All parity tests backed by fixtures committed in the repository (`tests/basis.npy`, `example/exampleDM.mat`, `example/exampleData.mat`) run automatically under `uv run pytest`:

| Area | Test Suite | Fixture | Status | Tolerance / Observed Diff |
|---|---|---|---|---|
| Nonlinear raised-cosine basis | `tests/test_basis.py::test_make_nonlinear_raised_cos` | `tests/basis.npy` | **Running** | Exact shape `(243, 10)` & `allclose` |
| Design matrix (shape + z-scored values) | `tests/test_design.py::TestDesignMatrixParity` (3 tests, `@pytest.mark.slow`) | `example/exampleDM.mat`, `example/exampleData.mat` | **Running** | `max \|X_py - X_mat\| = 9.09e-13` (`tol = 1e-8`) |
| Poisson log-lik, gradient, Hessian | `tests/regression/test_likelihood.py::TestPoissonLikelihoodParity` (4 tests) | `example/exampleDM.mat`, `example/exampleData.mat` + MATLAB reference | **Running** | `rtol = 1e-12`, `atol = 1e-8` (`1e-7` Hessian) |
| Ridge & Gaussian prior | `tests/regression/test_prior.py::test_gaussian_prior_parity` | Pure NumPy reference | **Running** | `atol = 1e-10` (with `include_logdet=False`) |
| MAP optimization on MATLAB data | `tests/regression/test_sklearn.py::TestMAPRegression` (4 tests: convergence, optimality, predictions, ND Hessian) | `example/exampleDM.mat`, `example/exampleData.mat` | **Running** | `max \|grad\| < 1e-3` (reaches `~1e-11`) |
| MAP weights & `w0` vs. MATLAB `fminunc` | `tests/regression/test_sklearn.py::TestMAPRegression::{test_map_parity_with_matlab,test_initialization_parity_with_matlab}` | Local `neuroGLM/exampleMAP.mat` | **Skips if absent** | Objective diff `< 0.01`, `corr > 0.9999`, `w0` `atol = 1e-10` |

Run all parity checks:

```bash
uv run pytest -v tests/test_basis.py tests/test_design.py tests/regression/test_likelihood.py tests/regression/test_prior.py tests/regression/test_sklearn.py
```

---

## 3. Intentional Differences & Bug Fixes vs. MATLAB

### 3.1 Design Matrix & Binning
| Aspect | MATLAB `neuroGLM` | `pyneuroglm` |
|---|---|---|
| Matrix storage | Sparse | Dense (`numpy.ndarray`) |
| Constant column removal | Automatic (`removeConstantCols.m`) | Not automatic (`util.zscore` guards constant columns by setting them to `0` with unit scale) |
| Column / group metadata | Explicit column & group indices | Column lookup via `get_design_matrix_col_indices`; no prior group indices yet |
| `combineWeights` z-score undo | `w .* sigma + mu` (bug: inverts data, not weights) | `w / sigma` (fixed) |
| `deltaStim` index bounds | `bt <= nT` (upper bound only) | `(bt >= 0) & (bt < n_bins)` |
| Spike binning (`X` and `y`) | Right-closed `ceil(t / binSize)` | Unified via `DesignMatrix._bin_trial_spikes` (`Experiment.binfun`), guaranteeing strict lag-1 causality on exact bin boundaries |
| Default spike-history `nl_offset_in_ms` | Fixed `1.0` ms (assumes `binsize = 1 ms`) | `max(1.0, binsize_ms)` in `add_covariate_spike` (preserves `1.0` at `binsize = 1 ms`, avoids all-zero basis columns at `binsize >= 10 ms`) |

### 3.2 Priors, Likelihood & Optimization
| Aspect | MATLAB `neuroGLM` | `pyneuroglm` |
|---|---|---|
| Log-likelihood & log-prior sign | Negative (minimization convention) | Positive (`L`, `P`); negated internally by the MAP optimizer |
| Ridge intercept regularization | `speye(nx) * rho` (penalizes all weights) | `ridge_Cinv(..., intercept_prepended=True)` sets `Cinv[0, 0] = 0` (unpenalized intercept) |
| Gaussian prior normalization | Unnormalized `0.5 * w' * Cinv * w` | `gaussian_zero_mean_inv` includes `+\tfrac{1}{2}\log\|C^{-1}\|_+` by default (`include_logdet=True`) for Empirical Bayes; pass `include_logdet=False` for raw quadratic parity |
| Optimizer | `fminunc` (quasi-Newton / trust-region) | Damped Newton-Cholesky (`_newton_cholesky`) with adaptive Levenberg-Marquardt damping, $O(np)$ Armijo backtracking, and Cholesky covariance inversion |
| Hyperparameter selection | Cross-validation test likelihood | Laplace log marginal likelihood (`model.log_evidence_` on training data) **and** held-out predictive Poisson log-likelihood (`model.score(X_test, y_test)`) |
| Regularization scale vs. `sklearn` | Sum of negative log-likelihoods | Same sum convention: `BayesianGLMRegressor(alpha=a)` matches `sklearn.linear_model.PoissonRegressor(alpha=a / n_samples)` |

---

## 4. Feature Coverage Matrix

| Feature | MATLAB `neuroGLM` | `pyneuroglm` |
|---|---|---|
| Experiment / Trial / Variable structure | Yes | Yes |
| Smooth temporal bases (`raised cosine`, `boxcar`) | Yes | Yes |
| Nonlinear stretched raised-cosine basis | Yes | Yes |
| Dense design matrix & z-scoring | Yes (sparse) | Yes (dense) |
| Sparse design matrices (`scipy.sparse`) | Yes | No |
| Automatic constant column removal | Yes | No |
| Poisson GLM with canonical `exp` link | Yes | Yes |
| Alternative nonlinearities (`logexp*`, `quadnl`, `threshLinear`) | Yes | No (general `inverse_link` supported in `likelihood.poisson`, only `exp` built-in) |
| Bernoulli GLM | Yes | No |
| Ridge / zero-mean Gaussian prior | Yes | Yes |
| Structured priors (AR(1), block-diagonal, pairwise diff) | Yes | No |
| Empirical Bayes (Laplace evidence) | Yes (CV) | Yes (Laplace) |
| Grid search / active learning helpers | Yes | No (use `sklearn.model_selection` with `BayesianGLMRegressor.score`) |

---

## 5. Planned Parity Improvements

- [ ] Sparse design matrix support (`scipy.sparse`)
- [ ] Automatic constant column removal
- [ ] AR(1) and block-diagonal structured priors with explicit covariate group bookkeeping
- [ ] Additional inverse-link nonlinearities (`logexp` / softplus, `threshLinear`)
- [ ] Commit a small reproducible `exampleMAP.mat` fixture so the remaining 2 MAP weight parity tests run in CI
