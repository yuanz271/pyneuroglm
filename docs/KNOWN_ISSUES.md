# Known Issues

Bugs identified in `src/pyneuroglm/` as of 2026-12-14. All tracked issues below are fixed.

---

## Summary

| # | Severity | File | Line | Summary |
|---|----------|------|------|---------|
| 1 | FIXED | `regression/optim.py` | 62 | `Objective` cache stores array reference — stale gradient/Hessian |
| 2 | FIXED | `design.py` | 453 | `combine_weights` z-score inversion formula is wrong |
| 3 | FIXED | `regression/sklearn.py` | 109 | `log_evidence_scorer` always adds intercept |
| 4 | FIXED | `design.py` | 170 | `add_covariate_constant` ignores `stim_label` parameter |
| 5 | FIXED | `design.py` | 407 | `compile_design_matrix` crashes when `condition` excludes a covariate |
| 6 | FIXED | `basis.py` | 243 | `delta_stim` doesn't filter negative bin indices |
| 7 | FIXED | `regression/prior.py` | 45 | `ridge_Cinv` docstring claims wrong return shape |
| 8 | FIXED | `regression/posterior.py` | 165 | `initialize_zero` sets intercept to `mean(y)` not `log(mean(y))` |
| 9 | FIXED | `regression/prior.py`, `regression/empirical_bayes.py` | 79, 45 | Laplace `log_evidence` omitted $+\tfrac{1}{2}\log\|C^{-1}\|_+$ prior normalization |
| 10 | FIXED | `regression/sklearn.py` | 344 | `BayesianGLMRegressor.score` evaluated training-only Laplace evidence on held-out test data |
| 11 | FIXED | `design.py` | 373 | Spike binning mismatch (`binfun` vs `_time2bin`) caused lag-1 causality leakage on bin boundaries |
| 12 | FIXED | `basis.py` | 399–405 | `make_nonlinear_raised_cos` mixed bin and ms units when `binsize_in_ms != 1` and shifted `centers` by `+nl_offset_in_ms` |
| 13 | FIXED | `regression/likelihood.py` | 55, 68 | Poisson Hessian overflowed to `NaN` at $\eta > 355$, flipped sign at $\eta < -372$, and suffered cancellation |
| 14 | FIXED | `regression/posterior.py`, `regression/sklearn.py` | 166, 276 | `initialize_lstsq` overflowed on large counts; `initialize_zero` ignored `fit_intercept=False` and `mean(y) == 0` |

---

## Details

### 1. `Objective` cache stores array reference, not copy

**Location:** `src/pyneuroglm/regression/optim.py:62`

```python
self._x = x  # stores a reference, not a copy
```

The cache key comparison `np.array_equal(x, self._x)` always returns `True`
when scipy reuses the same array object with different values, because both
names point to the same memory. The cache never invalidates, so `gradient()`
and `hessian()` can return results computed at a previous point.

**Impact:** In practice, scipy's `trust-ncg` reuses the same array object
with a different value only once (at the first iteration transition). The
optimizer self-corrects, so convergence is not affected in observed tests.
The bug is still real: the cache returns one stale value per run.

**Fixed:** Changed `self._x = x` to `self._x = x.copy()` in `optim.py:62`.
For a 10k-element vector, `copy()` costs ~1 µs and `np.array_equal` costs
~3 µs — both negligible compared to the likelihood/Hessian computation the
cache avoids. Regression test in `tests/regression/test_optim.py`.

---

### 2. `combine_weights` z-score inversion formula is wrong

**Location:** `src/pyneuroglm/design.py:453`

```python
w = w * self.zstats["s"].squeeze() + self.zstats["m"].squeeze()
```

If the design matrix was z-scored as `X_z = (X - m) / s`, the original-space
weights should be `w_orig = w_z / s`. The current formula `w * s + m` inverts
the *data* transform, not the *weight* transform. The intercept also needs
adjustment: `intercept_orig = intercept_z - (m / s) @ w_z`.

**Impact:** Any user who calls `zscore_columns()` then `combine_weights()`
gets incorrect weight reconstructions.

**Fixed:** Replaced `w * s + m` with `w / s` in `design.py:444`. This is an
inherited bug from MATLAB neuroGLM (`+buildGLM/combineWeights.m` line 22),
which uses the same wrong formula `w .* sigma + mu`. Regression test in
`tests/test_design.py::test_combine_weights_zscore_inversion`.

---

### 3. `log_evidence_scorer` always prepends intercept

**Location:** `src/pyneuroglm/regression/sklearn.py:109`

```python
if hasattr(estimator, "intercept_"):
```

`BayesianGLMRegressor` always sets `self.intercept_ = 0.0`, even when
`fit_intercept=False`. So `hasattr` is always `True`, and
`log_evidence_scorer` always prepends a ones column and intercept weight.
This computes evidence for a model *with* intercept when the model was fit
without one.

**Impact:** `score()` and `log_evidence_scorer()` return wrong values when
`fit_intercept=False`.

**Fixed:** Replaced `hasattr(estimator, "intercept_")` with
`getattr(estimator, "fit_intercept", False)` in `sklearn.py:109`. This
follows sklearn convention where all linear estimators set `intercept_`
(to `0.0` when disabled) but only those with `fit_intercept=True` actually
model an intercept. Regression test in
`tests/regression/test_sklearn.py::test_log_evidence_scorer_respects_fit_intercept`.

---

### 4. `add_covariate_constant` ignores `stim_label`

**Location:** `src/pyneuroglm/design.py:170`

```python
constant_stim(label, binfun),  # should be stim_label, not label
```

The method accepts a `stim_label` parameter (defaulting to `label`) but
always passes `label` to `constant_stim()`. When a user provides a different
`stim_label`, the wrong trial key is used to look up data.

**Fixed:** Changed `constant_stim(label, binfun)` to
`constant_stim(stim_label, binfun)` in `design.py:170`. Regression test in
`tests/test_design.py::test_add_covariate_constant_uses_stim_label`.

---

### 5. `compile_design_matrix` crashes when `condition` excludes a covariate

**Location:** `src/pyneuroglm/design.py:407–415`

When a covariate has a `condition` callable that returns `False` for a
particular trial, the covariate's columns are skipped entirely in the
per-trial block `Xt`. This produces fewer columns than `self.edim`, and the
assertion `Xt.shape == (n_bins, self.edim)` fails with `AssertionError`.

**Impact:** The `condition` parameter on any `add_covariate_*` method is
unusable — it always crashes if any trial is excluded.

**Fixed:** Replaced `append`/`column_stack` with pre-allocated
`np.zeros((n_bins, self.edim))` and column-index assignment, matching the
MATLAB `compileSparseDesignMatrix.m` approach. Excluded covariates leave
their columns as zeros. Regression test in
`tests/test_design.py::test_compile_design_matrix_with_condition`.

---

### 6. `delta_stim` doesn't filter negative bin indices

**Location:** `src/pyneuroglm/basis.py:243`

```python
bidx = bt < n_bins  # only filters upper bound
```

The filter removes bins `>= n_bins` but not negative values. If a negative
index reaches `coo_matrix`, scipy raises
`ValueError: negative axis 0 index`. In normal usage `binfun` enforces
`t >= 0`, so negative indices are unlikely but not impossible (e.g., if
`delta_stim` is called directly with raw data).

**Fixed:** Changed `bidx = bt < n_bins` to `bidx = (bt >= 0) & (bt < n_bins)`
in `basis.py:243`. Regression test in
`tests/test_basis.py::test_delta_stim_filters_negative_indices`.

---

### 7. `ridge_Cinv` docstring claims wrong return shape

**Location:** `src/pyneuroglm/regression/prior.py:45`

The docstring says the return shape is `(nx+1, nx+1) if
intercept_prepended is True`, but the code always returns `(nx, nx)` — it
zeros out `d[0]` rather than expanding the matrix. The caller
(`BayesianGLMRegressor.fit`) already passes `X_.shape[1]` which includes the
intercept column, so the code is correct; only the docstring is wrong.

**Fixed:** Changed docstring to `Diagonal matrix of shape (nx, nx)` in
`prior.py:45`.

---

### 8. `initialize_zero` sets intercept to `mean(y)` instead of `log(mean(y))`

**Location:** `src/pyneuroglm/regression/posterior.py:165`

```python
w[0] = w0  # w0 = np.mean(y)
```

For a Poisson GLM with exp link, the intercept-only model predicts
`lambda = exp(w0)`, so the correct initialization is `w0 = log(mean(y))`.
The `nlin` parameter on `initialize_zero` exists to handle this, but
`get_posterior_weights` never passes it.

**Impact:** Only affects `initialize='zero'`; the default `initialize='lstsq'`
is not affected. The optimizer can recover from a bad starting point, but
convergence may be slower.

**Fixed:** `BayesianGLMRegressor.fit` now sets `init_kwargs["nlin"] = np.log`
when `initialize='zero'` and `dist='poisson'`. This keeps `initialize_zero`
distribution-agnostic while ensuring the correct link-function inversion at
the call site. Regression test in
`tests/regression/test_sklearn.py::test_initialize_zero_poisson_uses_log`.

---

### 9. Laplace `log_evidence` omitted $+\tfrac{1}{2}\log|C^{-1}|_+$ prior normalization

**Location:** `src/pyneuroglm/regression/prior.py`, `src/pyneuroglm/regression/empirical_bayes.py`

`gaussian_zero_mean_inv` returned only $-\tfrac{1}{2}w^\top C^{-1}w$, omitting
the hyperparameter-dependent normalizing term $+\tfrac{1}{2}\log|C^{-1}|_+$
($\tfrac{p}{2}\log\alpha$ for ridge). As a result, `log_evidence` was
monotonically decreasing in $\alpha$ and always preferred $\alpha \to 0$.

**Fixed:** `gaussian_zero_mean_inv` now includes $+\tfrac{1}{2}\log|C^{-1}|_+$
by default (`include_logdet=True`), using the pseudo-determinant over positive
eigenvalues so an unpenalized intercept (`Cinv[0, 0] == 0`) is handled cleanly.
`log_evidence` also uses Cholesky factorization to verify strict positive
definiteness of the negative Hessian.

---

### 10. `BayesianGLMRegressor.score` evaluated Laplace evidence on held-out data

**Location:** `src/pyneuroglm/regression/sklearn.py`

Laplace log-evidence requires $\nabla L(\hat{w}) + \nabla P(\hat{w}) = 0$, which
holds only on the training data used to fit $\hat{w}$.

**Fixed:** `BayesianGLMRegressor.fit` now computes and stores training-data
`self.log_evidence_` (and exposes `model.log_evidence(X_train, y_train)`), while
`score(X, y)` returns predictive Poisson log-likelihood valid for held-out
evaluation and cross-validation.

---

### 11. Spike binning mismatch (`binfun` vs `_time2bin`) caused lag-1 causality leakage

**Location:** `src/pyneuroglm/design.py`

`Experiment.binfun` uses right-closed intervals `((k-1)*dt, k*dt]` while
`_time2bin` (`np.histogram`) used left-closed `[k*dt, (k+1)*dt)`. For spikes on
exact bin boundaries, `add_covariate_spike` (with lag-1 offset) leaked the
target spike into the same response bin.

**Fixed:** Unified spike binning via `DesignMatrix._bin_trial_spikes` (backed by
`experiment.binfun`) for both `add_covariate_spike` and `get_binned_spike`, and
removed the stale `_time2bin` helper. Regression test in
`tests/test_design.py::test_spike_history_strictly_causal_on_bin_boundaries`.

---

### 12. `make_nonlinear_raised_cos` unit mismatch and shifted `centers`

**Location:** `src/pyneuroglm/basis.py`

`iht` was divided by `binsize_in_ms` before evaluating
`phi = nlin(iht + nl_offset_in_ms)`, mixing bin indices with milliseconds when
`binsize_in_ms != 1`, and `ihctrs = invnl(ctrs)` omitted `- nl_offset_in_ms`.

**Fixed:** `phi` is now evaluated on `iht_ms = iht * binsize_in_ms`, `ihctrs`
subtracts `nl_offset_in_ms`, and the lattice length matches MATLAB's `0:dt:mxt`
without an extra trailing bin.

---

### 13. Numerical instability in `likelihood.poisson`

**Location:** `src/pyneuroglm/regression/likelihood.py`

Computing `np.square(dlam) / lam` caused overflow to `NaN` at $\eta > 355$,
Hessian sign flips at $\eta < -372$, and catastrophic cancellation for small
rates.

**Fixed:** Added an exact canonical exponential-link fast path
(`L = y @ eta - sum(lam)`, `dL = X.T @ (y - lam)`, `ddL = -(X.T * lam) @ X`) and
rewrote the general-link Hessian using `np.square(dlam / lam)` and BLAS matrix
multiplication.

---

### 14. Initialization and covariance inversion edge cases

**Location:** `src/pyneuroglm/regression/posterior.py`, `src/pyneuroglm/regression/sklearn.py`

`initialize_lstsq` could overflow `exp(X @ w0)` on large counts;
`initialize_zero` failed on `mean(y) == 0` and overwrote feature `0` when
`fit_intercept=False`; `np.linalg.inv(H)` did not guarantee SPD covariance.

**Fixed:** Added a finite-objective fallback in `get_posterior_weights`, guarded
`mean(y) <= 0`, forwarded `bias=self.fit_intercept` without mutating
`init_kwargs`, and switched covariance inversion to Cholesky factorization.
