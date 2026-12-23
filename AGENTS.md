# PROJECT KNOWLEDGE BASE

**Updated:** 2026-12-23
**Version:** 0.2.1
**Branch:** main

## OVERVIEW

Python port of [neuroGLM](https://github.com/pillowlab/neuroGLM) for building GLMs of neuronal spike trains. Core stack: NumPy, SciPy, scikit-learn. Python ≥3.11.

## STRUCTURE

```
pyneuroglm/
├── src/pyneuroglm/        # Core library
│   ├── __init__.py        # Public API: Experiment, Trial, Variable, DesignMatrix, Covariate, __version__
│   ├── basis.py           # Temporal basis functions (raised cosine, boxcar)
│   ├── design.py          # Design matrix construction (largest module)
│   ├── experiment.py      # Trial/experiment abstractions
│   ├── util.py            # zscore helper
│   └── regression/        # Bayesian GLM fitting (NO __init__.py - namespace pkg)
│       ├── sklearn.py     # BayesianGLMRegressor (scikit-learn API)
│       ├── posterior.py   # Poisson MAP fitting (damped Newton-Cholesky)
│       ├── likelihood.py  # Poisson log-likelihood functions
│       ├── prior.py       # Prior specification (ridge, gaussian)
│       ├── optim.py       # Objective cache wrapper for SciPy optimizers
│       ├── empirical_bayes.py  # Laplace log-evidence computation
│       └── nonlinearity.py     # exp() activation
├── docs/                  # Project documentation
├── tests/                 # Tests + MATLAB fixtures
├── example/               # tutorial.ipynb + MATLAB reference .mat files
├── CHANGELOG.md           # Release history (Keep a Changelog)
└── tutorial.md            # Walkthrough documentation
```

## WHERE TO LOOK

| Task | Location | Notes |
|------|----------|-------|
| Define experiment structure | `experiment.py` | `Experiment`, `Trial`, `Variable` classes |
| Build design matrix | `design.py` | `DesignMatrix.add_covariate_*` methods |
| Create temporal basis | `basis.py` | `make_smooth_temporal_basis()`, `make_nonlinear_raised_cos()` |
| Fit GLM | `regression/sklearn.py` | `BayesianGLMRegressor` (sklearn-compatible) |
| Compute posterior | `regression/posterior.py` | `get_posterior_weights()` |
| Run tests | `tests/` | Smoke tests + parity/validation tests (some marked `slow`) |
| Usage examples | `tutorial.md`, `example/tutorial.ipynb` | End-to-end walkthrough |

## CODE MAP

| Symbol | Type | Location | Role |
|--------|------|----------|------|
| `Experiment` | Class | experiment.py:61 | Container for trials + variable registry |
| `Trial` | Class | experiment.py:255 | Per-trial data storage |
| `DesignMatrix` | Class | design.py:26 | Builds feature matrices from covariates |
| `Covariate` | Class | design.py:574 | Defines how variables map to features |
| `Basis` | Dataclass | basis.py:20 | Stores basis matrix + reconstruction params |
| `BayesianGLMRegressor` | Class | regression/sklearn.py:79 | sklearn-compatible GLM with empirical Bayes |
| `make_smooth_temporal_basis` | Func | basis.py:51 | Creates raised-cosine basis |
| `conv_basis` | Func | basis.py:189 | Convolves signal with basis |

## CONVENTIONS

### Deviations from Standard
- **No `__init__.py` in `regression/`**: Namespace package. Import modules directly: `from pyneuroglm.regression.sklearn import BayesianGLMRegressor`
- **Build backend**: Uses `uv_build` (not setuptools/hatch). Prefer `uv sync --group dev` over pip
- **Type imports**: Modern style `from collections.abc import Callable` (not `typing.Callable`)

### Coding Style
- PEP 8 with 100-char lines (`ruff` enforced)
- NumPy docstrings (`Parameters`, `Returns`, `Raises`, `Examples` sections)
- 4-space indent, `snake_case` functions, `CapWords` classes
- Absolute imports: `from pyneuroglm.basis import ...`

### Testing
- Test layout mirrors `src/pyneuroglm/`: one test file per module
  - `tests/test_basis.py`, `tests/test_design.py`, `tests/test_experiment.py`
  - `tests/regression/test_*.py` for each regression submodule
  - `tests/regression/conftest.py` for shared fixtures and helpers
- MATLAB parity tests marked `@pytest.mark.slow`, skip if fixtures missing
- MATLAB reference fixture: `tests/basis.npy`
- Tests NOT seeded - uses `np.random.randn()` directly
- Run: `uv run pytest` (all), `uv run pytest -q`, `uv run pytest -m "not slow"`

### Branching & Versioning
- **GitHub Flow**: `main` is the single long-lived branch, always deployable
- Short-lived feature/fix branches merged via PR (e.g., `docs/...`, `fix/...`)
- Trivial one-off changes may be pushed directly to `main`
- **Versioning**: Semantic Versioning (`MAJOR.MINOR.PATCH`) in `pyproject.toml`, mirrored in `CHANGELOG.md` and `pyneuroglm.__version__`
- Tag releases on `main` (e.g., `v0.2.0`) — no release branches

## ANTI-PATTERNS (THIS PROJECT)

- **DO NOT** add `__init__.py` to `regression/` without updating all imports
- **DO NOT** use `pip install` for dev setup - use `uv sync --group dev`
- **DO NOT** commit large binaries - stash reference data in `example/`
- **DO NOT** commit without asking the user first
- **NEVER** embed machine-specific paths or credentials
- **NEVER** suppress type errors with `as any` or `# type: ignore`

## UNIQUE STYLES

- **Basis reconstruction**: `Basis` dataclass stores `func` + `kwargs` to regenerate itself: `basis.func(**basis.kwargs)`
- **MATLAB compatibility**: `basis.npy` fixture loaded with `allow_pickle=True` for dtype preservation
- **Design matrix**: Lazy compilation via `DesignMatrix.compile_design_matrix()`
- **Variable types**: Enum-like `VariableType` with CONTINUOUS, TIMING, VALUE, SPIKE

## COMMANDS

```bash
# Setup
uv sync --group dev              # Install all dependencies

# Test
uv run pytest                    # Run full test suite
uv run pytest -q                 # Quiet mode
uv run pytest tests/test_experiment.py::test_experiment_binfun  # Single test

# Build
uv build                         # Create distribution

# Lint
ruff check .                     # Check linting
ruff format .                    # Format code
```

## NOTES

- **Port of MATLAB neuroGLM**: Some naming/patterns mirror original. See `tutorial.md` for mapping.
- **Binsize matters**: `Experiment.binfun()` converts time→bins. Ensure consistent time units.
- **Test fixture**: `basis.npy` validates `make_nonlinear_raised_cos()` against MATLAB output with exact shape parity (`assert np.allclose(basis.B, B)`).
- **Stale bytecode**: `__pycache__` may contain orphaned `.pyc` for deleted modules (`glm.py`, `negloglik.py`). Safe to delete `__pycache__` dirs if issues arise.
