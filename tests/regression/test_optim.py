"""Tests for pyneuroglm.regression.optim."""

import numpy as np
from scipy.optimize import minimize

from pyneuroglm.regression.optim import Objective


def _quadratic(x):
    """Quadratic objective returning (value, gradient, Hessian)."""
    v = float(np.sum(x**2))
    g = 2 * x.copy()
    H = 2 * np.eye(len(x))
    return v, g, H


def test_cache_invalidates_on_inplace_mutation():
    """Cache must recompute when the same array object is mutated in place."""
    obj = Objective(_quadratic)

    x = np.array([1.0, 2.0])
    v1 = obj.function(x)
    assert v1 == 5.0

    x[:] = [3.0, 4.0]
    v2 = obj.function(x)
    assert v2 == 25.0


def test_cache_hit_and_miss():
    """Cache should hit for equal values and miss for different values."""
    call_count = 0

    def counting_quad(x):
        nonlocal call_count
        call_count += 1
        return _quadratic(x)

    obj = Objective(counting_quad)

    # First call computes
    obj.function(np.array([1.0, 2.0]))
    assert call_count == 1

    # Same values, different object -- cache hit
    obj.gradient(np.array([1.0, 2.0]))
    assert call_count == 1

    obj.hessian(np.array([1.0, 2.0]))
    assert call_count == 1

    # Different values -- cache miss
    obj.function(np.array([3.0, 4.0]))
    assert call_count == 2


def test_flip_sign():
    """flip_sign=True should negate all returned values."""
    obj = Objective(_quadratic, flip_sign=True)

    x = np.array([1.0, 2.0])
    assert obj.function(x) == -5.0
    np.testing.assert_array_equal(obj.gradient(x), np.array([-2.0, -4.0]))
    np.testing.assert_array_equal(obj.hessian(x), -2 * np.eye(2))


def test_optimizer_convergence():
    """Objective cache should not break scipy trust-ncg convergence."""

    def rosenbrock(x):
        v = 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
        g = np.array(
            [-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)]
        )
        H = np.array(
            [[-400 * (x[1] - 3 * x[0] ** 2) + 2, -400 * x[0]], [-400 * x[0], 200]]
        )
        return float(v), g, H

    obj = Objective(rosenbrock)
    result = minimize(
        obj.function, np.array([0.5, 0.5]),
        method="trust-ncg", jac=obj.gradient, hess=obj.hessian,
        options={"gtol": 1e-8},
    )

    assert result.success
    np.testing.assert_allclose(result.x, [1.0, 1.0], atol=1e-5)


def test_cache_invalidates_on_different_args():
    """Cache must recompute when extra *args objects change at the same x."""
    call_count = 0

    def scaled_quad(x, scale):
        nonlocal call_count
        call_count += 1
        return float(scale * np.sum(x**2)), 2 * scale * x, 2 * scale * np.eye(len(x))

    obj = Objective(scaled_quad)
    x = np.array([1.0, 2.0])
    s1 = np.array(1.0)
    s2 = np.array(3.0)

    assert obj.function(x, s1) == 5.0
    assert obj.function(x, s2) == 15.0
    assert call_count == 2
