"""Utility helpers for data preprocessing and normalization."""

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray


def zscore(x: ArrayLike) -> tuple[NDArray, NDArray, NDArray]:
    """
    Compute the z-score of an array along the first axis.

    Parameters
    ----------
    x : array-like
        Input data array.

    Returns
    -------
    z : numpy.ndarray
        Z-scored array with the same shape as `x`. Constant columns are set to 0.
    m : numpy.ndarray
        Mean of `x` along the first axis, shape matches `x` with axis 0 reduced.
    s : numpy.ndarray
        Standard deviation of `x` along the first axis, shape matches `x` with axis 0 reduced.
        Entries corresponding to constant columns (or inputs with fewer than 2 rows) are set
        to ``1.0`` to avoid division by zero.

    Notes
    -----
    The z-score is computed as ``(x - m) / s``, where `m` is the mean and `s` is the unbiased
    standard deviation (ddof=1), guarded against zero variance.
    """
    x = np.asarray(x, dtype=float)
    m = np.mean(x, axis=0, keepdims=True)
    if x.shape[0] < 2:
        warnings.warn("Fewer than 2 samples in zscore; returning zeros with unit scale.")
        s = np.ones_like(m)
        return np.zeros_like(x), m, s

    s = np.std(x, axis=0, keepdims=True, ddof=1)  # unbiased
    zero_std = s == 0
    if np.any(zero_std):
        warnings.warn("Zero standard deviation encountered in zscore; constant columns set to 0.")
        s = np.where(zero_std, 1.0, s)

    z = (x - m) / s
    return z, m, s
