"""Tests for pyneuroglm.basis."""

from pathlib import Path

import numpy as np
import pytest

from pyneuroglm.basis import (
    make_smooth_temporal_basis,
    conv_basis,
    make_nonlinear_raised_cos,
    delta_stim,
)
from pyneuroglm.experiment import Experiment


def test_make_smooth_temporal_basis():
    """Validate raised cosine basis regeneration matches stored data."""
    expt = Experiment(time_unit="ms", binsize=10, eid=1)
    basis = make_smooth_temporal_basis("raised cosine", 100, 5, expt.binfun)
    basis_boot = basis.func(**basis.kwargs)
    assert np.all(basis.B == basis_boot.B)


def test_make_smooth_temporal_basis_validation():
    """Smooth temporal basis validates n_bases >= 1, duration > 0, and boxcar bounds."""
    expt = Experiment(time_unit="ms", binsize=10, eid=1)
    with pytest.raises(ValueError, match="cannot exceed n_bins"):
        make_smooth_temporal_basis("boxcar", 20, 5, expt.binfun)
    with pytest.raises(ValueError, match="n_bases"):
        make_smooth_temporal_basis("boxcar", 100, 0, expt.binfun)
    with pytest.raises(ValueError, match="n_bases"):
        make_smooth_temporal_basis("raised cosine", 100, 0, expt.binfun)
    with pytest.raises(ValueError, match="duration"):
        make_smooth_temporal_basis("raised cosine", 0, 5, expt.binfun)


def test_conv_basis():
    """Ensure convolution helper yields expected matrix shape."""
    expt = Experiment(time_unit="ms", binsize=10, eid=1)
    B = make_smooth_temporal_basis("raised cosine", 100, 5, expt.binfun)
    x = np.random.default_rng(0).standard_normal((100, 2))
    X = conv_basis(x, B, offset=5)
    assert X.shape == (100, 10)
    X = conv_basis(x, B, offset=-5)
    assert X.shape == (100, 10)


def test_make_nonlinear_raised_cos():
    """Verify nonlinear raised cosine basis matches MATLAB reference data exactly."""
    basis_matlab = np.load(Path(__file__).parent / "basis.npy", allow_pickle=True)
    B = basis_matlab["B"][()]
    param = basis_matlab["param"][()]
    n_bases, binsize, end_points, nl_offset = param.tolist()

    basis = make_nonlinear_raised_cos(n_bases, binsize, end_points, nl_offset)

    basis_recons = basis.func(**basis.kwargs)
    assert np.all(basis.B == basis_recons.B)
    assert basis.B.shape == B.shape
    assert np.allclose(basis.B, B)
    assert np.isclose(basis.centers[0], end_points[0])
    assert np.isclose(basis.centers[-1], end_points[1])


def test_make_nonlinear_raised_cos_nonunit_binsize():
    """Nonlinear raised cosine basis must evaluate in ms even when binsize_in_ms != 1."""
    basis_1ms = make_nonlinear_raised_cos(10, 1.0, (0.0, 100.0), 10.0)
    basis_10ms = make_nonlinear_raised_cos(10, 10.0, (0.0, 100.0), 10.0)

    # Sampling the same continuous basis at 10 ms must match every 10th sample of the 1 ms basis
    np.testing.assert_allclose(basis_10ms.B, basis_1ms.B[::10], atol=1e-12)
    # Last basis vector should peak at 100 ms (tr = 10 bins * 10 ms/bin)
    peak_time_ms = basis_10ms.tr[int(np.argmax(basis_10ms.B[:, -1]))] * 10.0
    assert np.isclose(peak_time_ms, 100.0)
    assert np.isclose(basis_10ms.B[:, -1].max(), 1.0)
    # Centers should lie on [0.0, 100.0] ms (not shifted by +nl_offset_in_ms)
    assert np.isclose(basis_10ms.centers[0], 0.0)
    assert np.isclose(basis_10ms.centers[-1], 100.0)


def test_make_nonlinear_raised_cos_validation():
    """Invalid n_bases, endpoints, or log-domain shift must raise ValueError."""
    with pytest.raises(ValueError, match="n_bases"):
        make_nonlinear_raised_cos(1, 10.0, (0.0, 100.0), 1.0)
    with pytest.raises(ValueError, match="end_points_in_ms"):
        make_nonlinear_raised_cos(5, 10.0, (100.0, 100.0), 1.0)
    with pytest.raises(ValueError, match="nl_offset_in_ms"):
        make_nonlinear_raised_cos(5, 1.0, (-10.0, 100.0), 5.0)


def test_delta_stim_filters_negative_indices():
    """delta_stim must silently ignore negative bin indices."""
    bt = np.array([-2, -1, 0, 3, 5, 10])
    n_bins = 8
    stim = delta_stim(bt, n_bins)

    assert stim.shape == (n_bins, 1)
    expected = np.zeros((n_bins, 1))
    expected[0] = 1.0
    expected[3] = 1.0
    expected[5] = 1.0
    np.testing.assert_array_equal(stim, expected)
