"""Tests for pyneuroglm.experiment."""

import numpy as np
import pytest

from pyneuroglm.experiment import Experiment, Trial, Variable


def test_experiment_binfun():
    """Ensure experiment bins events as expected."""
    expt = Experiment(time_unit="ms", binsize=10, eid=1)
    assert expt.binfun(0, True) == 1
    with pytest.raises(ValueError, match="non-negative"):
        expt.binfun(-1.0)


def test_experiment_rejects_nonpositive_binsize():
    """Experiment must reject binsize <= 0."""
    with pytest.raises(ValueError, match="binsize"):
        Experiment(time_unit="ms", binsize=0, eid=1)
    with pytest.raises(ValueError, match="binsize"):
        Experiment(time_unit="ms", binsize=-5, eid=1)


def test_experiment_add_trial_allows_empty_timing_and_validates_bounds():
    """Empty timing arrays (0 events) are valid; out-of-range timings raise ValueError."""
    expt = Experiment(time_unit="ms", binsize=10, eid=1)
    expt.register_timing("cue", "Cue")

    trial_empty = Trial(tid=0, duration=100)
    trial_empty["cue"] = np.array([])
    expt.add_trial(trial_empty)
    assert 0 in expt.trials

    trial_bad = Trial(tid=1, duration=100)
    trial_bad["cue"] = np.array([10.0, 120.0])
    with pytest.raises(ValueError, match="Timing variable"):
        expt.add_trial(trial_bad)


def test_variable():
    """Check variable dataclass fields are populated."""
    v = Variable("label", "description", "type", 2)
    assert v.label == "label"
    assert v.description == "description"
    assert v.type == "type"
    assert v.ndim == 2


def test_trial():
    """Confirm trial indexing stores arrays."""
    trial = Trial(1, 10)
    trial["a"] = np.zeros(100)
    assert trial["a"].shape == (100,)
