"""Public package API exports for pyneuroglm."""

from importlib.metadata import PackageNotFoundError, version

from .design import Covariate, DesignMatrix
from .experiment import Experiment, Trial, Variable

try:
    __version__ = version("pyneuroglm")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "Covariate",
    "DesignMatrix",
    "Experiment",
    "Trial",
    "Variable",
    "__version__",
]
