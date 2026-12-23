"""Propagation on integer millisecond grids. Import the explicit ms namespace."""

from importlib.metadata import version

from . import ms

__version__ = version("mc-dagprop")
__all__ = ["__version__", "ms"]
