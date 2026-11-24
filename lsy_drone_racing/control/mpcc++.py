"""File-loader entry point for the MPCC++ controller (importable implementation: mpcc.py)."""

from lsy_drone_racing.control.mpcc import MPCCController as _MPCCController


class MPCCController(_MPCCController):
    """Expose exactly one locally defined controller to ``load_controller``."""
