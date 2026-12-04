"""File-loader entry point for acceleration-based MPCC on the state controller pipeline."""

from lsy_drone_racing.control.acceleration_mpcc import MPCCController as _MPCCController


class MPCCController(_MPCCController):
    """Expose exactly one locally defined controller to ``load_controller``."""
