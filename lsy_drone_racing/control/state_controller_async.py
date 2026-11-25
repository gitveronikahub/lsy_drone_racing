"""Isolated route construction and bounded validation for real-time state control."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from multiprocessing.synchronize import Barrier

    from numpy.typing import NDArray

    from lsy_drone_racing.control.state_controller_curve import GateCurveOptimizer
    from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner
    from lsy_drone_racing.control.state_controller_trajectory import PointMassTrajectory

# Only route state crosses the process boundary. MPC/feedback state stays in the
# control process; the worker owns its own map, curve solvers and caches.
ROUTE_FIELDS = (
    "_path",
    "_gate_windows",
    "_route_exit_distances",
    "_route_first_pass",
    "_exit_distance",
    "_route_blocked",
    "_segments",
    "_lengths",
    "_cumulative",
    "_exit_vertex",
    "_commit_exit",
    "_route_progress",
    "_replan_tick",
    "_trajectory",
    "_advance_clearance",
    "_safe_exit_preview",
)

_builder = None


class _FirstLegCurveOptimizer:
    """Fit the measured approach promptly; leave distant fits to the other worker."""

    def __init__(self, optimizer: GateCurveOptimizer) -> None:
        self.optimizer = optimizer
        self.remaining = 1

    def optimize(self, points: NDArray, incoming: NDArray, outgoing: NDArray) -> tuple | None:
        if not self.remaining:
            return None
        self.remaining -= 1
        return self.optimizer.optimize(points, incoming, outgoing)


def initialize_planner(
    settings: dict, lower: NDArray, upper: NDArray, ready: Barrier | None = None
) -> None:
    """Create worker-local geometry/curve solvers, without a tracking MPC."""
    from lsy_drone_racing.control.state_controller_curve import GateCurveOptimizer
    from lsy_drone_racing.control.state_controller_joint import JointGateOptimizer
    from lsy_drone_racing.control.state_controller_main import StateController
    from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner

    global _builder
    _builder = StateController.__new__(StateController)
    for name, value in settings.items():
        setattr(_builder, name, value)
    _builder._planner = LocalTrackPlanner(
        lower,
        upper,
        avoid_unscheduled_openings=True,
        tracking_reserve=settings["_tracking_reserve"],
    )
    _builder._curve_optimizer = GateCurveOptimizer(_builder._planner)
    _builder._joint_optimizer = (
        JointGateOptimizer(_builder._planner, _builder._curve_optimizer)
        if settings["_joint_planning"]
        else None
    )
    _builder._trajectory_curve_cache = {}
    if ready is not None:
        ready.wait(timeout=60)


def build_route(
    revision: int, target: int, tick: int, obs: dict, fit_curves: bool = True
) -> tuple[int, dict]:
    """Build a complete checked route from an immutable observation snapshot."""
    _builder._planner.update(obs)
    _builder._target_pass, _builder._tick = target, tick
    curve_optimizer, joint_optimizer = _builder._curve_optimizer, _builder._joint_optimizer
    if not fit_curves:
        gate = _builder._gate_sequence[target]
        _builder._curve_optimizer = (
            _FirstLegCurveOptimizer(curve_optimizer) if obs["gates_visited"][gate] else None
        )
        _builder._joint_optimizer = None
    try:
        _builder._replan(obs)
    finally:
        _builder._curve_optimizer, _builder._joint_optimizer = curve_optimizer, joint_optimizer
    result = {name: getattr(_builder, name) for name in ROUTE_FIELDS}
    trajectory = result["_trajectory"]
    if trajectory is not None:
        # These callbacks/caches are only used during construction. Do not pickle
        # the worker's map or copy potentially large caches into the control loop.
        trajectory._geometry_signature = None
        trajectory._curve_cache = None
    return revision, result


def checked_route_prefix(
    planner: LocalTrackPlanner,
    trajectory: PointMassTrajectory,
    position: NDArray,
    gate_windows: list,
    gate_ids: NDArray,
    directions: NDArray,
    preview_distance: float,
) -> float:
    """Return the end of the checked near-term route on the current map.

    Preserve only scheduled, correctly directed opening intersections. Recovery
    exceptions apply solely to an initial outward escape, never a later corner.
    """
    start = int(np.searchsorted(trajectory.distance, trajectory.progress, side="right"))
    end = min(
        len(trajectory.distance),
        int(
            np.searchsorted(
                trajectory.distance, trajectory.progress + preview_distance, side="right"
            )
        )
        + 1,
    )
    if start >= end:
        return trajectory.progress
    points = np.vstack((position, trajectory.positions[start:end]))
    source = np.r_[
        np.interp(trajectory.progress, trajectory.distance, trajectory.source_distance),
        trajectory.source_distance[start:end],
    ]
    if not np.isfinite(points).all():
        return trajectory.progress
    clear = planner.clear_segments(points[:-1], points[1:])
    if not clear.all() and not planner.clear_segments(position, position)[0]:
        exits = np.flatnonzero(planner.clear_segments(points, points))
        if len(exits):
            stop = int(exits[0])
            pole_escape = planner.clear_pole_escape(
                points[:stop], points[1 : stop + 1], require_exit=False
            )
            corner_escape = planner.clear_recovery_connections(points[:stop], points[1 : stop + 1])
            clear[:stop] = pole_escape | corner_escape
    opening_clear = planner._clear_opening_intersections(points[:-1], points[1:])
    permissions = np.zeros((len(points) - 1, len(planner.gates)), dtype=bool)
    for (entry, exit_), gate, direction in zip(gate_windows, gate_ids, directions, strict=True):
        scheduled = (source[:-1] >= entry - 1e-7) & (source[1:] <= exit_ + 1e-7)
        if not scheduled.any():
            continue
        first, last = points[:-1][scheduled], points[1:][scheduled]
        normal = planner.rotations[gate, :, 0] * direction
        before, after = (
            (first - planner.gates[gate]) @ normal,
            (last - planner.gates[gate]) @ normal,
        )
        reverse = (before > 1e-9) & (after < -1e-9)
        permissions[scheduled, gate] |= after > before + 1e-10
        opening_clear[scheduled] |= (
            planner._clear_opening_intersections(first, last, allowed_gate=int(gate)) & ~reverse
        )
    local = np.einsum("gij,kgi->kgj", planner.rotations, points[:, None] - planner.gates[None])
    contacts = (np.abs(local[:, :, 0]) < 1e-9) & (np.max(np.abs(local[:, :, 1:]), axis=2) < 0.48)
    opening_clear &= ~np.any((contacts[:-1] | contacts[1:]) & ~permissions, axis=1)
    distance = np.r_[trajectory.progress, trajectory.distance[start:end]]
    invalid = np.flatnonzero(~(clear & opening_clear))
    if len(invalid):
        # End before the first unchecked segment, retaining a small spatial margin.
        return max(trajectory.progress, float(distance[invalid[0]]) - 0.02)
    return float(distance[-1])
