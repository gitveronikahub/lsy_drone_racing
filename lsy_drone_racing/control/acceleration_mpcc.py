"""MPCC-style racing on the state pipeline's identified acceleration response model.

The checked route, gate ordering, discovery handling, acceleration estimator and Mellinger
command conversion are shared with StateController. Timing is optimized inside the OCP:
position error is split into lag and contour error about a virtual arc-progress state.
No rotor inversion, vertical-only takeoff, or exact centerline terminal equality is used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control.acceleration_mpcc_acados import (
    AcadosContouringMPC,
    ContouringSettings,
)
from lsy_drone_racing.control.state_controller_main import StateController

if TYPE_CHECKING:
    from ml_collections import ConfigDict
    from numpy.typing import NDArray


class MPCCController(StateController):
    """Optimize racing progress with the state controller's lag-aware translational MPC."""

    def __init__(self, obs: dict[str, NDArray], info: dict, config: ConfigDict):
        """Keep the state pipeline's horizon and interface, with contouring QPs in acados."""
        if config.env.control_mode != "state":
            raise ValueError("Acceleration MPCC requires the full-state command interface")
        if config.controller.get("mpc_backend", "acados") != "acados":
            raise ValueError("Acceleration MPCC requires mpc_backend='acados'")
        self._settings = ContouringSettings.from_config(config.controller)
        self._contouring_warm: NDArray | None = None
        self._braking_commands = 0
        self._qp_failures = 0
        self.tracking_recoveries = 0
        super().__init__(obs, info, config)
        self._mpcc_prediction_valid = False
        self._metadata["mpcc_settings"] = str(self._settings)
        for key in (
            "predicted_progress",
            "progress_speed",
            "qp_failures",
            "tracking_recoveries",
            "braking_commands",
            "mpcc_prediction_valid",
        ):
            self._buffers[key] = []

    @property
    def qp_failures(self) -> int:
        """Count unavailable contouring QPs."""
        return self._qp_failures

    @property
    def braking_commands(self) -> int:
        """Count braking fallbacks while a route is available."""
        return self._braking_commands

    def _build_prediction_matrices(self) -> None:
        """Use exactly the state MPC dynamics, bounds and compensation conventions."""
        super()._build_prediction_matrices()
        self._contouring_solver = AcadosContouringMPC(
            self._qp_solver,
            self._prediction_dt,
            self._planner.lower,
            self._planner.upper,
            self._max_speed,
            self._settings,
        )

    def _replan(self, obs: dict[str, NDArray]) -> None:
        """Reuse checked spatial planning and discard predictions in the old arc coordinates."""
        super()._replan(obs)
        self._contouring_warm = None
        self._mpcc_prediction_valid = False
        if self._trajectory is None:
            return
        trajectory = self._trajectory
        # Spatial caps retain curvature, uncertainty and stopping limits. Unlike the
        # tracking time law, they do not prescribe acceleration from a previous start.
        curvature = np.linalg.norm(trajectory.curvatures, axis=1)
        speed = np.minimum(
            self._settings.progress_speed,
            np.sqrt(self._turning_acceleration / np.maximum(curvature, 1e-9)),
        )
        speed[trajectory.sharp_indices] = 0
        for i, (entry, exit_) in enumerate(trajectory.gate_windows):
            gate_id = self._gate_sequence[self._route_first_pass + i]
            limit = (
                self._gate_speed
                if self._planner.gates_visited[gate_id]
                else self._unseen_gate_speed
            )
            if i == 0:
                limit = min(limit, self._capture_speed)
            mask = (trajectory.distance >= entry) & (trajectory.distance <= exit_)
            speed[mask] = np.minimum(speed[mask], limit)
        speed[-1] = 0
        distances = np.diff(trajectory.distance)
        for i in range(len(speed) - 2, -1, -1):
            speed[i] = min(
                speed[i],
                np.sqrt(speed[i + 1] ** 2 + 2 * trajectory.max_acceleration * distances[i]),
            )
        self._progress_speed_limits = speed

    def _path_geometry(self, progress: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Evaluate the existing checked polyline without fitting another spatial spline."""
        trajectory, s = self._trajectory, self._settings
        progress = np.clip(progress, 0, trajectory.distance[-1])
        indices = np.clip(
            np.searchsorted(trajectory.distance, progress, side="right") - 1,
            0,
            len(trajectory.positions) - 2,
        )
        delta = trajectory.positions[indices + 1] - trajectory.positions[indices]
        lengths = trajectory.distance[indices + 1] - trajectory.distance[indices]
        tangent = delta / np.maximum(lengths[:, None], 1e-12)
        fraction = (progress - trajectory.distance[indices]) / np.maximum(lengths, 1e-12)
        position = trajectory.positions[indices] + fraction[:, None] * delta
        axes = np.eye(3)[np.argmin(np.abs(tangent), axis=1)]
        normal = axes - np.sum(axes * tangent, axis=1)[:, None] * tangent
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        frames = np.stack((tangent, normal, np.cross(tangent, normal)), axis=1)
        widths = np.tile([s.lag_limit, s.tunnel_width, s.tunnel_width], (len(progress), 1))
        for i, (_, exit_) in enumerate(self._gate_windows):
            crossing = np.interp(
                exit_ - self._route_exit_distances[i],
                trajectory.source_distance,
                trajectory.distance,
            )
            widths[np.abs(progress - crossing) < 0.10, 1:] = s.gate_width
        return position, frames, widths

    def _solve(self, obs: dict[str, NDArray], position: NDArray, velocity: NDArray) -> NDArray:
        """Optimize progress, refreshing path tangents and gate planes between convex QPs."""
        self._mpcc_prediction_valid = False
        if self._trajectory is None or not len(self._segments):
            return super()._solve(obs, position, velocity)
        n, dt, trajectory = self._horizon_steps, self._prediction_dt, self._trajectory
        measured_progress = trajectory.progress
        end = float(trajectory.distance[-1])
        if (
            self._commit_exit
            and not self._safe_exit_preview
            and int(obs["n_gates_passed"]) <= self._target_pass
        ):
            end = float(trajectory.gate_windows[self._target_pass - self._route_first_pass, 1])
        state = np.r_[
            obs["pos"],
            obs["vel"],
            self._estimated_acceleration,
            self._command_gain * self._previous_command + self._disturbance,
            measured_progress,
        ]
        if self._contouring_warm is None:
            progress = np.interp(
                self._reference_progress, trajectory.source_distance, trajectory.distance
            )
            warm = np.zeros((n, 5))
            warm[:, 3] = np.maximum(0, np.diff(np.r_[measured_progress, progress]) / dt)
        else:
            warm = self._contouring_warm.copy()
            progress = np.minimum(end, measured_progress + dt * np.cumsum(warm[:, 3]))
        lower = np.maximum(
            -self._max_acceleration, self._disturbance - self._command_gain * self._command_limit
        )
        upper = np.minimum(
            self._max_acceleration, self._disturbance + self._command_gain * self._command_limit
        )
        elapsed = 0.0
        accepted = None
        accepted_status = ""
        for _ in range(int(self._settings.iterations)):
            reference, frames, widths = self._path_geometry(progress)
            self._reference_progress = np.interp(
                progress, trajectory.distance, trajectory.source_distance
            )
            normals, offsets, fractions = self._stage_halfspaces(obs, reference)
            # Evaluate the spatial envelope at the stage midpoint so the last stage
            # may reach a zero-speed endpoint without being frozen for its entire dt.
            midpoint = 0.5 * (np.r_[measured_progress, progress[:-1]] + progress)
            limits = np.interp(midpoint, trajectory.distance, self._progress_speed_limits)
            try:
                states, control = self._contouring_solver.solve(
                    state,
                    progress,
                    reference,
                    frames,
                    widths,
                    limits,
                    end,
                    normals,
                    offsets,
                    fractions,
                    np.tile(lower, (n, 1)),
                    np.tile(upper, (n, 1)),
                    warm,
                )
                elapsed += self._contouring_solver.solve_time_s
                stats = self._contouring_solver.stats()
                self.last_solver_status = stats["return_status"]
                if not stats["success"]:
                    break
                accepted = states, control
                accepted_status = self.last_solver_status
                progress, warm = states[1:, 12], control
            except RuntimeError as error:
                self.last_solver_status = str(error)
                break
        self.mpc_solve_time_s = elapsed
        if accepted is not None:
            states, control = accepted
            self.last_solver_status = accepted_status
            self.predicted_positions = states[1:, :3].copy()
            self.predicted_progress = states[1:, 12].copy()
            self._reference_progress = np.interp(
                self.predicted_progress, trajectory.distance, trajectory.source_distance
            )
            self._mpcc_prediction_valid = True
            reference, frames, _ = self._path_geometry(self.predicted_progress[:1])
            self._last_ref_pos = reference[0].copy()
            self._last_ref_vel = frames[0, 0] * control[0, 3]
            self._contouring_warm = np.vstack((control[1:], control[-1]))
            return control[0, :3]
        self._qp_failures += 1
        self._contouring_warm = None
        # A fresh tracking QP retains the same observed geometry and hard command
        # limits. Resort to the state controller's braking only if that also fails.
        reason = self.last_solver_status
        failures = self.solver_failures
        recovery_position, recovery_velocity = super()._references(obs)
        self.mpc_solve_time_s = 0.0
        acceleration = super()._solve(obs, recovery_position, recovery_velocity)
        self.mpc_solve_time_s += elapsed
        if self.solver_failures == failures:
            self.tracking_recoveries += 1
            self.solver_failures += 1
            self.last_solver_status = f"tracking recovery after {reason}"
        else:
            self._braking_commands += 1
        return acceleration

    def _log_step(
        self, t0: float, obs: dict[str, NDArray], info: dict | None, action: NDArray
    ) -> None:
        """Extend shared telemetry with current contouring progress and recovery counters."""
        super()._log_step(t0, obs, info, action)
        if not self._log_enabled:
            return
        self._buffers["predicted_progress"].append(
            self.predicted_progress.copy()
            if self._mpcc_prediction_valid
            else np.full(self._horizon_steps, np.nan)
        )
        self._buffers["progress_speed"].append(
            float(np.linalg.norm(self._last_ref_vel)) if self._mpcc_prediction_valid else np.nan
        )
        self._buffers["mpcc_prediction_valid"].append(self._mpcc_prediction_valid)
        self._buffers["qp_failures"].append(self.qp_failures)
        self._buffers["tracking_recoveries"].append(self.tracking_recoveries)
        self._buffers["braking_commands"].append(self.braking_commands)
