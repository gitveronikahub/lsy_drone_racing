"""Receding-horizon translational control through the Crazyflie full-state interface.

A visibility route is fitted with checked gate-to-gate curves and timed with a point-mass
model. A warm-started quadratic program tracks the resulting position/velocity references
from measured state, including inner-loop acceleration lag and bounded command rates.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from crazyflow.sim.visualize import draw_line, draw_points

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.state_controller_curve import GateCurveOptimizer
from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner
from lsy_drone_racing.control.state_controller_trajectory import PointMassTrajectory

if TYPE_CHECKING:
    from crazyflow import Sim
    from ml_collections import ConfigDict
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class StateController(Controller):
    """Plan and control local gate manoeuvres using a linear acceleration MPC."""

    def __init__(self, obs: dict[str, NDArray], info: dict, config: ConfigDict):
        """Build the prediction matrices and the first observable local route."""
        super().__init__(obs, info, config)
        self._config = config
        self._needs_reset = False
        self._trajectory_curve_cache: dict[bytes, tuple] = {}
        self._dt = 1 / config.env.freq
        self._horizon_steps = 10
        self._prediction_dt = 0.06
        self._max_speed = 6.5  # Per-axis velocity bound, m/s.
        self._max_acceleration = 15.4  # Per-axis acceleration bound, m/s².
        self._max_jerk = 120.0  # Per-axis command slew limit, m/s³.
        self._prediction_jerk = 45.0  # Smoother future inputs over the coarser prediction grid.
        self._gate_speed = 4.0
        self._unseen_gate_speed = 2.0
        self._capture_speed = 2.2  # Recover alignment after measuring a new gate pose.
        self._trajectory_acceleration = 13.0  # Along-curve acceleration/braking, m/s².
        self._turning_acceleration = 12.0
        self._takeoff_acceleration = 6.0
        self._command_limit = 11.0
        self._gate_sequence = np.array(obs["gate_sequence"], dtype=int, copy=True)
        self._gate_directions = np.array(obs["gate_sequence_direction"], dtype=int, copy=True)
        self.current_gate_pass_idx = int(obs["n_gates_passed"])
        self._target_pass = min(self.current_gate_pass_idx, len(self._gate_sequence) - 1)
        self._previous_acceleration = np.zeros(3)
        self._previous_command = np.zeros(3)
        self._previous_velocity = np.array(obs["vel"], dtype=float, copy=True)
        self._estimated_acceleration = np.zeros(3)
        self._response_time = np.array([0.11, 0.11, 0.06])
        # Approximate gain of the nominal cf21B full-state/inner-loop response.
        self._command_gain = 1.4
        self._disturbance = np.zeros(3)
        self._tick = 0
        self.solver_failures = 0
        self.last_solver_status = "initializing"
        self.predicted_positions = np.asarray(obs["pos"])[None, :].copy()
        limits = config.env.track.safety_limits
        self._planner = LocalTrackPlanner(limits.pos_limit_low, limits.pos_limit_high)
        self._planner.update(obs)
        self._curve_optimizer = GateCurveOptimizer(self._planner)
        self._build_prediction_matrices()
        self._replan(obs)

    def _build_prediction_matrices(self) -> None:
        """Condense position/velocity dynamics with first-order inner-loop response."""
        n, dt = self._horizon_steps, self._prediction_dt
        tau = self._response_time
        decay = np.exp(-dt / tau)
        velocity_response = tau * (1 - decay)
        position_response = tau * dt - tau**2 * (1 - decay)
        dynamics = np.eye(9)
        dynamics[:3, 3:6] = dt * np.eye(3)
        dynamics[:3, 6:9] = np.diag(position_response)
        dynamics[3:6, 6:9] = np.diag(velocity_response)
        dynamics[6:9, 6:9] = np.diag(decay)
        inputs = np.vstack(
            (
                np.diag(0.5 * dt**2 - position_response),
                np.diag(dt - velocity_response),
                np.diag(1 - decay),
            )
        )
        self._position_matrix = np.zeros((3 * n, 3 * n))
        self._velocity_matrix = np.zeros((3 * n, 3 * n))
        self._free_position_matrix = np.zeros((3 * n, 9))
        self._free_velocity_matrix = np.zeros((3 * n, 9))
        response, free = np.zeros((9, 3 * n)), np.eye(9)
        for stage in range(n):
            response = dynamics @ response
            response[:, 3 * stage : 3 * stage + 3] += inputs
            free = dynamics @ free
            self._position_matrix[3 * stage : 3 * stage + 3] = response[:3]
            self._velocity_matrix[3 * stage : 3 * stage + 3] = response[3:6]
            self._free_position_matrix[3 * stage : 3 * stage + 3] = free[:3]
            self._free_velocity_matrix[3 * stage : 3 * stage + 3] = free[3:6]
        self._difference_matrix = np.eye(3 * n) - np.eye(3 * n, k=-3)
        self._position_weights = np.tile([300.0, 300.0, 400.0], n)
        p, v, d = self._position_matrix, self._velocity_matrix, self._difference_matrix
        self._hessian = 2 * (
            p.T @ (self._position_weights[:, None] * p)
            + 6 * v.T @ v
            + 0.08 * np.eye(3 * n)
            + 0.2 * d.T @ d
        )
        self._jerk_steps = np.r_[
            np.full(3, self._command_gain * self._max_jerk * self._dt),
            np.full(3 * (n - 1), self._prediction_jerk * dt),
        ]
        # Geometry/velocity slacks allow recovery after sudden measurement updates.
        self._slack_matrix = np.repeat(np.eye(n), 3, axis=0)
        # Reserve six crossing-corridor faces and one forward-commitment halfspace.
        self._planes_per_stage = len(self._planner.obstacles) + len(self._planner.box_centres) + 7
        self._qp_rows = 15 * n + n * self._planes_per_stage
        self._qp_hessian = np.zeros((4 * n, 4 * n))
        self._qp_hessian[: 3 * n, : 3 * n] = self._hessian
        self._qp_hessian[3 * n :, 3 * n :] = 2e4 * np.eye(n)
        # Expose the causal block sparsity rather than factoring structural zeros at every step.
        pattern = np.zeros((self._qp_rows, 4 * n), dtype=bool)
        pattern[: 3 * n, : 3 * n] = self._difference_matrix != 0
        pattern[3 * n : 15 * n, : 3 * n] = np.tile(np.abs(self._velocity_matrix) > 0, (4, 1))
        pattern[3 * n : 15 * n, 3 * n :] = np.tile(self._slack_matrix != 0, (4, 1))
        for stage in range(n):
            rows = slice(
                15 * n + stage * self._planes_per_stage,
                15 * n + (stage + 1) * self._planes_per_stage,
            )
            pattern[rows, : 3 * (stage + 1)] = True
            pattern[rows, 3 * n + stage] = True
        row, column = np.nonzero(pattern)
        constraint_sparsity = ca.Sparsity.triplet(
            self._qp_rows, 4 * n, row.tolist(), column.tolist()
        )
        row, column = np.nonzero(self._qp_hessian)
        hessian_sparsity = ca.Sparsity.triplet(4 * n, 4 * n, row.tolist(), column.tolist())
        self._qp_solver = ca.conic(
            "state_mpc",
            "osqp",
            {"h": hessian_sparsity, "a": constraint_sparsity},
            {
                "error_on_fail": False,
                "osqp": {"verbose": False, "eps_abs": 1e-3, "eps_rel": 1e-3, "max_iter": 3000},
            },
        )
        self._qp_warm_start = np.zeros(4 * n)
        self._qp_dual = np.zeros(self._qp_rows)
        self._qp_bound_dual = np.zeros(4 * n)
        self._qp_lower = np.r_[np.full(3 * n, -self._max_acceleration), np.zeros(n)]
        self._qp_upper = np.r_[np.full(3 * n, self._max_acceleration), np.full(n, np.inf)]

    def _replan(self, obs: dict[str, NDArray]) -> None:
        """Repair the remaining full route from measured state after a map discovery."""
        # Keep the last valid clearance if a discovery temporarily blocks this route.
        previous_exit = getattr(self, "_exit_distance", 0.20)
        self._path = np.asarray(obs["pos"], dtype=float)[None, :]
        self._gate_windows = []
        self._route_exit_distances = []
        self._route_first_pass = self._target_pass
        self._exit_distance = 0.0
        length = 0.0
        # Plan all remaining gate passes. Passing a gate moves a cursor through this
        # route; discoveries repair it from measured state and retain cached distant curves.
        for pass_idx in range(self._target_pass, len(self._gate_sequence)):
            gate_id = self._gate_sequence[pass_idx]
            if pass_idx == self._target_pass and int(obs["n_gates_passed"]) > pass_idx:
                normal = self._planner.rotations[gate_id, :, 0] * self._gate_directions[pass_idx]
                route, exit_distance = None, 0.0
                for distance in (0.35, 0.28, 0.22, 0.18, 0.16):
                    endpoint = self._planner.gates[gate_id] + normal * distance
                    route = self._planner._connector(self._path[-1], endpoint)
                    if route is not None:
                        exit_distance = distance
                        break
            else:
                route, exit_distance = self._planner.gate_path(
                    self._path[-1], gate_id, self._gate_directions[pass_idx]
                )
            if route is None:
                break
            if pass_idx == self._target_pass:
                self._exit_distance = exit_distance
            extension = np.linalg.norm(np.diff(route, axis=0), axis=-1).sum()
            gate_start = length + extension - exit_distance
            length += extension
            self._gate_windows.append((max(0.0, gate_start - 0.35), length))
            self._route_exit_distances.append(exit_distance)
            self._path = np.vstack((self._path, route[1:]))
        self._route_blocked = not self._gate_windows
        if self._route_blocked:
            self._exit_distance = previous_exit
        keep = np.r_[True, np.linalg.norm(np.diff(self._path, axis=0), axis=-1) > 1e-6]
        self._path = self._path[keep]
        self._segments = np.diff(self._path, axis=0)
        self._lengths = np.linalg.norm(self._segments, axis=-1)
        self._cumulative = np.r_[0, np.cumsum(self._lengths)]
        self._exit_vertex = 0
        self._commit_exit = False
        self._route_progress = 0.0
        self._replan_tick = self._tick
        self._trajectory = None
        self._advance_clearance = self._exit_distance
        if len(self._segments):
            indices = self._gate_sequence[
                self._target_pass : self._target_pass + len(self._gate_windows)
            ]
            acceleration = (
                self._takeoff_acceleration
                if obs["pos"][2] < 0.30
                else self._trajectory_acceleration
            )
            self._trajectory = PointMassTrajectory(
                self._path,
                self._planner.clear_segments,
                self._gate_windows,
                self._planner.gates[indices],
                self._planner.gates_visited[indices],
                obs["vel"],
                max_speed=self._max_speed,
                max_acceleration=acceleration,
                turning_acceleration=self._turning_acceleration,
                gate_speed=self._gate_speed,
                unseen_gate_speed=self._unseen_gate_speed,
                curve_cache=self._trajectory_curve_cache,
                geometry_signature=self._planner._route_signature,
                curve_optimizer=self._curve_optimizer,
                capture_speed=self._capture_speed,
            )
        self._safe_exit_preview = False
        self._select_route_pass()

    def _select_route_pass(self) -> None:
        """Advance the gate cursor while preserving the planned curve and its time law."""
        index = self._target_pass - self._route_first_pass
        if self._trajectory is None or self._route_blocked or index >= len(self._gate_windows):
            return
        self._exit_distance = self._route_exit_distances[index]
        window = self._gate_windows[index]
        vertex = int(np.argmin(np.abs(self._cumulative - window[1])))
        tangent = self._segments / self._lengths[:, None]
        self._exit_vertex = vertex
        self._commit_exit = (
            0 < vertex < len(self._segments) and np.dot(tangent[vertex - 1], tangent[vertex]) < 0
        )
        self._advance_clearance = self._exit_distance
        gate_id = self._gate_sequence[self._target_pass]
        self._safe_exit_preview = self._has_safe_continuation(index)
        normal = self._planner.rotations[gate_id, :, 0] * self._gate_directions[self._target_pass]
        mask = (self._trajectory.source_distance >= window[1] - self._exit_distance) & (
            self._trajectory.source_distance <= window[1] + 0.1
        )
        if np.any(mask):
            peak = np.max(
                (self._trajectory.positions[mask] - self._planner.gates[gate_id]) @ normal
            )
            self._advance_clearance = min(self._exit_distance, max(0.05, peak))

    def _has_safe_continuation(self, index: int) -> bool:
        """Allow lookahead around a frame only when the curve avoids its opening on return."""
        if index + 1 >= len(self._gate_windows):
            return False
        gate_id = self._gate_sequence[self._target_pass]
        start = self._gate_windows[index][1] - self._exit_distance
        end = self._gate_windows[index + 1][1] - self._route_exit_distances[index + 1]
        mask = (self._trajectory.source_distance >= start - 1e-7) & (
            self._trajectory.source_distance <= end + 1e-7
        )
        local = (self._trajectory.positions[mask] - self._planner.gates[gate_id]) @ (
            self._planner.rotations[gate_id]
        )
        if len(local) < 2:
            return False
        axial = local[:, 0] * self._gate_directions[self._target_pass]
        for i in np.flatnonzero((axial[:-1] > 1e-7) & (axial[1:] <= 0)):
            fraction = axial[i] / (axial[i] - axial[i + 1])
            crossing = local[i] + fraction * (local[i + 1] - local[i])
            if np.max(np.abs(crossing[1:])) < 0.48:
                return False
        return True

    def _references(self, obs: dict[str, NDArray]) -> tuple[NDArray, NDArray]:
        """Sample the point-mass trajectory from measured progress through the current pass."""
        if not len(self._segments) or self._trajectory is None:
            # Holding a measured point outside the planning bounds prevents every retry.
            # Return inside along a geometry-checked segment before planning a new route.
            margin = np.minimum(0.10, (self._planner.upper - self._planner.lower) / 4)
            target = np.clip(
                self._path[0], self._planner.lower + margin, self._planner.upper - margin
            )
            if not self._planner.clear_segments(self._path[0], target, check_bounds=False)[0]:
                target = self._path[0]
            return np.tile(target, (self._horizon_steps, 1)), np.zeros((self._horizon_steps, 3))
        position, velocity, self._reference_progress = self._trajectory.references(
            obs["pos"],
            obs["vel"],
            self._horizon_steps,
            self._prediction_dt,
            self._gate_windows[self._target_pass - self._route_first_pass][1],
            self._commit_exit and not self._safe_exit_preview,
            int(obs["n_gates_passed"]) > self._target_pass,
        )
        self._route_progress = float(
            np.interp(
                self._trajectory.progress,
                self._trajectory.distance,
                self._trajectory.source_distance,
            )
        )
        return position, velocity

    def _solve(self, obs: dict[str, NDArray], position: NDArray, velocity: NDArray) -> NDArray:
        """Solve the constrained QP; return bounded braking on a failed or nonfinite solve."""
        n = self._horizon_steps
        state = np.r_[obs["pos"], obs["vel"], self._estimated_acceleration]
        free_position = self._free_position_matrix @ state
        free_velocity = self._free_velocity_matrix @ state
        previous = np.r_[self._previous_acceleration, np.zeros(3 * (n - 1))]
        gradient = 2 * (
            self._position_matrix.T
            @ (self._position_weights * (free_position - position.reshape(-1)))
            + 6 * self._velocity_matrix.T @ (free_velocity - velocity.reshape(-1))
            - 0.2 * self._difference_matrix.T @ previous
        )
        previous_input = np.r_[
            self._command_gain * self._previous_command + self._disturbance, np.zeros(3 * (n - 1))
        ]
        matrix = np.zeros((self._qp_rows, 4 * n))
        lower = np.full(self._qp_rows, -np.inf)
        upper = np.full(self._qp_rows, np.inf)
        matrix[: 3 * n, : 3 * n] = self._difference_matrix
        lower[: 3 * n] = previous_input - self._jerk_steps
        upper[: 3 * n] = previous_input + self._jerk_steps
        matrix[3 * n : 15 * n, : 3 * n] = np.vstack(
            (
                self._velocity_matrix,
                -self._velocity_matrix,
                self._position_matrix,
                -self._position_matrix,
            )
        )
        matrix[3 * n : 15 * n, 3 * n :] = -np.tile(self._slack_matrix, (4, 1))
        upper[3 * n : 15 * n] = np.r_[
            self._max_speed - free_velocity,
            self._max_speed + free_velocity,
            np.tile(self._planner.upper, n) - free_position,
            -np.tile(self._planner.lower, n) + free_position,
        ]
        if len(self._segments):
            # Once the reference crosses the current gate, keep its predicted positions
            # beyond the crossing plane until actual passage/clearance advances the target.
            # Otherwise an upcoming reversal can pull the whole prediction back in front
            # of the gate and leave a stable equilibrium that never registers a pass.
            gate_id = self._gate_sequence[self._target_pass]
            normal = (
                self._planner.rotations[gate_id, :, 0] * self._gate_directions[self._target_pass]
            )
            crossing = (
                self._gate_windows[self._target_pass - self._route_first_pass][1]
                - self._exit_distance
            )
            progress = np.asarray(self._reference_progress) - crossing
            stage = np.flatnonzero(progress >= 0)
            if self._safe_exit_preview and len(stage):
                local = (position - self._planner.gates[gate_id]) @ self._planner.rotations[gate_id]
                cleared = np.flatnonzero(
                    (progress >= 0) & (np.max(np.abs(local[:, 1:]), axis=1) >= 0.48)
                )
                if len(cleared):
                    # After going around the frame, the turn may cross its extended
                    # infinite plane. Keep at least the first committed crossing stage.
                    stage = stage[stage <= max(stage[0], cleared[0] - 1)]
            clearance = np.minimum(
                np.maximum((position[stage] - self._planner.gates[gate_id]) @ normal, 0.0),
                min(0.20, max(0.0, self._exit_distance - 0.02)),
            )
            rows = 15 * n + stage * self._planes_per_stage + self._planes_per_stage - 1
            prediction = self._position_matrix.reshape(n, 3, -1)[stage]
            matrix[rows, : 3 * n] = -np.einsum("i,kij->kj", normal, prediction)
            matrix[rows, 3 * n + stage] = -1
            upper[rows] = (
                free_position.reshape(n, 3)[stage] - self._planner.gates[gate_id]
            ) @ normal - clearance
        self._gate_crossing_constraints(obs, position, free_position, matrix, upper)
        stage, normal, offset = self._planner.separating_planes(position)
        if len(stage):
            order = np.argsort(stage, kind="stable")
            stage, normal, offset = stage[order], normal[order], offset[order]
            group_starts = np.r_[0, np.flatnonzero(np.diff(stage)) + 1]
            within_stage = np.arange(len(stage)) - np.repeat(
                group_starts, np.diff(np.r_[group_starts, len(stage)])
            )
            prediction = self._position_matrix.reshape(n, 3, -1)[stage]
            rows = 15 * n + stage * self._planes_per_stage + within_stage
            matrix[rows, : 3 * n] = -np.einsum("ki,kij->kj", normal, prediction)
            matrix[rows, 3 * n + stage] = -1
            upper[rows] = np.sum(normal * free_position.reshape(n, 3)[stage], axis=-1) - offset
        # Keep planned effective inputs inside the range that survives command conversion.
        # Otherwise the QP can predict accelerations that are clipped before transmission.
        input_lower, input_upper = self._qp_lower.copy(), self._qp_upper.copy()
        command_offset = np.tile(self._disturbance, n)
        effective_limit = self._command_gain * self._command_limit
        input_lower[: 3 * n] = np.maximum(input_lower[: 3 * n], command_offset - effective_limit)
        input_upper[: 3 * n] = np.minimum(input_upper[: 3 * n], command_offset + effective_limit)
        try:
            result = self._qp_solver(
                h=self._qp_hessian,
                g=np.r_[gradient, np.full(n, 10.0)],
                a=matrix,
                lba=lower,
                uba=upper,
                lbx=input_lower,
                ubx=input_upper,
                x0=self._qp_warm_start,
                lam_a0=self._qp_dual,
                lam_x0=self._qp_bound_dual,
            )
            stats = self._qp_solver.stats()
            solution = np.asarray(result["x"]).reshape(-1)
            self.last_solver_status = str(stats["return_status"])
            if stats["success"] and np.all(np.isfinite(solution)):
                self._qp_warm_start = np.r_[
                    solution[3 : 3 * n],
                    solution[3 * n - 3 : 3 * n],
                    solution[3 * n + 1 :],
                    solution[-1],
                ]
                self._qp_dual = np.asarray(result["lam_a"]).reshape(-1)
                self._qp_bound_dual = np.asarray(result["lam_x"]).reshape(-1)
                self.predicted_positions = (
                    free_position + self._position_matrix @ solution[: 3 * n]
                ).reshape(n, 3)
                return solution[:3]
        except RuntimeError as error:
            self.last_solver_status = str(error)
        self.solver_failures += 1
        if self.solver_failures == 1:
            logger.debug("State MPC uses braking fallback: %s", self.last_solver_status)
        self._qp_warm_start.fill(0)
        self._qp_dual.fill(0)
        self._qp_bound_dual.fill(0)
        return np.clip(-2 * obs["vel"], -self._max_acceleration, self._max_acceleration)

    def _gate_crossing_constraints(
        self,
        obs: dict[str, NDArray],
        reference: NDArray,
        free_position: NDArray,
        matrix: NDArray,
        upper: NDArray,
    ) -> None:
        """Constrain the interpolated gate crossing between coarse MPC prediction stages."""
        if not len(self._segments) or int(obs["n_gates_passed"]) > self._target_pass:
            return
        gate_id = self._gate_sequence[self._target_pass]
        rotation = self._planner.rotations[gate_id]
        gate = self._planner.gates[gate_id]
        forward = rotation[:, 0] * self._gate_directions[self._target_pass]
        axial = np.r_[(obs["pos"] - gate) @ forward, (reference - gate) @ forward]
        crossings = np.flatnonzero((axial[:-1] < 0) & (axial[1:] >= 0))
        if not len(crossings):
            return
        stage = int(crossings[0])
        fraction = -axial[stage] / (axial[stage + 1] - axial[stage])
        n = self._horizon_steps
        prediction = self._position_matrix.reshape(n, 3, -1)
        free = free_position.reshape(n, 3)
        before = prediction[stage - 1] if stage else np.zeros((3, 3 * n))
        before_free = free[stage - 1] if stage else obs["pos"]
        response = (1 - fraction) * before + fraction * prediction[stage]
        origin = (1 - fraction) * before_free + fraction * free[stage]
        axes = np.vstack((rotation.T, -rotation.T))
        rows = (
            15 * n
            + stage * self._planes_per_stage
            + np.arange(self._planes_per_stage - 7, self._planes_per_stage - 1)
        )
        matrix[rows, : 3 * n] = axes @ response
        matrix[rows, 3 * n + stage] = -1
        upper[rows] = axes @ (gate - origin) + np.tile([0.03, 0.08, 0.08], 2)

    def compute_control(
        self, obs: dict[str, NDArray], info: dict | None = None
    ) -> NDArray[np.float32]:
        """Return measured position/velocity and the MPC's compensated acceleration.

        Matching position and velocity references to the measured state lets MPC provide the
        outer feedback through acceleration feedforward. The existing inner attitude loop
        converts this input to orientation and thrust. Acceleration excludes gravity.
        """
        if self._needs_reset:
            self.__init__(obs, info or {}, self._config)
        measured_acceleration = (obs["vel"] - self._previous_velocity) / self._dt
        self._previous_velocity = np.array(obs["vel"], dtype=float, copy=True)
        if self._tick:
            self._estimated_acceleration = np.clip(
                0.5 * self._estimated_acceleration + 0.5 * measured_acceleration, -15, 15
            )
            self._disturbance = np.clip(
                self._disturbance + 0.025 * (measured_acceleration - self._previous_acceleration),
                -3,
                3,
            )
        self.current_gate_pass_idx = int(obs["n_gates_passed"])
        gate_id = self._gate_sequence[self._target_pass]
        normal = self._planner.rotations[gate_id, :, 0] * self._gate_directions[self._target_pass]
        axial = np.dot(obs["pos"] - self._planner.gates[gate_id], normal)
        relative = self._planner.rotations[gate_id].T @ (obs["pos"] - self._planner.gates[gate_id])
        route_index = self._target_pass - self._route_first_pass
        # A rounded, short exit can clear the planned crossing without attaining the
        # old polyline's axial extremum. Preserve the curve instead of stalling there.
        curve_exit_cleared = (
            0 <= route_index < len(self._gate_windows)
            and self._route_progress >= self._gate_windows[route_index][1] - 0.03
        )
        advance = self.current_gate_pass_idx > self._target_pass and (
            axial >= max(0.03, min(0.20, self._advance_clearance - 0.02))
            or np.max(np.abs(relative[1:])) > 0.50
            or curve_exit_cleared
        )
        discovered = self._planner.changed(obs)
        if advance:
            self._target_pass = min(self.current_gate_pass_idx, len(self._gate_sequence) - 1)
        if discovered:
            self._planner.update(obs)
        exhausted = self._target_pass - self._route_first_pass >= len(self._gate_windows)
        if discovered or exhausted or (self._route_blocked and self._tick - self._replan_tick >= 2):
            self._replan(obs)
        elif advance:
            self._select_route_pass()
        if self.current_gate_pass_idx >= len(self._gate_sequence):
            self._path = np.array(obs["pos"], dtype=float)[None, :]
            self._segments = np.empty((0, 3))
        position, velocity = self._references(obs)
        acceleration = self._solve(obs, position, velocity)
        command = np.clip(
            (acceleration - self._disturbance) / self._command_gain,
            -self._command_limit,
            self._command_limit,
        )
        command = np.clip(
            command,
            self._previous_command - self._max_jerk * self._dt,
            self._previous_command + self._max_jerk * self._dt,
        )
        self._previous_command = command.copy()
        self._previous_acceleration = self._command_gain * command + self._disturbance
        return np.concatenate((obs["pos"], obs["vel"], command, [0, 0, 0, 1], np.zeros(3))).astype(
            np.float32
        )

    def step_callback(
        self,
        action: NDArray,
        obs: dict[str, NDArray],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Advance the sample counter; race termination remains with the environment."""
        self._tick += 1
        return False

    def render_callback(self, sim: Sim) -> None:
        """Draw the local route and predicted positions."""
        if len(self._path) > 1:
            route = self._trajectory.positions if self._trajectory is not None else self._path
            draw_line(sim, route, rgba=(0, 1, 0, 1))
        draw_line(sim, self.predicted_positions, rgba=(0, 0.5, 1, 1))
        draw_points(sim, self.predicted_positions[:1], rgba=(1, 0, 0, 1), size=0.02)

    def reset(self) -> None:
        """Reinitialize from the next observation instead of reusing the previous race map."""
        self._needs_reset = True

    def episode_callback(self) -> None:
        """Discard episode-specific state when the controller is reused."""
        self.reset()

    def episode_reset(self) -> None:
        """Request a fresh map, estimator, and optimization state for the next episode."""
        self.reset()
