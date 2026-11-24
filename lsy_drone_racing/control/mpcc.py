"""MPCC++ through the existing checked path planner and full-state command interface.

This finite-race adaptation uses a moving terminal profile ending at hover in
place of the paper's offline periodic terminal trajectory. See ``docs/control/mpcc.md`` for
model conventions, configuration, and limits of the safety interpretation.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import fields
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.control import load_params as load_control_params
from crazyflow.dynamics import load_params
from scipy.spatial.transform import Rotation

from lsy_drone_racing.control.mpcc_acados import AcadosMPCC, MPCCSettings
from lsy_drone_racing.control.mpcc_model import PolynomialResidual, QuadrotorModel
from lsy_drone_racing.control.mpcc_path import ContouringPath
from lsy_drone_racing.control.state_controller_main import StateController

if TYPE_CHECKING:
    from collections.abc import Callable

    from ml_collections import ConfigDict
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class MPCCController(StateController):
    """Maximize path progress subject to nonlinear dynamics and hard safety constraints."""

    @property
    def qp_failures(self) -> int:
        """Count native QP failures separately from rejected nonlinear predictions."""
        return self._mpcc.qp_failures

    @property
    def backup_commands(self) -> int:
        """Count short reuse of a previous plan after fresh physical validation."""
        return self._backup_count

    @property
    def braking_commands(self) -> int:
        """Count explicit braking interventions separately from solver rejections."""
        return self._braking_count

    @property
    def estimated_mass(self) -> float:
        """Return the bounded online mass estimate in kg."""
        return self._model.mass / self._mass_scale

    def __init__(self, obs: dict[str, NDArray], info: dict, config: ConfigDict):
        """Share route construction, gate passage, callbacks and visualization with state MPC."""
        config = copy.deepcopy(config)
        if config.env.control_mode != "state":
            raise ValueError("MPCCController requires env.control_mode = 'state'")
        if config.controller.get("mpc_backend", "acados") != "acados":
            raise ValueError("MPCCController requires the acados backend")
        if not len(obs["gate_sequence"]):
            raise ValueError("MPCCController requires a nonempty ordered gate sequence")
        config.controller.mpc_steps = config.controller.get("mpc_steps", 12)
        config.controller.mpc_dt = config.controller.get("mpc_dt", 0.05)
        self._settings = MPCCSettings(
            **{
                f.name: config.controller.get(
                    f"mpcc_{f.name}",
                    1.5
                    if f.name == "unseen_gate_speed" and config.env.track.get("randomize", False)
                    else f.default,
                )
                for f in fields(MPCCSettings)
            }
        )
        residual = PolynomialResidual(**dict(config.controller.get("mpcc_residual", {})))
        self._model = QuadrotorModel(load_params(config.sim.dynamics, config.sim.drone), residual)
        control_params = load_control_params("mellinger", config.sim.drone)
        inner = control_params["core"]
        self._attitude_params = control_params["attitude2force_torque"]
        self._torque_gain = (
            np.array(
                [2 * float(inner["L"]), 2 * float(inner["L"]), 4 * float(inner["thrust2torque"])]
            )
            * float(inner["thrust_max"])
            / float(inner["pwm_max"])
        )
        self._command_allocation = (
            np.asarray(inner["mixing_matrix"])
            * np.array([float(inner["L"]), float(inner["L"]), float(inner["thrust2torque"])])[
                :, None
            ]
        )
        self._last_rate_command = np.zeros(3)
        self._feedforward_gain = (
            float(inner["mass"])
            * float(inner["mass_thrust"])
            * 4
            * float(inner["thrust_max"])
            / (float(inner["pwm_max"]) * self._model.mass)
        )
        self._rotor_thrust = self._model.hover[13:17].copy()
        self._commanded_rotor_thrust = self._rotor_thrust.copy()
        self._modeled_residual_acceleration = np.zeros(3)
        self._expected_acceleration = np.zeros(3)
        self._mass_scale = 1.0
        self._acceleration_covariance = np.diag([0.04, 0.25, 0.25, 0.25])
        self._contouring_path = None
        self._path_error = "initializing"
        self._consecutive_failures = 0
        self._stationary_steps = 0
        self._backup_controls = None
        self._backup_age = self._backup_count = 0
        self._braking_count = 0
        self._taking_off = obs["pos"][2] < self._settings.takeoff_height - 0.02
        self._takeoff_position = np.array(obs["pos"], dtype=float, copy=True)
        self._takeoff_position[2] = self._settings.takeoff_height
        self._takeoff_quaternion = Rotation.from_euler(
            "z", Rotation.from_quat(obs["quat"]).as_euler("xyz")[2]
        ).as_quat()
        super().__init__(obs, info, config)

    def _build_prediction_matrices(self) -> None:
        """Replace translational tracking MPC with the augmented rigid-body acados OCP."""
        self._max_speed = self._settings.speed_limit
        self._geometry_objects = (
            len(self._planner.obstacles) + len(self._planner.box_centres) + len(self._planner.gates)
        )
        self._planes_per_stage = self._settings.geometry_points * self._geometry_objects + 7
        self._mpcc = AcadosMPCC(
            self._model,
            self._settings,
            self._horizon_steps,
            self._prediction_dt,
            self._dt,
            self._planes_per_stage,
            len(self._gate_sequence),
            self._planner.lower,
            self._planner.upper,
        )

    def _gate_route(self, start: NDArray, pass_index: int) -> tuple[NDArray | None, float]:
        """Leave checked braking room beyond the final gate instead of stopping in it."""
        route, exit_distance = super()._gate_route(start, pass_index)
        if route is None or pass_index != len(self._gate_sequence) - 1:
            return route, exit_distance
        gate_id = self._gate_sequence[pass_index]
        normal = self._planner.rotations[gate_id, :, 0] * self._gate_directions[pass_index]
        for distance in np.linspace(self._settings.finish_distance, exit_distance, 9):
            if distance <= exit_distance:
                break
            endpoint = self._planner.gates[gate_id] + distance * normal
            if self._planner.clear_connections(route[-1], endpoint)[0]:
                return np.vstack((route, endpoint)), float(distance)
        return route, exit_distance

    def _replan(self, obs: dict[str, NDArray]) -> None:
        """Retain the existing route/curve architecture and rebuild only spline parameters."""
        super()._replan(obs)
        self._mpcc.reset()
        self._contouring_path = None
        self._path_error = "route blocked"
        if self._trajectory is None:
            return
        gate_source = np.array(
            [
                window[1] - exit_distance
                for window, exit_distance in zip(
                    self._gate_windows, self._route_exit_distances, strict=True
                )
            ]
        )
        try:
            self._contouring_path = ContouringPath(
                self._trajectory,
                self._planner,
                self._settings.path_samples,
                gate_source,
                self._settings.terminal_speed,
                self._settings.turning_acceleration,
                self._settings.braking_acceleration,
                self._model,
                self._settings.body_rate_limit,
                self._settings.thrust_rate_limit,
                pole_margin=self._settings.pole_margin,
            )
            self._contouring_path.unseen_gate_progress = [
                progress
                for i, progress in enumerate(self._contouring_path.gate_progress)
                if self._route_first_pass + i >= int(obs["n_gates_passed"])
                and not obs["gates_visited"][self._gate_sequence[self._route_first_pass + i]]
            ]
            self._path_error = ""
        except ValueError as exc:
            self._path_error = str(exc)
            logger.warning("MPCC path rejected: %s", exc)

    def _braking_command(self, obs: dict[str, NDArray]) -> NDArray[np.float32]:
        """Return bounded braking and discard unusable predictions after a failed solve."""
        self._backup_controls = None
        self._backup_age = 0
        if self.current_gate_pass_idx < len(self._gate_sequence):
            self._braking_count += 1
        acceleration = np.clip(-3.0 * np.asarray(obs["vel"]), -6.0, 6.0)
        estimate = np.r_[
            obs["pos"],
            obs["vel"],
            obs["quat"],
            obs["ang_vel"],
            self._rotor_thrust,
            0,
            self._commanded_rotor_thrust,
            self._disturbance,
            self._mass_scale,
        ]
        self._modeled_residual_acceleration = np.asarray(
            self._model.residual_acceleration(estimate)
        ).ravel()
        acceleration = (
            self._model.gravity
            + (
                (acceleration - self._model.gravity - self._disturbance) / self._mass_scale
                - self._modeled_residual_acceleration
            )
            / self._feedforward_gain
        )
        acceleration = np.clip(
            acceleration,
            self._previous_command - self._max_jerk * self._dt,
            self._previous_command + self._max_jerk * self._dt,
        )
        self._previous_command = acceleration.copy()
        collective = (
            self._model.mass
            * self._feedforward_gain
            * np.linalg.norm(acceleration - self._model.gravity)
        )
        self._commanded_rotor_thrust = np.full(
            4, np.clip(collective / 4, self._model.thrust_min, self._model.thrust_max)
        )
        self._rotor_thrust = np.asarray(
            self._model.rotor_step(self._rotor_thrust, self._commanded_rotor_thrust, self._dt)
        ).ravel()
        estimate[13:17] = self._rotor_thrust
        self._expected_acceleration = np.asarray(self._model.acceleration(estimate)).ravel()
        self.predicted_positions = np.array(obs["pos"], dtype=float)[None]
        self._last_rate_command = np.zeros(3)
        return np.r_[
            obs["pos"], obs["vel"], acceleration, self._model.hover[6:10], np.zeros(3)
        ].astype(np.float32)

    def _references(self, obs: dict[str, NDArray]) -> tuple[NDArray, NDArray]:
        """Release measured progress as soon as a crossing is confirmed.

        The tracking controller waits for its exit-clearance cursor. Contouring
        predictions can already take the following checked turn, so retaining that
        old projection cap would put their progress behind the measured vehicle.
        """
        if self._trajectory is None or not len(self._segments):
            return super()._references(obs)
        pending = int(
            np.clip(
                int(obs["n_gates_passed"]) - self._route_first_pass, 0, len(self._gate_windows) - 1
            )
        )
        # Correct the virtual coordinate from measured motion. A monotone
        # tracking cursor can otherwise remain ahead after a disturbed turn,
        # making the next hard lag constraint unreachable despite a clear route.
        confirmed = int(obs["n_gates_passed"]) - self._route_first_pass - 1
        minimum = (
            float(self._contouring_path.gate_progress[confirmed])
            if self._contouring_path is not None and 0 <= confirmed < len(self._gate_windows)
            else 0.0
        )
        self._trajectory.progress = minimum
        position, velocity, self._reference_progress = self._trajectory.references(
            obs["pos"],
            obs["vel"],
            self._horizon_steps,
            self._prediction_dt,
            self._gate_windows[pending][1],
        )
        self._route_progress = float(
            np.interp(
                self._trajectory.progress,
                self._trajectory.distance,
                self._trajectory.source_distance,
            )
        )
        return position, velocity

    def _takeoff_command(self, obs: dict[str, NDArray]) -> NDArray[np.float32]:
        """Clear the floor before permitting aggressive pitch and roll commands."""
        if self._planner.changed(obs):
            self._planner.update(obs)
        target = self._takeoff_position.copy()
        target[2] = min(target[2], self._planner.upper[2])
        if not self._planner.clear_segments(obs["pos"], target, check_bounds=False)[0]:
            self.last_solver_status = "takeoff column blocked"
            return self._braking_command(obs)
        acceleration = (
            np.array([6, 6, 12]) * (target - obs["pos"]) - np.array([3, 3, 5]) * obs["vel"]
        )
        acceleration = np.clip(acceleration, [-2, -2, -4], [2, 2, 4])
        estimate = np.r_[
            obs["pos"],
            obs["vel"],
            obs["quat"],
            obs["ang_vel"],
            self._rotor_thrust,
            0,
            self._commanded_rotor_thrust,
            self._disturbance,
            self._mass_scale,
        ]
        self._modeled_residual_acceleration = np.asarray(
            self._model.residual_acceleration(estimate)
        ).ravel()
        force = (
            acceleration - self._model.gravity - self._disturbance
        ) / self._mass_scale - self._modeled_residual_acceleration
        collective = np.clip(
            self._model.mass * np.linalg.norm(force),
            4 * self._model.thrust_min,
            4 * self._model.thrust_max,
        )
        force *= collective / (self._model.mass * max(np.linalg.norm(force), 1e-9))
        command = self._model.gravity + force / self._feedforward_gain
        self._previous_command = command.copy()
        self._commanded_rotor_thrust[:] = collective / 4
        self._rotor_thrust = np.asarray(
            self._model.rotor_step(self._rotor_thrust, self._commanded_rotor_thrust, self._dt)
        ).ravel()
        estimate[13:17] = self._rotor_thrust
        self._expected_acceleration = np.asarray(self._model.acceleration(estimate)).ravel()
        self._last_rate_command[:] = 0
        self.last_solver_status = "takeoff"
        self.mpc_solve_time_s = 0.0
        return np.r_[obs["pos"], obs["vel"], command, self._takeoff_quaternion, np.zeros(3)].astype(
            np.float32
        )

    def _contouring_planes(
        self,
        obs: dict[str, NDArray],
        reference: NDArray,
        progress: NDArray,
        crossing_reference: NDArray | None = None,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Open scheduled passages using optimized progress, without fixing crossing times."""
        normals = np.zeros((self._horizon_steps, self._planes_per_stage, 3))
        offsets = np.full((self._horizon_steps, self._planes_per_stage), -1e3)
        fractions = np.ones_like(offsets)
        before = np.vstack((obs["pos"], reference[:-1]))
        before_progress = np.r_[self._route_progress, progress[:-1]]
        for block, fraction in enumerate(np.linspace(0, 1, self._settings.geometry_points + 1)[1:]):
            collocation = (1 - fraction) * before + fraction * reference
            coordinates = (1 - fraction) * before_progress + fraction * progress
            if self._contouring_path is not None:
                distance = np.interp(
                    coordinates, self._trajectory.source_distance, self._trajectory.distance
                )
                collocation = self._contouring_path.position(distance)
            allowed = np.zeros((self._horizon_steps, len(self._planner.gates)), dtype=bool)
            for i, (entry, exit_) in enumerate(self._gate_windows):
                pass_index = self._route_first_pass + i
                if pass_index < int(obs["n_gates_passed"]):
                    continue
                gate = self._gate_sequence[pass_index]
                allowed[(coordinates >= entry - 0.05) & (coordinates <= exit_ + 0.05), gate] = True
            stages, normal, offset = self._planner.separating_planes(
                collocation, allowed, rounded_boxes=True
            )
            # Pole planes precede frame/opening planes in LocalTrackPlanner.
            # Keep extra tracking room around poles without closing gate apertures.
            pole_count = int(
                np.sum(
                    np.linalg.norm(
                        collocation[:, None, :2] - self._planner.obstacles[None, :, :2], axis=2
                    )
                    < 1.0
                )
            )
            margin = np.full(len(offset), self._settings.frame_margin)
            margin[:pole_count] = self._settings.pole_margin
            if len(offset):
                axial = abs(normal @ self._planner.rotations[:, :, 0].T) > 1 - 1e-8
                through_centre = abs(offset[:, None] - normal @ self._planner.gates.T) < 1e-8
                margin[np.any(axial & through_centre, axis=1)] = 0.0
            if len(stages):
                order = np.argsort(stages, kind="stable")
                stages, normal = stages[order], normal[order]
                offset, margin = offset[order], margin[order]
                starts = np.r_[0, np.flatnonzero(np.diff(stages)) + 1]
                within = np.arange(len(stages)) - np.repeat(
                    starts, np.diff(np.r_[starts, len(stages)])
                )
                slots = block * self._geometry_objects + within
                normals[stages, slots], offsets[stages, slots] = normal, offset + margin
                fractions[stages, slots] = fraction
        # Constrain the *optimized* crossing between shooting nodes. Updating this
        # interpolation after each RTI refinement avoids imposing preview timing.
        points = np.vstack(
            (obs["pos"], reference if crossing_reference is None else crossing_reference)
        )
        for i, (entry, exit_) in enumerate(self._gate_windows):
            pass_index = self._route_first_pass + i
            if pass_index < int(obs["n_gates_passed"]):
                continue
            gate_id = self._gate_sequence[pass_index]
            gate, rotation = self._planner.gates[gate_id], self._planner.rotations[gate_id]
            normal = rotation[:, 0] * self._gate_directions[pass_index]
            axial = (points - gate) @ normal
            crossing_stages = np.flatnonzero((axial[:-1] < 0) & (axial[1:] >= 0))
            for stage in crossing_stages:
                if not entry - 0.3 <= progress[stage] <= exit_ + 0.3:
                    continue
                fraction = -axial[stage] / (axial[stage + 1] - axial[stage])
                axes = np.vstack((rotation.T, -rotation.T))
                normals[stage, -7:-1] = -axes
                offsets[stage, -7:-1] = -axes @ gate - np.tile([0.025, 0.065, 0.065], 2)
                fractions[stage, -7:-1] = fraction
        return normals, offsets, fractions

    def _body_rate_command(
        self, obs: dict[str, NDArray], state: NDArray, next_state: NDArray, force: NDArray
    ) -> NDArray:
        """Invert the attitude PD law over one held outer-loop command interval.

        Sending physical predicted rates directly adds the attitude servo's torque
        to the optimized torque. Account for attitude, rate and derivative gains
        when realizing the requested mean rotor torque through this interface.
        """
        yaw = Rotation.from_quat(next_state[6:10]).as_euler("xyz")[2]
        z_axis = force / max(np.linalg.norm(force), 1e-9)
        y_axis = np.cross(z_axis, [np.cos(yaw), np.sin(yaw), 0])
        y_axis /= max(np.linalg.norm(y_axis), 1e-9)
        desired = np.column_stack((np.cross(y_axis, z_axis), y_axis, z_axis))
        midpoint_q = state[6:10] + next_state[6:10]
        midpoint_q /= np.linalg.norm(midpoint_q)
        relative = desired.T @ Rotation.from_quat(midpoint_q).as_matrix()
        skew = relative - relative.T
        error = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        proportional = np.asarray(self._attitude_params["kw"])
        derivative = np.asarray(self._attitude_params["kd_omega"]) / self._dt
        attitude = np.asarray(self._attitude_params["kR"])
        torque_pwm = (
            self._command_allocation @ ((state[18:22] + next_state[18:22]) / 2) / self._torque_gain
        )
        mean_rate = (np.asarray(obs["ang_vel"]) + next_state[10:13]) / 2
        rates = (
            torque_pwm
            + attitude * error
            + proportional * mean_rate
            + derivative * (self._last_rate_command + next_state[10:13] - obs["ang_vel"])
        ) / (proportional + derivative)
        self._last_rate_command = np.clip(
            rates, -self._settings.body_rate_limit, self._settings.body_rate_limit
        )
        return self._last_rate_command

    def _checked_prediction(self, states: NDArray, controls: NDArray, passed: int) -> bool:
        """Check RK4 substeps for collisions and the ordered, signed opening sequence."""
        rollout = states[:-1].T
        substeps = []
        for _ in range(4):
            rollout = np.asarray(self._mpcc.batch_check_step(rollout, controls.T))
            substeps.append(rollout[:3].T)
        points = np.vstack((states[0, :3], np.stack(substeps, axis=1).reshape(-1, 3)))
        if (
            not np.isfinite(points).all()
            or not self._planner.clear_spherical_segments(
                points[:-1], points[1:], check_bounds=False
            ).all()
        ):
            return False
        crossings = []
        for gate_id, (gate, rotation) in enumerate(
            zip(self._planner.gates, self._planner.rotations, strict=True)
        ):
            local = (points - gate) @ rotation
            nonzero = np.flatnonzero(abs(local[:, 0]) > 1e-7)
            for first, last in zip(nonzero[:-1], nonzero[1:], strict=True):
                if local[first, 0] * local[last, 0] >= 0:
                    continue
                fraction = -local[first, 0] / (local[last, 0] - local[first, 0])
                crossing = local[first] + fraction * (local[last] - local[first])
                if np.max(abs(crossing[1:])) < 0.48:
                    direction = np.sign(local[last, 0] - local[first, 0])
                    crossings.append((first + fraction * (last - first), gate_id, direction))
        for _, gate_id, direction in sorted(crossings):
            if passed >= len(self._gate_sequence):
                return False
            if gate_id != self._gate_sequence[passed] or direction != self._gate_directions[passed]:
                return False
            passed += 1
        return True

    def _previous_plan(
        self,
        state: NDArray,
        path: ContouringPath,
        passed: int,
        geometry: Callable[[NDArray], tuple[NDArray, NDArray, NDArray]],
    ) -> tuple[NDArray, NDArray] | None:
        """Reuse a short safe prefix while the optimizer repairs a numerical failure.

        Roll out from the current measurement and check fresh physical geometry,
        ordered crossings and actuator/room bounds. A changed tracking tube or
        terminal target cannot certify this backup; those tracking conditions are
        deliberately not used as its safety criterion.
        """
        if self._backup_controls is None or self._backup_age >= self._settings.backup_steps:
            return None
        grid = np.arange(self._horizon_steps)
        shift = self._dt / self._prediction_dt
        controls = np.column_stack(
            [np.interp(grid + shift, grid, self._backup_controls[:, i]) for i in range(5)]
        )
        states = [state.copy()]
        for control in controls:
            control[4] = min(
                control[4], max(0, (path.length - states[-1][17]) / self._prediction_dt)
            )
            states.append(np.asarray(self._mpcc.step(states[-1], control)).ravel())
        states = np.asarray(states)
        if not np.isfinite(states).all() or not np.isfinite(controls).all():
            return None
        self._mpcc._set_progress_bounds(states, path)
        parameters = self._mpcc.parameters(path, *geometry(states))
        self._mpcc._violation(states, controls, parameters, path.length)
        physical = self._mpcc.last_violation
        if any(
            physical.get(key, float("inf")) > self._settings.feasibility_tolerance
            for key in ("bounds", "geometry", "dynamics")
        ):
            return None
        if not self._checked_prediction(states, controls, passed):
            return None
        self._backup_age += 1
        self._backup_count += 1
        self._mpcc._warm_x, self._mpcc._warm_u = states.copy(), controls.copy()
        return states, controls

    def _update_dynamics_estimate(self, measured: NDArray) -> None:
        """Fit inverse mass and persistent force bias from measured acceleration."""
        nominal = (
            self._expected_acceleration - self._model.gravity - self._disturbance
        ) / self._mass_scale
        design = np.column_stack((nominal, np.eye(3)))
        projected = self._acceleration_covariance @ design.T
        innovation = 0.25 * np.eye(3) + design @ projected
        gain = np.linalg.solve(innovation, projected.T).T
        parameters = np.r_[self._mass_scale, self._disturbance]
        parameters += gain @ (measured - self._expected_acceleration)
        self._mass_scale = float(np.clip(parameters[0], 0.75, 1.35))
        self._disturbance = np.clip(parameters[1:], -3, 3)
        covariance = (self._acceleration_covariance - gain @ projected.T) / np.exp(-self._dt / 5)
        self._acceleration_covariance = (covariance + covariance.T) / 2

    def compute_control(
        self, obs: dict[str, NDArray], info: dict | None = None
    ) -> NDArray[np.float32]:
        """Optimize timing online and convert the first physical rollout to a full-state command."""
        if self._needs_reset:
            self.__init__(obs, info or {}, self._config)
        self.mpc_solve_time_s = 0.0
        if self._tick > 3 and obs["pos"][2] > 0.20:
            measured = (np.asarray(obs["vel"]) - self._previous_velocity) / self._dt
            self._update_dynamics_estimate(measured)
        self._previous_velocity = np.array(obs["vel"], dtype=float, copy=True)
        if self._taking_off:
            if obs["pos"][2] < self._settings.takeoff_height - 0.02:
                return self._takeoff_command(obs)
            self._taking_off = False
            self._planner.update(obs)
            self._replan(obs)
        self._update_route(obs)
        self._stationary_steps = (
            self._stationary_steps + 1
            if np.linalg.norm(obs["vel"]) < self._settings.stalled_speed and obs["pos"][2] > 0.2
            else 0
        )
        if self._consecutive_failures >= 3 or self._stationary_steps >= max(
            5, int(self._settings.stalled_time / self._dt)
        ):
            # A hard tunnel may be unreachable after model/inner-loop mismatch.
            # Rebuild a checked route from the measured state before retrying.
            self._replan(obs)
            self._consecutive_failures = 0
            self._stationary_steps = 0
        if self.current_gate_pass_idx >= len(self._gate_sequence):
            self.last_solver_status = "race complete"
            return self._braking_command(obs)
        # Use the existing measured projection and time law only to initialize the
        # OCP and construct obstacle halfspaces. Timing remains an optimization variable.
        position, _ = self._references(obs)
        path = self._contouring_path
        if path is None or self._route_blocked:
            self.last_solver_status = f"path unavailable: {self._path_error}"
            self.solver_failures += 1
            self._consecutive_failures += 1
            return self._braking_command(obs)
        quaternion = np.asarray(obs["quat"], dtype=float).copy()
        quaternion /= np.linalg.norm(quaternion)
        if quaternion[3] < 0:
            quaternion *= -1
        state = np.r_[
            obs["pos"],
            obs["vel"],
            quaternion,
            obs["ang_vel"],
            self._rotor_thrust,
            self._trajectory.progress,
            self._commanded_rotor_thrust,
            self._disturbance,
            self._mass_scale,
        ]
        normals, offsets, fractions = self._contouring_planes(
            obs, position, np.asarray(self._reference_progress)
        )
        limit = path.length

        def geometry(states: NDArray) -> tuple[NDArray, NDArray, NDArray]:
            progress = np.interp(
                states[1:, 17], self._trajectory.distance, self._trajectory.source_distance
            )
            return self._contouring_planes(
                obs, path.position(states[1:, 17]), progress, states[1:, :3]
            )

        result = self._mpcc.solve(state, path, normals, offsets, fractions, limit, geometry)
        self.mpc_solve_time_s = self._mpcc.solve_time_s
        self.last_solver_status = self._mpcc.last_status
        passed = int(obs["n_gates_passed"])
        if result is not None and not self._checked_prediction(*result, passed):
            result = None
            self.last_solver_status = "predicted collision or unscheduled gate crossing"
        if result is None:
            self.solver_failures += 1
            self._consecutive_failures += 1
            self._mpcc.reset()
            result = self._previous_plan(state, path, passed, geometry)
            if result is None:
                return self._braking_command(obs)
            self.last_solver_status = "validated previous plan: " + self.last_solver_status
        else:
            self._backup_age = 0
            self._consecutive_failures = 0
        states, controls = result
        self._backup_controls = controls.copy()
        self.predicted_positions = states[:, :3].copy()
        next_state = np.asarray(self._mpcc.command_step(state, controls[0])).ravel()
        self._rotor_thrust = np.clip(
            next_state[13:17], self._model.thrust_min, self._model.thrust_max
        )
        mean_command = np.clip(
            (state[18:22] + next_state[18:22]) / 2, self._model.thrust_min, self._model.thrust_max
        )
        self._commanded_rotor_thrust = next_state[18:22].copy()
        self._expected_acceleration = np.asarray(
            self._model.acceleration((state + next_state) / 2)
        ).ravel()
        rotation = Rotation.from_quat(next_state[6:10]).as_matrix()
        # Undo Mellinger's calibrated mass/PWM gain. Its attitude loop derives
        # roll/pitch from this force vector and forwards the desired body rates.
        # Aerodynamic residuals act through physics and are not commanded twice.
        acceleration = self._model.gravity + (
            (rotation[:, 2] * np.sum(mean_command) / self._model.mass) / self._feedforward_gain
        )
        self._previous_command = acceleration.copy()
        self._modeled_residual_acceleration = np.asarray(
            self._model.residual_acceleration(next_state)
        ).ravel()
        rates = self._body_rate_command(obs, state, next_state, acceleration - self._model.gravity)
        return np.r_[obs["pos"], obs["vel"], acceleration, next_state[6:10], rates].astype(
            np.float32
        )
