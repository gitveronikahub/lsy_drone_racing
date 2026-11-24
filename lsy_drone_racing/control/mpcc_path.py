"""Differentiable centerline and nonsingular tunnel frames over the checked route."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc_model import QuadrotorModel
    from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner
    from lsy_drone_racing.control.state_controller_trajectory import PointMassTrajectory


class ContouringPath:
    """Reuse PointMassTrajectory geometry without imposing its planned time law.

    A fixed number of cubic B-spline coefficients allows map discoveries to update
    acados parameters without recompiling the solver. A transported transverse
    frame avoids the Frenet normal's singularities on straight or vertical legs.
    """

    def __init__(
        self,
        trajectory: PointMassTrajectory,
        planner: LocalTrackPlanner,
        samples: int,
        gate_source: NDArray,
        terminal_speed: float = 2.5,
        turning_acceleration: float = 4.0,
        braking_acceleration: float = 4.0,
        model: QuadrotorModel | None = None,
        body_rate_limit: float = 6.0,
        thrust_rate_limit: float = 1.0,
        pole_margin: float = 0.0,
    ):
        """Fit and check the interpolation, including points between its knots."""
        if not np.isfinite(pole_margin) or pole_margin < 0:
            raise ValueError("The extra pole margin must be finite and nonnegative")
        # The terminal position lies on this curve. Its clearance must include
        # the same extra pole margin as MPC, otherwise the horizon can become
        # stuck before a section that the planner accepts but MPC excludes.
        # Use a local geometry view: changing the shared planner's radii would
        # change route selection and add the margin again in MPC's halfspaces.
        if pole_margin:
            planner = copy.copy(planner)
            planner.pole_radii = planner.pole_radii + pole_margin
        self.length = float(trajectory.distance[-1])
        if self.length < 1e-5 or samples < 8:
            raise ValueError("A contouring path needs positive length and at least eight samples")
        self.grid = np.linspace(0, 1, samples)
        distance = self.grid * self.length
        positions = np.column_stack(
            [np.interp(distance, trajectory.distance, trajectory.positions[:, i]) for i in range(3)]
        )
        self.spline = make_interp_spline(self.grid, positions, k=3)
        self.knots = self.spline.t
        dense = np.linspace(0, 1, max(10 * samples, int(self.length / 0.005) + 1))
        checked = self.spline(dense)
        # The already checked trajectory may start on the ground or just outside
        # bounds during recovery; room constraints are imposed separately by MPC.
        if not planner.clear_spherical_segments(
            checked[:-1], checked[1:], check_bounds=False
        ).all():
            self.spline = self._repair_interpolation(trajectory, planner, dense, gate_source)
            checked = self.spline(dense)
            if not planner.clear_spherical_segments(
                checked[:-1], checked[1:], check_bounds=False
            ).all():
                raise ValueError("Cubic centerline interpolation leaves the checked route corridor")
        tangent = self.spline(self.grid, nu=1)
        norms = np.linalg.norm(tangent, axis=1)
        if np.min(norms) < 1e-7:
            raise ValueError("Centerline interpolation has a stationary tangent")
        tangent /= norms[:, None]
        normals = np.empty_like(tangent)
        initial_axis = np.eye(3)[np.argmin(abs(tangent[0]))]
        normals[0] = initial_axis - tangent[0] * np.dot(initial_axis, tangent[0])
        normals[0] /= np.linalg.norm(normals[0])
        for i in range(1, samples):
            normal = normals[i - 1] - tangent[i] * np.dot(normals[i - 1], tangent[i])
            if np.linalg.norm(normal) < 1e-5:
                axis = np.eye(3)[np.argmin(abs(tangent[i]))]
                normal = axis - tangent[i] * np.dot(axis, tangent[i])
            normals[i] = normal / np.linalg.norm(normal)
        self.normal_spline = make_interp_spline(self.grid, normals, k=3)
        first, second = self.spline(self.grid, nu=1), self.spline(self.grid, nu=2)
        curvature = np.linalg.norm(np.cross(first, second), axis=1) / np.maximum(
            np.linalg.norm(first, axis=1) ** 3, 1e-12
        )
        self.terminal_speed = np.minimum(
            terminal_speed, np.sqrt(turning_acceleration / np.maximum(curvature, 1e-6))
        )
        self.terminal_speed[-1] = 0.0
        ds = self.length / (samples - 1)
        for i in range(samples - 2, -1, -1):
            self.terminal_speed[i] = min(
                self.terminal_speed[i],
                np.sqrt(self.terminal_speed[i + 1] ** 2 + 2 * braking_acceleration * ds),
            )
        if model is None:
            raise ValueError("A quadrotor model is required for the moving terminal profile")
        allocation = np.ones((4, 4))
        for motor in range(4):
            plus, minus = model.hover.copy(), model.hover.copy()
            plus[13 + motor] += 1e-5
            minus[13 + motor] -= 1e-5
            allocation[1:, motor] = (
                np.asarray(model.torque(plus)).ravel() - np.asarray(model.torque(minus)).ravel()
            ) / 2e-5
        inverse = np.linalg.inv(allocation)
        for _ in range(24):
            speed = self.terminal_speed
            for i in range(samples - 2, -1, -1):
                speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * braking_acceleration * ds))
            for i in range(1, samples):
                speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * braking_acceleration * ds))
            theta_rate = speed / np.maximum(norms / self.length, 0.1)
            velocity = tangent * speed[:, None]
            acceleration = np.gradient(velocity, ds, axis=0) * theta_rate[:, None]
            propeller_force = model.mass * (acceleration - model.gravity)
            collective = np.linalg.norm(propeller_force, axis=1)
            z_axis = propeller_force / np.maximum(collective[:, None], 1e-9)
            y_axis = np.cross(z_axis, np.array([1.0, 0, 0]))
            y_axis /= np.maximum(np.linalg.norm(y_axis, axis=1)[:, None], 1e-9)
            rotations = Rotation.from_matrix(
                np.stack((np.cross(y_axis, z_axis), y_axis, z_axis), axis=2)
            )
            quaternions = rotations.as_quat(canonical=True)
            derivative = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / ds
            angular_rate = (
                np.vstack((derivative[0], (derivative[:-1] + derivative[1:]) / 2, derivative[-1]))
                * theta_rate[:, None]
            )
            angular_acceleration = np.gradient(angular_rate, ds, axis=0) * theta_rate[:, None]
            torque = angular_acceleration @ model.inertia.T + np.cross(
                angular_rate, angular_rate @ model.inertia.T
            )
            thrust = np.column_stack((collective, torque)) @ inverse.T
            quaternions[-1], angular_rate[-1], thrust[-1] = model.hover[6:10], 0, model.hover[13:17]
            thrust_rate = np.gradient(thrust, ds, axis=0) * theta_rate[:, None]
            bad = (
                (thrust.min(axis=1) < model.thrust_min + 0.003)
                | (thrust.max(axis=1) > model.thrust_max - 0.003)
                | (abs(angular_rate).max(axis=1) > 0.75 * body_rate_limit)
                | (abs(thrust_rate).max(axis=1) > 0.75 * thrust_rate_limit)
            )
            if not bad.any():
                break
            affected = np.convolve(bad.astype(int), np.ones(5), mode="same") > 0
            speed[affected] *= 0.8
        else:
            raise ValueError("Terminal continuation exceeds nominal actuator limits")
        self.speed_spline = make_interp_spline(self.grid, self.terminal_speed, k=3)
        self.terminal_spline = make_interp_spline(
            self.grid, np.column_stack((velocity, quaternions[:, :3], angular_rate, thrust)), k=3
        )
        self.coefficients = np.r_[
            self.spline.c.ravel(), self.normal_spline.c.ravel(), self.terminal_spline.c.ravel()
        ]
        self.gate_progress = np.interp(gate_source, trajectory.source_distance, trajectory.distance)
        # Check that the approximation retains each gate anchor accurately.
        centres = self.position(self.gate_progress)
        original = np.column_stack(
            [
                np.interp(self.gate_progress, trajectory.distance, trajectory.positions[:, i])
                for i in range(3)
            ]
        )
        if np.any(np.linalg.norm(centres - original, axis=1) > 0.015):
            raise ValueError("Centerline interpolation moved a gate anchor by more than 15 mm")

    def _repair_interpolation(
        self,
        trajectory: PointMassTrajectory,
        planner: LocalTrackPlanner,
        dense: NDArray,
        gate_source: NDArray,
    ) -> BSpline:
        """Project an overshooting spline into halfspaces of the already checked route.

        Interpolating a narrow, curved passage can overshoot even when all samples
        are collision free. Correct the coefficients with a small convex QP, pinning
        the measured start and gate anchors. Preserve a clear runout endpoint;
        otherwise let it move out of the additional pole margin. The caller still
        verifies the resulting curve.
        """
        original = np.column_stack(
            [
                np.interp(dense * self.length, trajectory.distance, trajectory.positions[:, i])
                for i in range(3)
            ]
        )
        stages, normals, offsets = planner.separating_planes(original, rounded_boxes=True)
        # Leave numerical room for the final swept-segment check, including
        # poles whose normals already include the requested MPC margin.
        offsets += 0.001
        basis = BSpline.design_matrix(dense, self.spline.t, 3).tocsr()[stages]
        matrix = sparse.hstack(
            [basis.multiply(normals[:, i, None]) for i in range(3)], format="csr"
        )
        anchors = np.r_[
            0, np.interp(gate_source, trajectory.source_distance, trajectory.distance) / self.length
        ]
        endpoint = trajectory.positions[-1]
        if planner.clear_spherical_segments(endpoint, endpoint, check_bounds=False)[0]:
            anchors = np.r_[anchors, 1]
        anchor_basis = BSpline.design_matrix(anchors, self.spline.t, 3).tocsr()
        anchor_matrix = sparse.block_diag([anchor_basis] * 3, format="csr")
        targets = np.column_stack(
            [
                np.interp(anchors * self.length, trajectory.distance, trajectory.positions[:, i])
                for i in range(3)
            ]
        ).T.ravel()
        coefficients = self.spline.c.T.ravel()
        constraints = sparse.vstack((matrix, anchor_matrix), format="csc")
        numeric = ca.DM(sparse.csc_matrix(constraints))
        solver = ca.conic(
            "mpcc_path_repair",
            "osqp",
            {"h": ca.Sparsity.diag(len(coefficients)), "a": numeric.sparsity()},
            {"error_on_fail": False, "osqp": {"verbose": False, "eps_abs": 1e-6, "eps_rel": 1e-6}},
        )
        anchor_error = targets - anchor_matrix @ coefficients
        result = solver(
            h=ca.DM.eye(len(coefficients)),
            g=np.zeros(len(coefficients)),
            a=numeric,
            lba=np.r_[offsets - matrix @ coefficients, anchor_error - 1e-5],
            uba=np.r_[np.full(len(offsets), np.inf), anchor_error + 1e-5],
        )
        correction = np.asarray(result["x"]).ravel()
        if (
            not solver.stats()["success"]
            or not np.isfinite(correction).all()
            or max(abs(correction)) > 0.05
        ):
            raise ValueError("Cubic centerline cannot retain the checked route clearance")
        return BSpline(self.spline.t, (coefficients + correction).reshape(3, -1).T, 3)

    def position(self, progress: NDArray | float) -> NDArray:
        """Evaluate position at distance along the source trajectory."""
        return self.spline(np.clip(np.asarray(progress) / self.length, 0, 1))

    def frame(self, progress: float) -> tuple[NDArray, NDArray, NDArray]:
        """Return an orthonormal tangent, normal and binormal for diagnostics."""
        coordinate = np.clip(progress / self.length, 0, 1)
        tangent = self.spline(coordinate, nu=1)
        tangent /= np.linalg.norm(tangent)
        normal = self.normal_spline(coordinate)
        normal -= tangent * np.dot(normal, tangent)
        normal /= np.linalg.norm(normal)
        return tangent, normal, np.cross(tangent, normal)
