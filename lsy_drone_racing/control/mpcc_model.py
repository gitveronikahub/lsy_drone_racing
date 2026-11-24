"""Rigid-body quadrotor and fitted aerodynamic residuals for MPCC++.

Quaternions use the repository's xyzw convention. State is
``[p(3), v(3), q(4), omega(3), rotor_thrust(4), theta, commanded_thrust(4), bias(3), mass_scale]``;
input is ``[commanded_thrust_rate(4), progress_speed]``. Forces are in N.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from scipy.optimize import least_squares

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class PolynomialResidual:
    """Body force/torque features from equation (11), with fixed fitted coefficients.

    ``rotor_speed_squared`` is mean squared rotor speed in RPM², matching Crazyflow's
    calibration curves. Training and runtime must use this same unit convention.
    """

    fx: NDArray = field(default_factory=lambda: np.zeros(4))
    fy: NDArray = field(default_factory=lambda: np.zeros(4))
    fz: NDArray = field(default_factory=lambda: np.zeros(7))
    tx: NDArray = field(default_factory=lambda: np.zeros(3))
    ty: NDArray = field(default_factory=lambda: np.zeros(3))
    tz: NDArray = field(default_factory=lambda: np.zeros(2))

    def __post_init__(self) -> None:
        """Reject incompatible or nonfinite coefficient vectors before code generation."""
        for name, size in zip(self.names(), (4, 4, 7, 3, 3, 2), strict=True):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"Residual {name} needs {size} finite coefficients")
            setattr(self, name, value.copy())

    @staticmethod
    def names() -> tuple[str, ...]:
        """Return coefficient groups in body force/torque order."""
        return ("fx", "fy", "fz", "tx", "ty", "tz")

    @staticmethod
    def features(velocity: ca.MX, rotor_speed_squared: ca.MX) -> list[ca.MX]:
        """Evaluate the six feature vectors in equation (11)."""
        vx, vy, vz = velocity[0], velocity[1], velocity[2]
        # Subtract epsilon so the feature is zero in hover and differentiable at rest.
        vxy = ca.sqrt(vx**2 + vy**2 + 1e-12) - 1e-6
        r = rotor_speed_squared
        return [
            ca.vertcat(vx, vx**3, r, vx * r),
            ca.vertcat(vy, vy**3, r, vy * r),
            ca.vertcat(vz, vz**3, vxy, vxy**2, vxy * r, vz * r, vxy * vz * r),
            ca.vertcat(vy, r, vy * r),
            ca.vertcat(vx, r, vx * r),
            ca.vertcat(vx, vy),
        ]

    def expression(self, velocity: ca.MX, rotor_speed_squared: ca.MX) -> ca.MX:
        """Return body force and torque without updating coefficients online."""
        features = self.features(velocity, rotor_speed_squared)
        return ca.vertcat(
            *[ca.dot(getattr(self, name), phi) for name, phi in zip(self.names(), features)]
        )

    @classmethod
    def fit(cls, velocity: NDArray, rpm_squared: NDArray, residual: NDArray) -> PolynomialResidual:
        """Fit measured body force/torque residuals with scaled ordinary least squares.

        Inputs have shapes (samples, 3), (samples,), and (samples, 6). Targets must
        have nominal propeller force/torque and rigid-body inertial terms removed.
        """
        velocity, rpm_squared, residual = map(
            lambda a: np.asarray(a, dtype=float), (velocity, rpm_squared, residual)
        )
        n = len(velocity)
        if velocity.shape != (n, 3) or rpm_squared.shape != (n,) or residual.shape != (n, 6):
            raise ValueError("Residual data must have shapes (n, 3), (n,), (n, 6)")
        if n < 7 or not all(np.isfinite(a).all() for a in (velocity, rpm_squared, residual)):
            raise ValueError("Residual fitting needs at least seven finite samples")
        v, r = ca.MX.sym("v", 3), ca.MX.sym("r")
        function = ca.Function("features", [v, r], cls.features(v, r))
        rows = [function(v_i, r_i) for v_i, r_i in zip(velocity, rpm_squared)]
        coefficients = {}
        for i, name in enumerate(cls.names()):
            matrix = np.array([np.asarray(row[i]).ravel() for row in rows])
            scale = np.maximum(np.linalg.norm(matrix, axis=0), 1e-12)
            coefficients[name] = (
                np.linalg.lstsq(matrix / scale, residual[:, i], rcond=None)[0] / scale
            )
        return cls(**coefficients)


class QuadrotorModel:
    """Build differentiable dynamics using the selected drone's nominal parameters."""

    nx, nu = 26, 5

    def __init__(self, params: dict, residual: PolynomialResidual | None = None):
        """Use the simulator's rotor ordering and force/torque calibration curves."""
        self.mass = float(params["mass"])
        self.inertia = np.asarray(params["J"], dtype=float)
        self.gravity = np.asarray(params["gravity_vec"], dtype=float)
        self.thrust_min, self.thrust_max = float(params["thrust_min"]), float(params["thrust_max"])
        if self.mass <= 0 or np.min(np.linalg.eigvalsh(self.inertia)) <= 0:
            raise ValueError("Quadrotor mass and inertia must be positive")
        self.residual = residual or PolynomialResidual()
        self.x, self.u = ca.MX.sym("x", self.nx), ca.MX.sym("u", self.nu)
        x, u = self.x, self.u
        q, omega, thrust = x[6:10], x[10:13], x[13:17]
        rotation = self.rotation(q)
        # Invert the calibrated quadratic thrust curve, rather than assuming a
        # constant thrust/drag ratio or using another platform's rotor numbering.
        c, b, a = np.asarray(params["rpm2thrust"], dtype=float)
        if a <= 0:
            raise ValueError("MPCC requires a positive quadratic RPM-to-thrust coefficient")
        rpm = (-b + ca.sqrt(b**2 + 4 * a * ca.fmax(thrust - c, 1e-12))) / (2 * a)
        commanded_rpm = (-b + ca.sqrt(b**2 + 4 * a * ca.fmax(x[18:22] - c, 1e-12))) / (2 * a)
        acc1, acc2, dec1, dec2 = np.asarray(params["rotor_dyn_coef"], dtype=float)
        rpm_dot = ca.if_else(
            commanded_rpm > rpm,
            acc1 * (commanded_rpm - rpm) + acc2 * (commanded_rpm**2 - rpm**2),
            dec1 * (commanded_rpm - rpm) + dec2 * (commanded_rpm**2 - rpm**2),
        )
        thrust_dot = (b + 2 * a * rpm) * rpm_dot
        tc, tb, ta = np.asarray(params["rpm2torque"], dtype=float)
        rotor_torque = tc + tb * rpm + ta * rpm**2
        mixing = ca.DM(np.asarray(params["mixing_matrix"], dtype=float))
        torque = ca.vertcat(float(params["L"]) * (mixing @ thrust)[:2], (mixing @ rotor_torque)[2])
        self.torque = ca.Function("mpcc_rotor_torque", [x], [torque])
        spin = mixing[2, :].T * ca.DM(np.broadcast_to(params["prop_inertia"], (4,)))
        momentum = ca.dot(spin, rpm) * (2 * np.pi / 60)
        momentum_dot = ca.dot(spin, rpm_dot) * (2 * np.pi / 60)
        inertial_torque = ca.vertcat(omega[1] * momentum, -omega[0] * momentum, momentum_dot)
        correction = self.residual.expression(rotation.T @ x[3:6], ca.sum1(rpm**2) / 4)
        aerodynamic_force = (
            ca.DM(np.asarray(params["drag_matrix"])) @ (rotation.T @ x[3:6]) + correction[:3]
        )
        acceleration = (
            self.gravity
            + x[25] * rotation @ (ca.vertcat(0, 0, ca.sum1(thrust)) + aerodynamic_force) / self.mass
            + x[22:25]
        )
        qdot = 0.5 * ca.vertcat(q[3] * omega + ca.cross(q[:3], omega), -ca.dot(q[:3], omega))
        wdot = ca.solve(
            ca.DM(self.inertia),
            torque + inertial_torque + correction[3:] - ca.cross(omega, self.inertia @ omega),
        )
        self.rhs = ca.vertcat(
            x[3:6], acceleration, qdot, wdot, thrust_dot, u[4], u[:4], ca.DM.zeros(4)
        )
        self.dynamics = ca.Function("mpcc_dynamics", [x, u], [self.rhs])
        self.acceleration = ca.Function("mpcc_acceleration", [x], [acceleration])
        self.residual_acceleration = ca.Function(
            "mpcc_residual_acceleration", [x], [rotation @ aerodynamic_force / self.mass]
        )
        actual, command, interval = ca.MX.sym("actual", 4), ca.MX.sym("command", 4), ca.MX.sym("dt")
        motor = ca.Function("motor", [x], [thrust_dot])
        propagated = actual

        def derivative(value: ca.MX) -> ca.MX:
            return motor(ca.vertcat(ca.DM.zeros(13), value, 0, command, ca.DM.zeros(3), 1))

        for _ in range(4):
            h = interval / 4
            k1 = derivative(propagated)
            k2 = derivative(propagated + h * k1 / 2)
            k3 = derivative(propagated + h * k2 / 2)
            k4 = derivative(propagated + h * k3)
            propagated += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        self.rotor_step = ca.Function("mpcc_motor_step", [actual, command, interval], [propagated])
        self.hover = self._hover_equilibrium()

    @staticmethod
    def rotation(q: ca.MX) -> ca.MX:
        """Convert xyzw quaternions to a body-to-world rotation matrix."""
        q = q / ca.sqrt(ca.dot(q, q) + 1e-16)
        v, w = q[:3], q[3]
        skew = ca.vertcat(
            ca.horzcat(0, -v[2], v[1]), ca.horzcat(v[2], 0, -v[0]), ca.horzcat(-v[1], v[0], 0)
        )
        return ca.MX.eye(3) + 2 * w * skew + 2 * skew @ skew

    def discrete(self, dt: float, substeps: int = 4) -> ca.Function:
        """Discretize with RK4 and renormalize the propagated quaternion."""
        state = self.x
        h = dt / substeps
        for _ in range(substeps):
            k1 = self.dynamics(state, self.u)
            k2 = self.dynamics(state + h * k1 / 2, self.u)
            k3 = self.dynamics(state + h * k2 / 2, self.u)
            k4 = self.dynamics(state + h * k3, self.u)
            state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            state = ca.vertcat(state[:6], state[6:10] / ca.norm_2(state[6:10]), state[10:])
        return ca.Function("mpcc_step", [self.x, self.u], [state])

    def _hover_equilibrium(self) -> NDArray:
        """Find a bounded hover including any fitted constant force/torque residual."""
        from scipy.spatial.transform import Rotation

        initial = np.r_[np.zeros(3), np.full(4, self.mass * np.linalg.norm(self.gravity) / 4)]

        def state(value: NDArray) -> NDArray:
            return np.r_[
                np.zeros(6),
                Rotation.from_rotvec(value[:3]).as_quat(),
                np.zeros(3),
                value[3:],
                0.0,
                value[3:],
                np.zeros(3),
                1.0,
            ]

        def equations(value: NDArray) -> NDArray:
            rhs = np.asarray(self.dynamics(state(value), np.zeros(5))).ravel()
            return np.r_[rhs[3:6], rhs[10:13], value[2]]

        result = least_squares(
            equations,
            np.clip(
                initial,
                np.r_[[-1.0] * 3, [self.thrust_min] * 4],
                np.r_[[1.0] * 3, [self.thrust_max] * 4],
            ),
            bounds=(
                np.r_[[-1.0] * 3, [self.thrust_min] * 4],
                np.r_[[1.0] * 3, [self.thrust_max] * 4],
            ),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
        )
        if not result.success or np.linalg.norm(equations(result.x), ord=np.inf) > 1e-6:
            raise ValueError("The configured model has no admissible terminal hover equilibrium")
        return state(result.x)
