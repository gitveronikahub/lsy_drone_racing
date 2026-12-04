"""Contouring QPs using the state controller's exact acceleration-lag dynamics.

Virtual arc progress is an additional state, driven by a nonnegative progress speed.
Each QP linearizes the checked spatial route about the previous progress prediction.
Geometry and tunnel recovery share a penalized slack; command and slew limits are hard.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp

from lsy_drone_racing.control.state_controller_acados import AcadosStateMPC

if TYPE_CHECKING:
    from acados_template import AcadosOcpSolver
    from ml_collections import ConfigDict
    from numpy.typing import NDArray


@dataclass(frozen=True)
class ContouringSettings:
    """Weights and spatial limits for the acceleration-based MPCC variant."""

    contour_weight: float = 300.0
    lag_weight: float = 300.0
    velocity_weight: float = 6.0
    progress_weight: float = 1.0
    progress_speed: float = 6.5
    tunnel_width: float = 0.30
    gate_width: float = 0.07
    lag_limit: float = 0.20
    trust_region: float = 0.25
    iterations: int = 2

    @classmethod
    def from_config(cls, config: ConfigDict) -> ContouringSettings:
        """Read explicit MPCC overrides and reject invalid optimization parameters."""
        settings = cls(**{f.name: config.get(f"mpcc_{f.name}", f.default) for f in fields(cls)})
        for field in fields(cls):
            value = getattr(settings, field.name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"mpcc_{field.name} must be finite and positive")
        if int(settings.iterations) != settings.iterations or settings.iterations > 8:
            raise ValueError("mpcc_iterations must be an integer between 1 and 8")
        if settings.gate_width > 0.08:
            raise ValueError("mpcc_gate_width cannot exceed the planner's 0.08 m gate clearance")
        return settings


class AcadosContouringMPC(AcadosStateMPC):
    """Retain acceleration commands while optimizing progress and transverse error."""

    def __init__(
        self,
        tracking: AcadosStateMPC,
        dt: float,
        lower_position: NDArray,
        upper_position: NDArray,
        max_speed: float,
        settings: ContouringSettings,
    ):
        """Reuse the tracking model, including its command-grid slew limits."""
        self.steps, self.planes = tracking.steps, tracking.planes
        self.dynamics, self.inputs = tracking.dynamics, tracking.inputs
        self._settings, self._dt = settings, dt
        self._jerk = tracking._jerk.copy()
        self._nx, self._nu, self._ng = 13, 5, 23 + self.planes
        self._a = np.zeros((13, 13))
        self._a[:12, :12], self._a[12, 12] = tracking._a, 1.0
        self._b = np.zeros((13, 5))
        self._b[:12, :3], self._b[12, 3] = tracking._b[:, :3], dt
        self._position, self._velocity = self._a[:3], self._a[3:6]
        self._current_position = np.eye(13)[:3]
        self._base_c = np.zeros((self.steps, self._ng, 13))
        self._base_d = np.zeros((self.steps, self._ng, 5))
        self._base_c[:, :3, 9:12] = -np.eye(3)
        self._base_d[:, :3, :3] = np.eye(3)
        self._base_c[:, 3:15] = np.vstack(
            (self._velocity, -self._velocity, self._position, -self._position)
        )
        self._base_d[:, 3:15] = np.vstack((self._b[3:6], -self._b[3:6], self._b[:3], -self._b[:3]))
        self._base_d[:, 3 : 21 + self.planes, 4] = -1.0
        # Progress has hard path-end and local-linearization bounds, without geometry slack.
        self._base_c[:, -2:, 12] = [1, -1]
        self._base_d[:, -2:, 3] = [dt, -dt]
        self._lower = np.full((self.steps, self._ng), -1e6)
        self._upper = np.full((self.steps, self._ng), 1e6)
        self._lower[:, :3], self._upper[:, :3] = -self._jerk, self._jerk
        self._upper[:, 3:15] = np.r_[np.full(6, max_speed), upper_position, -lower_position]
        self._status = {"success": False, "return_status": "initializing"}
        self.solve_time_s = 0.0
        self._cache_source = Path(__file__).read_bytes() + repr(settings).encode()
        self._solver = self._create_solver(dt)

    def _create_solver(self, dt: float) -> AcadosOcpSolver:
        """Compile a linear model with stage-varying contouring costs and halfspaces."""
        ocp, model = AcadosOcp(), AcadosModel()
        model.name = "acceleration_contouring_mpc"
        model.x, model.u = ca.SX.sym("x", 13), ca.SX.sym("u", 5)
        model.disc_dyn_expr = ca.DM(self._a) @ model.x + ca.DM(self._b) @ model.u
        ocp.model = model
        options = ocp.solver_options
        options.N_horizon, options.tf = self.steps, self.steps * dt
        options.integrator_type, options.nlp_solver_type = "DISCRETE", "SQP_RTI"
        options.hessian_approx, options.qp_solver = "GAUSS_NEWTON", "PARTIAL_CONDENSING_HPIPM"
        options.qp_solver_cond_N = min(self.steps, 5)
        options.qp_solver_ric_alg = options.qp_solver_cond_ric_alg = 0
        options.qp_solver_iter_max = 80
        options.qp_solver_tol_stat = options.qp_solver_tol_comp = 1e-5
        options.qp_solver_tol_eq = options.qp_solver_tol_ineq = 1e-7
        options.qp_solver_warm_start, options.nlp_solver_warm_start_first_qp = 1, True
        options.cost_scaling, options.print_level = np.ones(self.steps + 1), 0
        ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
        ocp.cost.Vx, ocp.cost.Vu = np.zeros((14, 13)), np.zeros((14, 5))
        s = self._settings
        ocp.cost.W = np.diag(
            [2 * s.lag_weight, 2 * s.contour_weight, 2 * s.contour_weight]
            + [2 * s.velocity_weight] * 3
            + [0.16] * 3
            + [0.4] * 3
            + [2 * s.progress_weight, 2e4]
        )
        ocp.cost.yref = np.zeros(14)
        ocp.cost.W_e, ocp.cost.Vx_e = np.zeros((0, 0)), np.zeros((0, 13))
        ocp.cost.yref_e = np.empty(0)
        ocp.constraints.x0 = np.zeros(13)
        ocp.constraints.idxbu = np.arange(5)
        ocp.constraints.lbu = np.array([-15.4, -15.4, -15.4, 0, 0])
        ocp.constraints.ubu = np.array([15.4, 15.4, 15.4, s.progress_speed, 1e6])
        ocp.constraints.C, ocp.constraints.D = self._base_c[0], self._base_d[0]
        ocp.constraints.lg, ocp.constraints.ug = self._lower[0], self._upper[0]
        return self._compile_solver(ocp, dt)

    def solve(
        self,
        state: NDArray,
        progress: NDArray,
        position: NDArray,
        frames: NDArray,
        widths: NDArray,
        speed_limits: NDArray,
        progress_end: float,
        normals: NDArray,
        offsets: NDArray,
        fractions: NDArray,
        lower_acceleration: NDArray,
        upper_acceleration: NDArray,
        warm_control: NDArray,
    ) -> tuple[NDArray, NDArray]:
        """Solve one convex local contouring problem and check its hard constraints."""
        n, s = self.steps, self._settings
        c, d, upper = self._base_c.copy(), self._base_d.copy(), self._upper.copy()
        interpolated = (
            fractions[:, :, None, None] * self._position
            + (1 - fractions[:, :, None, None]) * self._current_position
        )
        c[:, 15 : 15 + self.planes] = -np.einsum("npi,npij->npj", normals, interpolated)
        d[:, 15 : 15 + self.planes, :3] = (
            -np.einsum("npi,ij->npj", normals, self._b[:3, :3]) * fractions[:, :, None]
        )
        upper[:, 15 : 15 + self.planes] = -offsets
        lower_input = np.column_stack((lower_acceleration, np.zeros((n, 2))))
        upper_input = np.column_stack((upper_acceleration, speed_limits, np.full(n, 1e6)))
        warm_control = np.clip(warm_control, lower_input, upper_input)
        warm_state = np.empty((n + 1, 13))
        warm_state[0] = state
        for k in range(n):
            warm_state[k + 1] = self._a @ warm_state[k] + self._b @ warm_control[k]
        self._solver.set_flat("x", warm_state.ravel())
        self._solver.set_flat("u", warm_control.ravel())
        self._solver.set(0, "lbx", state)
        self._solver.set(0, "ubx", state)
        for k in range(n):
            frame, tangent = frames[k], frames[k, 0]
            # e = p_next - r(s_bar) - t(s_bar)*(s_next-s_bar).
            error_x, error_u = frame @ self._position, frame @ self._b[:3]
            error_x[:, 12] -= frame @ tangent
            error_u[:, 3] -= self._dt * (frame @ tangent)
            origin = frame @ (position[k] - tangent * progress[k])
            vx, vu, reference = np.zeros((14, 13)), np.zeros((14, 5)), np.zeros(14)
            vx[:3], vu[:3], reference[:3] = error_x, error_u, origin
            vx[3:6], vu[3:6] = self._velocity, self._b[3:6]
            vu[3:6, 3] -= tangent
            vu[6:9, :3] = np.eye(3)
            vx[9:12, 9:12], vu[9:12, :3] = -np.eye(3), np.eye(3)
            vu[12, 3], reference[12] = 1, s.progress_speed
            vu[13, 4], reference[13] = 1, -0.0005
            start = 15 + self.planes
            c[k, start : start + 6] = np.vstack((error_x, -error_x))
            d[k, start : start + 6, :4] = np.vstack((error_u[:, :4], -error_u[:, :4]))
            upper[k, start : start + 6] = np.r_[origin + widths[k], -origin + widths[k]]
            upper[k, -2:] = [
                min(progress_end, progress[k] + s.trust_region),
                -max(0.0, progress[k] - s.trust_region),
            ]
            self._solver.cost_set(k, "Vx", vx, api="new")
            self._solver.cost_set(k, "Vu", vu, api="new")
            self._solver.cost_set(k, "yref", reference)
            self._solver.constraints_set(k, "C", c[k], api="new")
            self._solver.constraints_set(k, "D", d[k], api="new")
            self._solver.constraints_set(k, "lg", self._lower[k])
            self._solver.constraints_set(k, "ug", upper[k])
            self._solver.constraints_set(k, "lbu", lower_input[k])
            self._solver.constraints_set(k, "ubu", upper_input[k])
        status = self._solver.solve()
        self.solve_time_s = float(self._solver.get_stats("time_tot"))
        control = self._solver.get_flat("u").reshape(n, 5)
        states = self._solver.get_flat("x").reshape(n + 1, 13)
        finite = np.isfinite(control).all() and np.isfinite(states).all()
        slew = control[:, :3] - np.vstack((state[9:12], control[:-1, :3]))
        constraint = np.einsum("nri,ni->nr", c, states[:-1]) + np.einsum("nri,ni->nr", d, control)
        dynamics_error = states[1:] - states[:-1] @ self._a.T - control @ self._b.T
        valid = (
            finite
            and np.all(control >= lower_input - 1e-4)
            and np.all(control <= upper_input + 1e-4)
            and np.all(np.abs(slew) <= self._jerk + 1e-4)
            and np.all(states[1:, 12] >= -1e-4)
            and np.all(states[1:, 12] <= progress_end + 1e-4)
            and np.max(np.abs(dynamics_error)) <= 1e-4
            and np.all(constraint <= upper + 1e-4)
            and np.all(constraint >= self._lower - 1e-4)
        )
        self._status = {
            "success": status == 0 and bool(valid),
            "return_status": f"acceleration MPCC status {status}" + ("" if valid else " (bounds)"),
        }
        if not self._status["success"]:
            self._solver.reset()
        return states, control
