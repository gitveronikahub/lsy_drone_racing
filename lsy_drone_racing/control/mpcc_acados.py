"""Generated acados OCP for progress-maximizing quadrotor contouring control."""

from __future__ import annotations

import hashlib
import os
import platform
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from acados_template.builders import ocp_get_default_cmake_builder
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation

from lsy_drone_racing.control.state_controller_acados import _build_lock

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc_model import QuadrotorModel
    from lsy_drone_racing.control.mpcc_path import ContouringPath


@dataclass(frozen=True)
class MPCCSettings:
    """Eight paper objective weights and explicit numerical/physical settings."""

    path_samples: int = 128
    geometry_points: int = 2
    lag_weight: float = 800.0
    contour_weight: float = 80.0
    vertical_contour_weight: float = 80.0
    rate_weight: float = 0.1
    yaw_rate_weight: float = 0.1
    progress_weight: float = 0.2
    thrust_rate_weight: float = 0.05
    progress_reward: float = 3.5
    tunnel_width: float = 0.35
    gate_width: float = 0.055
    gate_inner_length: float = 0.21
    gate_transition: float = 0.12
    lag_limit: float = 0.05
    body_rate_limit: float = 6.0
    thrust_rate_limit: float = 1.0
    speed_limit: float = 6.5
    pole_margin: float = 0.015
    frame_margin: float = 0.015
    terminal_speed: float = 4.0
    terminal_velocity_weight: float = 1.0
    terminal_forward_weight: float = 0.3
    turning_acceleration: float = 8.0
    braking_acceleration: float = 4.0
    terminal_band: float = 1e-3
    takeoff_height: float = 0.30
    finish_distance: float = 1.0
    unseen_gate_speed: float = 2.0
    discovery_distance: float = 1.0
    capture_time: float = 0.20
    capture_width: float = 0.12
    condensing_steps: int = 20
    stalled_speed: float = 0.20
    stalled_time: float = 0.30
    backup_steps: int = 3
    iterations: int = 10
    initial_iterations: int = 30
    feasibility_tolerance: float = 2e-3
    motor_dynamics_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        """Reject invalid bounds/weights before acados creates compiled artifacts."""
        for name, value in vars(self).items():
            if name in ("pole_margin", "frame_margin"):
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"mpcc_{name} must be finite and nonnegative")
            elif not np.isfinite(value) or value <= 0:
                raise ValueError(f"mpcc_{name} must be finite and positive")
        for name in (
            "path_samples",
            "geometry_points",
            "iterations",
            "initial_iterations",
            "condensing_steps",
            "backup_steps",
        ):
            if int(getattr(self, name)) != getattr(self, name):
                raise ValueError(f"mpcc_{name} must be an integer")
        if self.path_samples < 8 or self.gate_width > self.tunnel_width:
            raise ValueError("Need at least eight path samples and gate_width <= tunnel_width")
        if self.geometry_points not in (2, 4):
            raise ValueError("mpcc_geometry_points must be 2 or 4")
        if self.gate_width > 0.08:
            raise ValueError("Gate half-width cannot exceed the planner's 8 cm clearance")
        if self.gate_inner_length < self.lag_limit + 0.15:
            raise ValueError(
                "The narrow gate corridor must cover lag error and inflated frame depth"
            )


class AcadosMPCC:
    """Solve nonlinear dynamics, hard geometry, and a moving terminal target with SQP-RTI."""

    def __init__(
        self,
        model: QuadrotorModel,
        settings: MPCCSettings,
        steps: int,
        dt: float,
        control_dt: float,
        planes: int,
        gates: int,
        lower: NDArray,
        upper: NDArray,
    ):
        """Compile once per physical model/structure, with geometry as runtime parameters."""
        self.model, self.settings = model, settings
        self.nx = 22
        self._model_parameters = model.hover[22:].copy()
        self.steps, self.dt, self.control_dt = steps, dt, control_dt
        self.planes, self.gates = planes, gates
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        # HPIPM operates on comparable magnitudes rather than mixing decinewton
        # motor forces with metre coordinates and several rad/s body rates.
        self.state_scale = np.r_[
            np.ones(3),
            np.full(3, 3.0),
            np.ones(4),
            np.full(3, 6.0),
            np.full(4, 0.1),
            1.0,
            np.full(4, 0.1),
            np.ones(3),
            1.0,
        ]
        self.step = model.discrete(dt)
        self.command_step = model.discrete(control_dt)
        self.check_step = model.discrete(dt / 4, substeps=1)
        self.solve_time_s = 0.0
        self.qp_failures = 0
        self.last_violation = {}
        self.last_status = "initializing"
        self._warm_x = self._warm_u = None
        self._current_ubu = np.tile(
            np.r_[[settings.thrust_rate_limit] * 4, settings.speed_limit], (steps, 1)
        )
        self._ocp = self._build_ocp()
        self._tube_lower = np.tile(self.lh, (steps, 1))
        self.batch_step = self.step.map(steps)
        self.batch_check_step = self.check_step.map(steps)
        self._batch_constraints = self._constraints.map(steps)
        self._solver = self._create_solver()
        self._bind_native_validation()
        self._solver.update_qp_solver_cond_N(min(settings.condensing_steps, steps))
        # Tuning weights and the speed profile are runtime data. Reusing native
        # code must not retain the weights baked into an earlier cached build.
        for stage in range(steps):
            self._solver.cost_set(stage, "W", self._ocp.cost.W)
            self._solver.cost_set(stage, "yref", self._ocp.cost.yref)
        self._solver.cost_set(steps, "W", self._ocp.cost.W_e)
        self._solver.cost_set(steps, "yref", self._ocp.cost.yref_e)
        # The terminal equalities have no interior. Avoid driving HPIPM's
        # complementarity below useful floating-point accuracy on those rows.
        for field, value in (
            ("qp_tol_stat", 1e-5),
            ("qp_tol_eq", 1e-7),
            ("qp_tol_ineq", 1e-7),
            ("qp_tol_comp", 1e-4),
        ):
            self._solver.options_set(field, value)
        self._solver.options_set("globalization_fixed_step_length", 0.5)
        hover = model.hover.copy()
        allocation = np.ones((4, 4))
        for motor in range(4):
            plus, minus = hover.copy(), hover.copy()
            plus[13 + motor] += 1e-5
            minus[13 + motor] -= 1e-5
            allocation[1:, motor] = (
                np.asarray(model.torque(plus)).ravel() - np.asarray(model.torque(minus)).ravel()
            ) / 2e-5
        self._allocation_inverse = np.linalg.inv(allocation)

    def _bind_native_validation(self) -> None:
        """Compile physical-unit validation kernels with CasADi's own integer ABI.

        acados generates 32-bit CasADi metadata; loading those functions directly
        through a 64-bit CasADi external interface is invalid. Build a separate
        checked bundle with the matching ABI, sharing the existing build cache.
        """
        x, u, p = self.model.x, self.model.u, self._ocp.model.p
        functions = (
            ca.Function("mpcc_validation_step", [x, u], [self.step(x, u)]),
            ca.Function("mpcc_validation_command", [x, u], [self.command_step(x, u)]),
            ca.Function("mpcc_validation_check", [x, u], [self.check_step(x, u)]),
            ca.Function("mpcc_validation_constraints", [x, u, p], [self._constraints(x, u, p)]),
        )
        signature = hashlib.sha256(
            b"mpcc_validation_int64_v1"
            + b"".join(function.serialize().encode() for function in functions)
            + repr((platform.system(), platform.machine(), ca.__version__)).encode()
        ).hexdigest()[:16]
        directory = Path(self._ocp.code_export_directory) / f"validation_{signature}"
        directory.mkdir(parents=True, exist_ok=True)
        suffix = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
        library = directory / f"validation.{suffix}"
        with _build_lock(directory):
            if not library.is_file():
                generator = ca.CodeGenerator("validation.c", {"casadi_int": "long long int"})
                for function in functions:
                    generator.add(function)
                source = generator.generate(str(directory) + os.sep)
                temporary = directory / f"validation.tmp.{suffix}"
                compiler = shlex.split(os.environ.get("CC", "gcc" if os.name == "nt" else "cc"))
                flags = ["-O3", "-dynamiclib" if platform.system() == "Darwin" else "-shared"]
                if os.name != "nt":
                    flags.append("-fPIC")
                try:
                    subprocess.run(
                        [*compiler, *flags, source, "-o", str(temporary), "-lm"],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(f"MPCC validation compiler failed:\n{exc.stderr}") from exc
                temporary.replace(library)
        self.step, self.command_step, self.check_step, compiled_constraints = (
            ca.external(function.name(), str(library)) for function in functions
        )
        self.batch_step = self.step.map(self.steps)
        self.batch_check_step = self.check_step.map(self.steps)
        self._batch_constraints = compiled_constraints.map(self.steps)

    def _build_ocp(self) -> AcadosOcp:
        """Express equations (6)-(7) in world coordinates using a parametric centerline."""
        s, physical = self.settings, self.model
        ocp, model = AcadosOcp(), AcadosModel()
        model.name = "quadrotor_mpcc"
        x, u = physical.x, physical.u
        model.x, model.u = x, u
        count = s.path_samples
        p = ca.MX.sym("parameters", 19 * count + 1 + self.gates + 4 + 5 * self.planes)
        model.p = p
        knots = make_interp_spline(np.linspace(0, 1, count), np.zeros(count), k=3).t.tolist()
        length = p[19 * count]
        theta = x[17]
        coordinate = theta / ca.fmax(length, 1e-6)
        centre = ca.bspline(coordinate, p[: 3 * count], [knots], [3], 3, {})
        tangent = ca.jacobian(centre, x)[:, 17]
        tangent /= ca.sqrt(ca.dot(tangent, tangent) + 1e-16)
        normal = ca.bspline(coordinate, p[3 * count : 6 * count], [knots], [3], 3, {})
        normal -= tangent * ca.dot(normal, tangent)
        normal /= ca.sqrt(ca.dot(normal, normal) + 1e-16)
        binormal = ca.cross(tangent, normal)
        error = x[:3] - centre
        lag, lateral, vertical = (
            ca.dot(error, tangent),
            ca.dot(error, normal),
            ca.dot(error, binormal),
        )
        width = s.tunnel_width
        for i in range(self.gates):
            gate_theta = p[19 * count + 1 + i]
            distance = ca.fmax(ca.fabs(theta - gate_theta) - s.gate_inner_length, 0)
            gate_width = (
                s.gate_width
                + (s.tunnel_width - s.gate_width) * ca.tanh(distance / s.gate_transition) ** 2
            )
            width = ca.fmin(width, gate_width)
        tunnel = ca.vertcat(
            lag, width - lateral, width + lateral, width - vertical, width + vertical
        )
        next_state = self.step(x, u)
        model.xdot = ca.MX.sym("xdot", self.nx)
        model.f_expl_expr = physical.rhs[: self.nx]
        model.f_impl_expr = model.xdot - physical.rhs[: self.nx]
        start = 19 * count + 1 + self.gates + 4
        normals = ca.reshape(p[start : start + 3 * self.planes], 3, self.planes).T
        offsets = p[start + 3 * self.planes : start + 4 * self.planes]
        fraction = p[start + 4 * self.planes :]
        geometry = (
            (1 - fraction) * (normals @ x[:3]) + fraction * (normals @ next_state[:3]) - offsets
        )
        available = 4 * physical.thrust_max * x[25] / physical.mass - ca.norm_2(
            ca.DM(physical.gravity) + x[22:25]
        )
        braking = ca.fmin(s.braking_acceleration, ca.fmax(0.1, available))
        speed = ca.sqrt(ca.dot(x[3:6], x[3:6]) + 1e-8) - 1e-4
        stopping = (
            2 * braking * (length - theta)
            - ca.dot(x[3:6], x[3:6])
            - 2 * braking * s.capture_time * speed
        )
        model.con_h_expr = ca.vertcat(tunnel, geometry, stopping)
        # The measured state can be outside a newly discovered tunnel. Initial
        # geometry applies to the *next* state; subsequent nodes retain hard bounds.
        model.con_h_expr_0 = model.con_h_expr
        continuation = ca.bspline(coordinate, p[6 * count : 19 * count], [knots], [3], 13, {})
        model.con_h_expr_e = ca.vertcat(x[:3] - centre, stopping)
        velocity_error = x[3:6] - continuation[:3]
        model.cost_y_expr_e = ca.vertcat(
            ca.dot(velocity_error, tangent),
            ca.dot(velocity_error, normal),
            ca.dot(velocity_error, binormal),
            x[6:9] - continuation[3:6],
            x[10:13] - continuation[6:9],
            x[13:17] - continuation[9:13],
        )
        # Complete the square: R*v² - mu*v == R*(v-mu/(2R))² + const.
        # This keeps the exact progress reward while allowing a Gauss-Newton Hessian.
        output = ca.vertcat(lag, lateral, vertical, x[10:13], u[:4], u[4])
        model.cost_y_expr = output
        weights = np.array(
            [
                s.lag_weight,
                s.contour_weight,
                s.vertical_contour_weight,
                s.rate_weight,
                s.rate_weight,
                s.yaw_rate_weight,
                *([s.thrust_rate_weight / (physical.thrust_max - physical.thrust_min) ** 2] * 4),
                s.progress_weight,
            ]
        )
        ocp.model = model
        ocp.parameter_values = np.zeros(p.numel())
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.W = np.diag(2 * weights)
        ocp.cost.yref = np.r_[np.zeros(10), s.progress_reward / (2 * s.progress_weight)]
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.cost.W_e = np.diag(
            [s.terminal_forward_weight, s.terminal_velocity_weight, s.terminal_velocity_weight]
            + [0.2] * 3
            + [0.1] * 3
            + [2.0] * 4
        )
        ocp.cost.yref_e = np.zeros(13)
        ocp.constraints.x0 = np.r_[np.zeros(9), 1.0, np.zeros(self.nx - 10)]
        self.idxbx = np.r_[np.arange(6), 9, np.arange(10, self.nx)]
        self.lbx = np.r_[
            self.lower,
            [-s.speed_limit] * 3,
            0.05,
            [-s.body_rate_limit] * 3,
            [physical.thrust_min] * 4,
            0,
            [physical.thrust_min] * 4,
        ]
        self.ubx = np.r_[
            self.upper,
            [s.speed_limit] * 3,
            1.01,
            [s.body_rate_limit] * 3,
            [physical.thrust_max] * 4,
            1e6,
            [physical.thrust_max] * 4,
        ]
        ocp.constraints.idxbx = self.idxbx
        ocp.constraints.lbx, ocp.constraints.ubx = self.lbx.copy(), self.ubx.copy()
        ocp.constraints.idxbx_e = self.idxbx
        ocp.constraints.lbx_e, ocp.constraints.ubx_e = self.lbx.copy(), self.ubx.copy()
        ocp.constraints.idxbu = np.arange(5)
        self.lbu = np.r_[[-s.thrust_rate_limit] * 4, 0.0]
        self.ubu = np.r_[[s.thrust_rate_limit] * 4, s.speed_limit]
        ocp.constraints.lbu, ocp.constraints.ubu = self.lbu.copy(), self.ubu.copy()
        self.lh = np.r_[-s.lag_limit, np.zeros(5 + self.planes)]
        self.uh = np.r_[s.lag_limit, np.full(5 + self.planes, 1e10)]
        ocp.constraints.lh, ocp.constraints.uh = self.lh.copy(), self.uh.copy()
        ocp.constraints.lh_0, ocp.constraints.uh_0 = self.lh.copy(), self.uh.copy()
        ocp.constraints.lh_0[:5], ocp.constraints.uh_0[:5] = -1e6, 1e6
        # A microunit numerical band gives HPIPM a nonempty interior; representing
        # these equalities as two exactly coincident inequalities can produce NaNs
        # in its final complementarity iterations on this model.
        self.lh_e = np.r_[np.full(3, -s.terminal_band), 0]
        self.uh_e = np.r_[np.full(3, s.terminal_band), 1e10]
        ocp.constraints.lh_e, ocp.constraints.uh_e = self.lh_e.copy(), self.uh_e.copy()
        # Elastic SQP subproblems can recover from a newly measured path without
        # an infeasible linearization poisoning HPIPM. Acceptance below still
        # requires the original nonlinear tube and terminal bounds, without slack.
        elastic = 6 + self.planes
        soft_bounds = len(self.idxbx)
        ocp.constraints.idxsbx = ocp.constraints.idxsbx_e = np.arange(soft_bounds)
        ocp.constraints.idxsh = ocp.constraints.idxsh_0 = np.arange(elastic)
        ocp.constraints.idxsh_e = np.arange(4)
        ocp.cost.Zl = ocp.cost.Zu = np.full(elastic + soft_bounds, 1e3)
        ocp.cost.zl = ocp.cost.zu = np.full(elastic + soft_bounds, 1e3)
        ocp.cost.Zl_0 = ocp.cost.Zu_0 = np.full(elastic, 1e3)
        ocp.cost.zl_0 = ocp.cost.zu_0 = np.full(elastic, 1e3)
        ocp.cost.Zl_e = ocp.cost.Zu_e = np.r_[np.full(soft_bounds, 1e3), np.full(3, 1e4), 1e3]
        ocp.cost.zl_e = ocp.cost.zu_e = np.full(soft_bounds + 4, 1e3)
        options = ocp.solver_options
        options.N_horizon, options.tf = self.steps, self.steps * self.dt
        options.integrator_type, options.nlp_solver_type = "ERK", "SQP_RTI"
        options.sim_method_num_stages, options.sim_method_num_steps = 4, 4
        options.hessian_approx = "GAUSS_NEWTON"
        options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        options.qp_solver_cond_N = min(5, self.steps)
        options.qp_solver_ric_alg = options.qp_solver_cond_ric_alg = 0
        options.qp_solver_iter_max = 100
        options.qp_solver_tol_stat = 1e-5
        options.qp_solver_tol_eq = options.qp_solver_tol_ineq = 1e-7
        options.qp_solver_tol_comp = 1e-4
        options.qp_solver_warm_start = 1
        options.nlp_solver_warm_start_first_qp = True
        options.levenberg_marquardt = 1e-4
        options.globalization_fixed_step_length = 0.5
        options.print_level = 0
        self._constraints = ca.Function("mpcc_constraints", [x, u, p], [model.con_h_expr])
        self._terminal = ca.Function("mpcc_terminal", [x, p], [model.con_h_expr_e])
        self._terminal_tracking = ca.Function(
            "mpcc_terminal_tracking", [x, p], [model.cost_y_expr_e]
        )
        self._reference = ca.Function(
            "mpcc_reference", [x, p], [centre, tangent, normal, binormal, width]
        )
        scaled = ca.MX.sym("scaled_state", self.nx)
        known = 19 * count + 1 + self.gates
        replacement = ca.vertcat(self.state_scale[: self.nx] * scaled, p[known : known + 4])
        for field in ("con_h_expr", "con_h_expr_0", "con_h_expr_e", "cost_y_expr", "cost_y_expr_e"):
            setattr(model, field, ca.substitute(getattr(model, field), x, replacement))
        model.f_expl_expr = (
            ca.substitute(physical.rhs[: self.nx], x, replacement) / self.state_scale[: self.nx]
        )
        model.f_impl_expr = model.xdot - model.f_expl_expr
        model.x = scaled
        ocp.constraints.lbx /= self.state_scale[self.idxbx]
        ocp.constraints.ubx /= self.state_scale[self.idxbx]
        ocp.constraints.lbx_e /= self.state_scale[self.idxbx]
        ocp.constraints.ubx_e /= self.state_scale[self.idxbx]
        return ocp

    def _create_solver(self) -> AcadosOcpSolver:
        """Cache compiled artifacts with the same locking/platform rules as tracking MPC."""
        ocp = self._ocp
        suffix = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
        prefix = "" if os.name == "nt" else "lib"
        dependency = Path(ocp.acados_lib_path) / f"{prefix}acados.{suffix}"
        stamp = dependency.stat().st_mtime_ns if dependency.is_file() else None
        cost = ca.Function(
            "mpcc_cost", [ocp.model.x, ocp.model.u, ocp.model.p], [ocp.model.cost_y_expr]
        )
        signature = hashlib.sha256(
            b"mpcc_elastic_scaled_moving_terminal_v4"
            + self.state_scale.tobytes()
            + self.model.dynamics.serialize().encode()
            + self._constraints.serialize().encode()
            + self._terminal.serialize().encode()
            + self._terminal_tracking.serialize().encode()
            + cost.serialize().encode()
            + self.lbx.tobytes()
            + self.ubx.tobytes()
            + self.lh.tobytes()
            + self.uh.tobytes()
            + self.lbu.tobytes()
            + self.ubu.tobytes()
            + repr(
                (
                    self.steps,
                    self.dt,
                    ocp.solver_options.integrator_type,
                    ocp.solver_options.sim_method_num_steps,
                    tuple(
                        getattr(ocp.solver_options, field)
                        for field in (
                            "nlp_solver_type",
                            "hessian_approx",
                            "qp_solver",
                            "hpipm_mode",
                            "qp_solver_cond_N",
                            "qp_solver_ric_alg",
                            "qp_solver_cond_ric_alg",
                            "qp_solver_iter_max",
                            "levenberg_marquardt",
                        )
                    ),
                    self.planes,
                    self.gates,
                    self.lower.tolist(),
                    self.upper.tolist(),
                    platform.system(),
                    platform.machine(),
                    ca.__version__,
                    ocp.acados_lib_path,
                    stamp,
                )
            ).encode()
        ).hexdigest()[:16]
        directory = Path(__file__).resolve().parents[2] / "c_generated_code" / f"mpcc_{signature}"
        directory.mkdir(parents=True, exist_ok=True)
        ocp.code_export_directory = str(directory)
        library = directory / f"{prefix}acados_ocp_solver_{ocp.model.name}.{suffix}"
        json_file = directory / "ocp.json"
        builder = None
        if os.name == "nt":
            builder = ocp_get_default_cmake_builder()
            builder.generator, builder.build_dir = "MinGW Makefiles", "build-mingw"
        with _build_lock(directory):
            build = not (library.is_file() and json_file.is_file())
            return AcadosOcpSolver(
                ocp,
                json_file=str(json_file),
                build=build,
                generate=build,
                cmake_builder=builder,
                verbose=False,
            )

    def reset(self) -> None:
        """Discard iterates after a geometry change or a rejected solution."""
        self._warm_x = self._warm_u = None
        self._solver.reset()

    def parameters(
        self, path: ContouringPath, normals: NDArray, offsets: NDArray, fractions: NDArray
    ) -> NDArray:
        """Assemble each stage's centerline, tunnel widths and local obstacle planes."""
        gates = np.full(self.gates, -1e6)
        gates[: len(path.gate_progress)] = path.gate_progress
        shared = np.r_[path.coefficients, path.length, gates, self._model_parameters]
        return np.column_stack(
            (np.tile(shared, (self.steps, 1)), normals.reshape(self.steps, -1), offsets, fractions)
        )

    def _initial_iterate(self, state: NDArray, path: ContouringPath) -> tuple[NDArray, NDArray]:
        """Initialize along the checked path rather than stationary shooting nodes."""
        states = np.tile(state, (self.steps + 1, 1))
        progress = state[17]
        speed = max(0.0, np.dot(state[3:6], path.frame(progress)[0]))
        for k in range(1, self.steps + 1):
            preview = progress + max(speed * self.dt, 2 * self.dt**2)
            target = max(0.0, float(path.speed_spline(min(1, preview / path.length))))
            next_speed = np.clip(target, max(0, speed - 4 * self.dt), speed + 4 * self.dt)
            progress = min(path.length, progress + 0.5 * (speed + next_speed) * self.dt)
            states[k, :3], states[k, 17] = path.position(progress), progress
            states[k, 3:6] = path.frame(progress)[0] * next_speed
            speed = next_speed
        acceleration = np.clip(np.gradient(states[:, 3:6], self.dt, axis=0), -6, 6)
        force = self.model.mass * (acceleration - self.model.gravity - state[22:25]) / state[25]
        collective = np.clip(
            np.linalg.norm(force, axis=1), 4 * self.model.thrust_min, 4 * self.model.thrust_max
        )
        yaw = Rotation.from_quat(state[6:10]).as_euler("xyz")[2]
        for k in range(1, self.steps):
            z_axis = force[k] / max(np.linalg.norm(force[k]), 1e-9)
            y_axis = np.cross(z_axis, [np.cos(yaw), np.sin(yaw), 0])
            y_axis /= np.linalg.norm(y_axis)
            matrix = np.column_stack((np.cross(y_axis, z_axis), y_axis, z_axis))
            states[k, 6:10] = Rotation.from_matrix(matrix).as_quat()
        terminal = path.terminal_spline(states[-1, 17] / path.length)
        states[-1, 3:9] = terminal[:6]
        states[-1, 9] = np.sqrt(max(1e-9, 1 - np.sum(terminal[3:6] ** 2)))
        states[-1, 10:17] = terminal[6:13]
        rotations = Rotation.from_quat(states[:, 6:10])
        states[1:-1, 10:13] = np.clip(
            (rotations[1:-1].inv() * rotations[2:]).as_rotvec() / self.dt,
            -self.settings.body_rate_limit,
            self.settings.body_rate_limit,
        )
        angular_acceleration = np.gradient(states[:, 10:13], self.dt, axis=0)
        for k in range(1, self.steps):
            omega = states[k, 10:13]
            torque = self.model.inertia @ angular_acceleration[k] + np.cross(
                omega, self.model.inertia @ omega
            )
            states[k, 13:17] = np.clip(
                self._allocation_inverse @ np.r_[collective[k], torque],
                self.model.thrust_min,
                self.model.thrust_max,
            )
        states[1:, 18:22] = np.clip(
            states[1:, 13:17] + 0.06 * np.gradient(states[:, 13:17], self.dt, axis=0)[1:],
            self.model.thrust_min,
            self.model.thrust_max,
        )
        controls = np.column_stack(
            (np.diff(states[:, 18:22], axis=0) / self.dt, np.diff(states[:, 17]) / self.dt)
        )
        return states, np.clip(controls, self.lbu, self.ubu)

    def solve(
        self,
        state: NDArray,
        path: ContouringPath,
        normals: NDArray,
        offsets: NDArray,
        fractions: NDArray,
        progress_limit: float,
        geometry: Callable[[NDArray], tuple[NDArray, NDArray, NDArray]] | None = None,
    ) -> tuple[NDArray, NDArray] | None:
        """Shift the previous iterate, update measurements, and reject infeasible solutions."""
        self._model_parameters = state[22:].copy()
        parameters = self.parameters(path, normals, offsets, fractions)
        first = self._warm_x is None
        self._solver.options_set("globalization_fixed_step_length", 0.5 if first else 1.0)
        if first:
            states, controls = self._initial_iterate(state, path)
        else:
            shift = self.control_dt / self.dt
            grid = np.arange(self.steps + 1)
            extended = np.vstack(
                (self._warm_x, np.asarray(self.step(self._warm_x[-1], self._warm_u[-1])).ravel())
            )
            states = np.column_stack(
                [
                    np.interp(grid + shift, np.arange(self.steps + 2), extended[:, i])
                    for i in range(self.model.nx)
                ]
            )
            states[:, 6:10] /= np.linalg.norm(states[:, 6:10], axis=1)[:, None]
            grid_u = np.arange(self.steps)
            controls = np.column_stack(
                [np.interp(grid_u + shift, grid_u, self._warm_u[:, i]) for i in range(5)]
            )
            states[:, 17] = np.clip(states[:, 17], state[17], progress_limit)
            states[0] = state
        if geometry is not None:
            parameters = self.parameters(path, *geometry(states))
        self._set_progress_bounds(states, path)
        _, normal, binormal = path.frame(state[17])
        axes = np.vstack((normal, binormal))
        error = axes @ (state[:3] - path.position(state[17]))
        transverse_speed = axes @ state[3:6]
        capture = np.clip(
            abs(error)
            + self.settings.capture_time * abs(transverse_speed)
            - self.settings.gate_width,
            0,
            self.settings.capture_width,
        )
        self._tube_lower = np.tile(self.lh, (self.steps, 1))
        decay = np.exp(-np.arange(self.steps) * self.dt / self.settings.capture_time)
        self._tube_lower[:, 1:5] -= decay[:, None] * np.repeat(capture, 2)
        self._solver.set_flat("x", (states[:, : self.nx] / self.state_scale[: self.nx]).ravel())
        self._solver.set_flat("u", controls.ravel())
        self._solver.constraints_set(0, "lbx", state[: self.nx] / self.state_scale[: self.nx])
        self._solver.constraints_set(0, "ubx", state[: self.nx] / self.state_scale[: self.nx])
        upper = self.ubx.copy()
        upper[np.flatnonzero(self.idxbx == 17)[0]] = progress_limit
        for k in range(self.steps + 1):
            self._solver.set(k, "p", parameters[min(k, self.steps - 1)])
            if k:
                self._solver.constraints_set(k, "ubx", upper / self.state_scale[self.idxbx])
            if k == self.steps:
                self._solver.constraints_set(k, "lh", self.lh_e)
                self._solver.constraints_set(k, "uh", self.uh_e)
            if k < self.steps:
                lower_h, upper_h = self._tube_lower[k].copy(), self.uh.copy()
                if k == 0:
                    lower_h[:5], upper_h[:5] = -1e6, 1e6
                self._solver.constraints_set(k, "lh", lower_h)
                self._solver.constraints_set(k, "uh", upper_h)
        self.solve_time_s = 0.0
        iterations = self.settings.initial_iterations if first else self.settings.iterations
        for refinement in range(iterations):
            status = self._solver.solve()
            self.solve_time_s += float(self._solver.get_stats("time_tot"))
            self.last_status = f"acados status {status}"
            if status:
                self.qp_failures += 1
                qp_status = int(np.asarray(self._solver.get_stats("qp_stat")).ravel()[-1])
                name = {1: "MAX_ITER", 2: "MIN_STEP", 3: "NAN_SOL", 4: "INCONS_EQ"}.get(
                    qp_status, str(qp_status)
                )
                self.last_status += f" (HPIPM {name})"
                break
            physical = (
                self._solver.get_flat("x").reshape(self.steps + 1, self.nx)
                * self.state_scale[: self.nx]
            )
            states = np.column_stack(
                (physical, np.tile(self._model_parameters, (self.steps + 1, 1)))
            )
            controls = self._solver.get_flat("u").reshape(self.steps, 5)
            if not np.isfinite(states).all() or not np.isfinite(controls).all():
                self.last_status = "nonfinite acados iterate"
                break
            self._set_progress_bounds(states, path)
            violation = self._violation(states, controls, parameters, progress_limit)
            if not np.isfinite(violation):
                self.last_status = "nonfinite model or constraint evaluation"
                break
            # Let the nonlinear iterate settle before moving its convex obstacle
            # approximation. Always recheck freshly generated planes before return.
            if geometry is not None and (
                violation <= self.settings.feasibility_tolerance or refinement % 3 == 2
            ):
                parameters = self.parameters(path, *geometry(states))
                for k in range(self.steps + 1):
                    self._solver.set(k, "p", parameters[min(k, self.steps - 1)])
                violation = self._violation(states, controls, parameters, progress_limit)
                if not np.isfinite(violation):
                    self.last_status = "nonfinite model or constraint evaluation"
                    break
            worst = max(self.last_violation, key=self.last_violation.get)
            self.last_status = f"acados status 0, violation {violation:.3g} ({worst})"
            if violation <= self.settings.feasibility_tolerance:
                self._warm_x, self._warm_u = states.copy(), controls.copy()
                return states, controls
        self.reset()
        return None

    def _set_progress_bounds(self, states: NDArray, path: ContouringPath) -> None:
        """Reserve alignment time until a gate's measured pose becomes available."""
        caps = np.full(self.steps, self.settings.speed_limit)
        for gate in getattr(path, "unseen_gate_progress", ()):
            remaining = np.maximum(gate - states[:-1, 17] - self.settings.discovery_distance, 0)
            caps = np.minimum(
                caps,
                np.sqrt(
                    self.settings.unseen_gate_speed**2
                    + 2 * self.settings.braking_acceleration * remaining
                ),
            )
        bounds = np.column_stack((np.full((self.steps, 4), self.settings.thrust_rate_limit), caps))
        for k in range(self.steps):
            if not np.array_equal(bounds[k], self._current_ubu[k]):
                self._solver.constraints_set(k, "ubu", bounds[k])
        self._current_ubu = bounds

    def _violation(
        self, states: NDArray, controls: NDArray, parameters: NDArray, limit: float
    ) -> float:
        """Check physical bounds, nonlinear tunnel/terminal constraints and dynamics defects."""
        if not np.isfinite(states).all() or not np.isfinite(controls).all():
            return float("inf")
        upper = self.ubx.copy()
        upper[np.flatnonzero(self.idxbx == 17)[0]] = limit
        values = states[1:, self.idxbx]
        h = np.asarray(self._batch_constraints(states[:-1].T, controls.T, parameters.T)).T
        lower_h, upper_h = self._tube_lower.copy(), np.tile(self.uh, (self.steps, 1))
        lower_h[0, :5], upper_h[0, :5] = -1e6, 1e6
        defect = np.asarray(self.batch_step(states[:-1].T, controls.T)).T - states[1:]
        terminal = np.asarray(self._terminal(states[-1], parameters[-1])).ravel()
        if not all(np.isfinite(value).all() for value in (h, defect, terminal)):
            self.last_violation = {"nonfinite constraint evaluation": float("inf")}
            return float("inf")
        self.last_violation = {
            "bounds": float(
                max(
                    0,
                    np.max(self.lbx - values),
                    np.max(values - upper),
                    np.max(self.lbu - controls),
                    np.max(controls - self._current_ubu),
                    np.max(abs(states[:, 22:25])) - 3,
                    0.75 - np.min(states[:, 25]),
                    np.max(states[:, 25]) - 1.35,
                )
            ),
            "tube": float(
                max(0, np.max(lower_h[:, :5] - h[:, :5]), np.max(h[:, :5] - upper_h[:, :5]))
            ),
            "geometry": float(
                max(0, np.max(lower_h[:, 5:] - h[:, 5:]), np.max(h[:, 5:] - upper_h[:, 5:]))
            ),
            # Millimetre-scale geometry tolerance is much too loose for motor
            # force defects, which amplify through angular acceleration over N
            # shooting intervals. Scale the equality check independently.
            "dynamics": float(
                max(
                    np.max(abs(defect)),
                    np.max(abs(defect[:, 13:17]))
                    * self.settings.feasibility_tolerance
                    / self.settings.motor_dynamics_tolerance,
                )
            ),
            "terminal": float(max(0, np.max(self.lh_e - terminal), np.max(terminal - self.uh_e))),
        }
        return float(max(self.last_violation.values()))
