"""Compiled, stage-structured tracking MPC for the full-state drone interface.

The state contains position, velocity, acceleration and the preceding effective input.
Exact discrete acceleration-lag dynamics and linear constraints make each RTI step a
convex QP. One nonnegative slack per stage matches the shared geometry slack used by
the OSQP implementation; acceleration and input slew remain hard constraints.
"""

from __future__ import annotations

import hashlib
import os
import platform
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from acados_template.builders import ocp_get_default_cmake_builder

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray


@contextmanager
def _build_lock(directory: Path) -> Iterator[None]:
    """Serialize code generation/loading when multiple processes share the same cache."""
    with (directory / ".build.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class AcadosStateMPC:
    """Solve the lag-aware tracking problem with a generated SQP-RTI/HPIPM solver."""

    def __init__(
        self,
        dynamics: NDArray,
        inputs: NDArray,
        steps: int,
        dt: float,
        planes: int,
        jerk_steps: NDArray,
        lower_position: NDArray,
        upper_position: NDArray,
        max_speed: float,
    ):
        """Build once per model signature and reuse compiled code across episodes."""
        self.steps, self.planes = steps, planes
        self.dynamics, self.inputs = dynamics, inputs
        self._jerk = jerk_steps.reshape(steps, 3)
        self._nx, self._nu, self._ng = 12, 4, 15 + planes
        self._a = np.zeros((12, 12))
        self._a[:9, :9] = dynamics
        self._b = np.zeros((12, 4))
        self._b[:9, :3], self._b[9:, :3] = inputs, np.eye(3)
        self._position = self._a[:3]
        self._velocity = self._a[3:6]
        self._current_position = np.eye(12)[:3]
        self._base_c = np.zeros((steps, self._ng, 12))
        self._base_d = np.zeros((steps, self._ng, 4))
        self._base_c[:, :3, 9:] = -np.eye(3)
        self._base_d[:, :3, :3] = np.eye(3)
        self._base_c[:, 3:15] = np.vstack(
            (self._velocity, -self._velocity, self._position, -self._position)
        )
        self._base_d[:, 3:15] = np.vstack((self._b[3:6], -self._b[3:6], self._b[:3], -self._b[:3]))
        self._base_d[:, 3:, 3] = -1.0
        self._lower = np.full((steps, self._ng), -1e6)
        self._lower[:, :3] = -self._jerk
        self._upper = np.full((steps, self._ng), 1e6)
        self._upper[:, :3] = self._jerk
        self._upper[:, 3:15] = np.r_[np.full(6, max_speed), upper_position, -lower_position]
        self._status = {"success": False, "return_status": "initializing"}
        self.solve_time_s = 0.0
        self._solver = self._create_solver(dt)

    def _create_solver(self, dt: float) -> AcadosOcpSolver:
        """Generate a discrete linear OCP with the same stage objective as condensed OSQP."""
        ocp = AcadosOcp()
        model = AcadosModel()
        model.name = "state_reference_mpc"
        model.x = ca.SX.sym("x", 12)
        model.u = ca.SX.sym("u", 4)
        model.disc_dyn_expr = ca.DM(self._a) @ model.x + ca.DM(self._b) @ model.u
        ocp.model = model
        ocp.solver_options.N_horizon = self.steps
        ocp.solver_options.tf = self.steps * dt
        ocp.solver_options.integrator_type = "DISCRETE"
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.qp_solver_cond_N = min(self.steps, 5)
        # The augmented stage Hessian is semidefinite; classic Riccati supports it.
        ocp.solver_options.qp_solver_ric_alg = 0
        ocp.solver_options.qp_solver_cond_ric_alg = 0
        ocp.solver_options.qp_solver_iter_max = 50
        ocp.solver_options.qp_solver_tol_stat = 1e-5
        ocp.solver_options.qp_solver_tol_eq = 1e-7
        ocp.solver_options.qp_solver_tol_ineq = 1e-7
        ocp.solver_options.qp_solver_tol_comp = 1e-5
        ocp.solver_options.qp_solver_warm_start = 1
        ocp.solver_options.nlp_solver_warm_start_first_qp = True
        ocp.solver_options.cost_scaling = np.ones(self.steps + 1)
        ocp.solver_options.print_level = 0
        ocp.cost.cost_type = "LINEAR_LS"
        ocp.cost.cost_type_e = "LINEAR_LS"
        vx, vu = np.zeros((13, 12)), np.zeros((13, 4))
        vx[:3], vu[:3] = self._position, self._b[:3]
        vx[3:6], vu[3:6] = self._velocity, self._b[3:6]
        vu[6:9, :3] = np.eye(3)
        vx[9:12, 9:], vu[9:12, :3] = -np.eye(3), np.eye(3)
        vu[12, 3] = 1.0
        ocp.cost.Vx, ocp.cost.Vu = vx, vu
        ocp.cost.W = np.diag([600, 600, 800, 12, 12, 12, 0.16, 0.16, 0.16, 0.4, 0.4, 0.4, 2e4])
        ocp.cost.yref = np.zeros(13)
        ocp.cost.W_e = np.zeros((0, 0))
        ocp.cost.Vx_e = np.zeros((0, 12))
        ocp.cost.yref_e = np.empty(0)
        ocp.constraints.x0 = np.zeros(12)
        ocp.constraints.idxbu = np.arange(4)
        ocp.constraints.lbu = np.array([-15.4, -15.4, -15.4, 0.0])
        ocp.constraints.ubu = np.array([15.4, 15.4, 15.4, 1e6])
        ocp.constraints.C = self._base_c[0].copy()
        ocp.constraints.D = self._base_d[0].copy()
        ocp.constraints.lg = self._lower[0].copy()
        ocp.constraints.ug = self._upper[0].copy()
        return self._compile_solver(ocp, dt)

    def _compile_solver(self, ocp: AcadosOcp, dt: float) -> AcadosOcpSolver:
        """Cache a generated solver for the tracking or contouring acceleration model."""
        library_suffix = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
        prefix = "" if os.name == "nt" else "lib"
        dependency = Path(ocp.acados_lib_path) / f"{prefix}acados.{library_suffix}"
        dependency_stamp = dependency.stat().st_mtime_ns if dependency.is_file() else None
        signature = hashlib.sha256(
            Path(__file__).read_bytes()
            + getattr(self, "_cache_source", b"")
            + self._a.tobytes()
            + self._b.tobytes()
            + str(
                (
                    self.steps,
                    self.planes,
                    dt,
                    platform.system(),
                    platform.machine(),
                    ca.__version__,
                    ocp.acados_lib_path,
                    dependency_stamp,
                )
            ).encode()
        ).hexdigest()[:16]
        directory = Path(__file__).resolve().parents[2] / "c_generated_code" / f"state_{signature}"
        directory.mkdir(parents=True, exist_ok=True)
        ocp.code_export_directory = str(directory)
        library = directory / f"{prefix}acados_ocp_solver_{ocp.model.name}.{library_suffix}"
        json_file = directory / "ocp.json"
        builder = None
        if os.name == "nt":
            builder = ocp_get_default_cmake_builder()
            builder.generator = "MinGW Makefiles"
            builder.build_dir = "build-mingw"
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

    def __call__(
        self,
        *,
        state: NDArray,
        position: NDArray,
        velocity: NDArray,
        normals: NDArray,
        offsets: NDArray,
        fractions: NDArray,
        previous_acceleration: NDArray,
        lbx: NDArray,
        ubx: NDArray,
        x0: NDArray,
    ) -> dict[str, NDArray]:
        """Update measured state, references and stage halfspaces, then take one RTI step."""
        n = self.steps
        c, d, upper = self._base_c.copy(), self._base_d.copy(), self._upper.copy()
        interpolated = (
            fractions[:, :, None, None] * self._position
            + (1 - fractions[:, :, None, None]) * self._current_position
        )
        c[:, 15:] = -np.einsum("npi,npij->npj", normals, interpolated)
        d[:, 15:, :3] = -np.einsum("npi,ij->npj", normals, self._b[:3, :3]) * fractions[:, :, None]
        upper[:, 15:] = -offsets
        references = np.zeros((n, 13))
        references[:, :3], references[:, 3:6] = position, velocity
        references[0, 9:12] = previous_acceleration - state[9:]
        # 0.5 * 2e4 * (s + 0.0005)^2 = 1e4*s² + 10*s + constant.
        references[:, 12] = -0.0005
        lower_input = np.column_stack((lbx[: 3 * n].reshape(n, 3), np.zeros(n)))
        upper_input = np.column_stack((ubx[: 3 * n].reshape(n, 3), np.full(n, 1e6)))
        warm_u = np.column_stack((x0[: 3 * n].reshape(n, 3), x0[3 * n :]))
        warm_x = np.empty((n + 1, 12))
        warm_x[0] = state
        for stage in range(n):
            warm_x[stage + 1] = self._a @ warm_x[stage] + self._b @ warm_u[stage]
        self._solver.set_flat("x", warm_x.ravel())
        self._solver.set_flat("u", warm_u.ravel())
        self._solver.set(0, "lbx", state)
        self._solver.set(0, "ubx", state)
        for stage in range(n):
            self._solver.cost_set(stage, "yref", references[stage])
            self._solver.constraints_set(stage, "C", c[stage], api="new")
            self._solver.constraints_set(stage, "D", d[stage], api="new")
            self._solver.constraints_set(stage, "lg", self._lower[stage])
            self._solver.constraints_set(stage, "ug", upper[stage])
            self._solver.constraints_set(stage, "lbu", lower_input[stage])
            self._solver.constraints_set(stage, "ubu", upper_input[stage])
        status = self._solver.solve()
        self.solve_time_s = float(self._solver.get_stats("time_tot"))
        control = self._solver.get_flat("u").reshape(n, 4)
        finite = bool(np.isfinite(control).all())
        within_bounds = bool(
            np.all(control >= lower_input - 1e-4) and np.all(control <= upper_input + 1e-4)
        )
        slew = control[:, :3] - np.vstack((state[9:], control[:-1, :3]))
        within_slew = bool(np.all(np.abs(slew) <= self._jerk + 1e-4))
        description = f"acados status {status}"
        if not finite:
            description += " (nonfinite output)"
        elif not within_bounds or not within_slew:
            description += " (invalid input bounds/slew)"
        self._status = {
            "success": status == 0 and finite and within_bounds and within_slew,
            "return_status": description,
        }
        if not self._status["success"]:
            self._solver.reset()
        return {"x": np.r_[control[:, :3].ravel(), control[:, 3]]}

    def stats(self) -> dict:
        """Return the most recent RTI status in the controller's common solver format."""
        return self._status
