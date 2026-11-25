"""Fit smooth, checked gate-to-gate curves inside a visibility route's corridor.

A degree-seven Bezier curve has eight free variables when endpoint positions,
tangents and zero endpoint curvature are prescribed. A small QP fits the route
while penalizing jerk. Dense segment checks, rather than QP collocation alone,
decide whether the result can replace the original route.
"""

from __future__ import annotations

from math import comb
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner


def _evaluate(controls: NDArray, parameter: NDArray) -> NDArray:
    """Evaluate a Bezier control polygon, including derivative polygons."""
    degree = len(controls) - 1
    basis = np.column_stack(
        [
            comb(degree, i) * parameter**i * (1 - parameter) ** (degree - i)
            for i in range(degree + 1)
        ]
    )
    return basis @ controls


class GateCurveOptimizer:
    """Replace short corner blends with a continuous curve through an entire leg."""

    def __init__(self, planner: LocalTrackPlanner):
        """Share the controller's measured map and retain bounded solver/curve caches."""
        self.planner = planner
        self._solvers: dict[int, ca.Function] = {}
        self._cache: dict[bytes, tuple[NDArray, NDArray, NDArray]] = {}

    def _clear_openings(self, curve: NDArray) -> bool:
        """Forbid intermediate opening crossings, including a return through the exit gate."""
        for gate, rotation in zip(self.planner.gates, self.planner.rotations, strict=True):
            local = (curve - gate) @ rotation
            for i in np.flatnonzero(local[:-1, 0] * local[1:, 0] < 0):
                fraction = -local[i, 0] / (local[i + 1, 0] - local[i, 0])
                crossing = local[i] + fraction * (local[i + 1] - local[i])
                # Endpoint gate centres are the only scheduled crossings in this leg.
                parameter = (i + fraction) / (len(curve) - 1)
                if 1e-6 < parameter < 1 - 1e-6 and np.max(np.abs(crossing[1:])) < 0.48:
                    return False
            # Also reject a vertex exactly on an unscheduled opening's plane.
            interior = local[1:-1]
            if np.any(
                (np.abs(interior[:, 0]) < 1e-9) & (np.max(np.abs(interior[:, 1:]), axis=1) < 0.48)
            ):
                return False
        return True

    def _corridor(self, reference: NDArray) -> tuple[NDArray, NDArray]:
        """Choose outward separating planes on the original route's side of each object."""
        normals, offsets = [], []
        for pole, radius in zip(self.planner.obstacles, self.planner.pole_radii, strict=True):
            delta = reference[:, :2] - pole[:2]
            radial = delta / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-9)
            normal = np.column_stack((radial, np.zeros(len(reference))))
            normals.append(normal)
            offsets.append(normal @ pole + radius + 0.006 + self.planner.tracking_reserve)
        for centre, rotation, size in zip(
            self.planner.box_centres,
            self.planner.box_rotations,
            self.planner.box_sizes,
            strict=True,
        ):
            local = (reference - centre) @ rotation
            half = size + 0.126
            axis = (np.abs(local) - half).argmax(axis=1)
            sign = np.where(local[np.arange(len(reference)), axis] >= 0, 1, -1)
            normal = rotation[:, axis].T * sign[:, None]
            normals.append(normal)
            offsets.append(normal @ centre + half[axis])
        # Close every finite opening between the two scheduled endpoints. The QP
        # may go around these rectangles but cannot take a shortcut through one.
        for gate, rotation in zip(self.planner.gates, self.planner.rotations, strict=True):
            local = (reference - gate) @ rotation
            half = np.array([0.0, 0.486, 0.486])
            axis = (np.abs(local) - half).argmax(axis=1)
            sign = np.where(local[np.arange(len(reference)), axis] >= 0, 1, -1)
            normal = rotation[:, axis].T * sign[:, None]
            normals.append(normal)
            offsets.append(normal @ gate + half[axis])
        for axis in range(3):
            normal = np.tile(np.eye(3)[axis], (len(reference), 1))
            normals.extend((normal, -normal))
            offsets.extend(
                (
                    np.full(len(reference), self.planner.lower[axis]),
                    np.full(len(reference), -self.planner.upper[axis]),
                )
            )
        return np.asarray(normals), np.asarray(offsets)

    def optimize(
        self, points: NDArray, start_direction: NDArray, end_direction: NDArray
    ) -> tuple[NDArray, NDArray, NDArray] | None:
        """Return sampled position/tangent/curvature, or keep the existing route on failure."""
        if not all(np.isfinite(x).all() for x in (points, start_direction, end_direction)):
            return None
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        total = lengths.sum()
        if total < 0.35 or np.any(lengths < 1e-9):
            return None
        key = np.r_[points.ravel(), start_direction, end_direction].tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            curve = cached[0]
            # Recheck the current map, including openings, on every reuse.
            if self.planner.clear_segments(curve[:-1], curve[1:]).all() and self._clear_openings(
                curve
            ):
                return cached
            del self._cache[key]
        parameter = np.linspace(0, 1, 65)
        dense = np.linspace(0, 1, max(40, int(2 * total / 0.015)))
        guess = None
        for _ in range(4):
            result = self._fit(points, lengths, start_direction, end_direction, parameter, guess)
            if result is None:
                return None
            controls, guess = result
            curve = _evaluate(controls, dense)
            invalid = np.flatnonzero(~self.planner.clear_segments(curve[:-1], curve[1:]))
            if len(invalid):
                # A fitted curve can cut a box corner between collocation points.
                parameter = np.unique(
                    np.r_[
                        parameter,
                        dense[invalid],
                        dense[invalid + 1],
                        0.5 * (dense[invalid] + dense[invalid + 1]),
                    ]
                )
                if len(parameter) > 256:
                    return None
                continue
            if not self._clear_openings(curve):
                return None
            first = _evaluate(7 * np.diff(controls, axis=0), dense)
            second = _evaluate(42 * np.diff(controls, n=2, axis=0), dense)
            norm = np.linalg.norm(first, axis=1)
            if np.min(norm) < 1e-6:
                return None
            unit = first / norm[:, None]
            curvature = (second - unit * np.sum(unit * second, axis=1)[:, None]) / norm[
                :, None
            ] ** 2
            if not np.isfinite(curvature).all():
                return None
            if len(self._cache) >= 128:
                del self._cache[next(iter(self._cache))]
            self._cache[key] = (curve, unit, curvature)
            return self._cache[key]
        return None

    def _fit(
        self,
        points: NDArray,
        lengths: NDArray,
        start_direction: NDArray,
        end_direction: NDArray,
        parameter: NDArray,
        guess: NDArray | None,
    ) -> tuple[NDArray, NDArray] | None:
        """Solve one corridor QP with fixed endpoint positions, tangents and curvature."""
        total = lengths.sum()
        reference = np.column_stack(
            [
                np.interp(parameter * total, np.r_[0, np.cumsum(lengths)], points[:, axis])
                for axis in range(3)
            ]
        )
        fixed = np.zeros((8, 3))
        fixed[:3], fixed[5:] = points[0], points[-1]
        mapping = np.zeros((8, 3, 8))
        mapping[1, :, 0], mapping[2, :, 0] = start_direction, 2 * start_direction
        mapping[5, :, 1], mapping[6, :, 1] = -2 * end_direction, -end_direction
        mapping[3, :, 2:5], mapping[4, :, 5:8] = np.eye(3), np.eye(3)
        basis = _evaluate(np.eye(8), parameter)
        free = basis @ fixed
        design = np.einsum("ki,ijv->kjv", basis, mapping)
        jerk_basis = _evaluate(np.eye(5), parameter)
        jerk_free = 210 * jerk_basis @ np.diff(fixed, n=3, axis=0)
        jerk_design = 210 * np.einsum("ki,ijv->kjv", jerk_basis, np.diff(mapping, n=3, axis=0))
        position_matrix, jerk_matrix = design.reshape(-1, 8), jerk_design.reshape(-1, 8)
        hessian = 2 * (
            position_matrix.T @ position_matrix
            + 1e-4 * jerk_matrix.T @ jerk_matrix
            + 1e-7 * np.eye(8)
        )
        gradient = 2 * (
            position_matrix.T @ (free - reference).ravel()
            + 1e-4 * jerk_matrix.T @ jerk_free.ravel()
        )
        normals, offsets = self._corridor(reference)
        matrix = np.einsum("oki,kiv->okv", normals, design).reshape(-1, 8)
        lower = (offsets - np.einsum("oki,ki->ok", normals, free)).ravel()
        rows = len(lower)
        if rows not in self._solvers:
            if len(self._solvers) >= 16:
                del self._solvers[next(iter(self._solvers))]
            self._solvers[rows] = ca.conic(
                "gate_curve",
                "osqp",
                {"h": ca.Sparsity.dense(8, 8), "a": ca.Sparsity.dense(rows, 8)},
                {
                    "error_on_fail": False,
                    "osqp": {"verbose": False, "eps_abs": 1e-5, "eps_rel": 1e-5, "max_iter": 2000},
                },
            )
        solver = self._solvers[rows]
        bound = min(0.45, total / 3)
        if guess is None:
            guess = np.r_[
                min(0.1, bound),
                min(0.1, bound),
                reference[len(reference) // 3],
                reference[2 * len(reference) // 3],
            ]
        try:
            solution = solver(
                h=hessian,
                g=gradient,
                a=matrix,
                lba=lower,
                uba=np.full(rows, np.inf),
                lbx=np.r_[0.025, 0.025, np.full(6, -5.0)],
                ubx=np.r_[bound, bound, np.full(6, 5.0)],
                x0=guess,
            )
        except RuntimeError:
            return None
        x = np.asarray(solution["x"]).ravel()
        if not solver.stats()["success"] or not np.isfinite(x).all():
            return None
        return fixed + np.einsum("ijv,v->ij", mapping, x), x
