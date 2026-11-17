"""Jointly improve gate crossings and point-mass traversal time over a local turn.

Three degree-seven pieces share position, tangent and curvature at two internal
gates. Gate offsets, crossing directions and curvature can move inside a checked
corridor. A bounded sequence of projected-gradient QPs reduces estimated traversal
time. Every accepted curve is densely checked against the current measured map.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import comb
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.state_controller_curve import GateCurveOptimizer
    from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner


@dataclass(frozen=True)
class GatePass:
    """A scheduled gate-plane intersection in the original route's coordinates."""

    gate_id: int
    direction: int
    source: float
    completed: bool = False


@dataclass(frozen=True)
class JointLimits:
    """Point-mass limits shared by trajectory timing and the joint objective."""

    speed: float
    acceleration: float
    turning: float
    gate_speed: float
    unseen_speed: float
    capture_speed: float


def _basis(degree: int, parameter: NDArray) -> NDArray:
    """Return Bernstein basis samples."""
    return np.column_stack(
        [
            comb(degree, i) * parameter**i * (1 - parameter) ** (degree - i)
            for i in range(degree + 1)
        ]
    )


class JointGateOptimizer:
    """Improve one difficult turn while retaining a complete checked fallback route."""

    def __init__(self, planner: LocalTrackPlanner, curve_optimizer: GateCurveOptimizer):
        """Use the existing map, inflation and corridor construction."""
        self.planner, self.curve_optimizer = planner, curve_optimizer
        self.last_report: dict = {"status": "not_run", "accepted": False}
        self._solvers: dict[tuple[int, bytes], ca.Function] = {}
        self._last_qp_report: dict = {}
        self.accepted_count = 0
        self.attempt_count = 0

    @staticmethod
    def speed_profile(
        positions: NDArray,
        curvature: tuple[float, NDArray],
        caps: NDArray,
        acceleration: float,
        start_speed: float,
        end_speed: float,
    ) -> tuple[NDArray, NDArray, float]:
        """Evaluate the same curvature and forward/backward acceleration timing law."""
        ds = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        speed = np.minimum(caps, np.sqrt(curvature[0] / np.maximum(curvature[1], 1e-9)))
        speed[-1] = min(speed[-1], end_speed)
        for i in range(len(speed) - 2, -1, -1):
            speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * acceleration * ds[i]))
        speed[0] = min(speed[0], max(0.0, start_speed))
        for i in range(1, len(speed)):
            speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * acceleration * ds[i - 1]))
        duration = float(np.sum(2 * ds / np.maximum(speed[:-1] + speed[1:], 1e-3)))
        return speed, np.r_[0.0, np.cumsum(ds)], duration

    def _caps(
        self,
        source: NDArray,
        passes: list[GatePass],
        windows: list[tuple[float, float]],
        limits: JointLimits,
    ) -> NDArray:
        caps = np.full(len(source), limits.speed)
        for i, (gate, (entry, exit_)) in enumerate(zip(passes, windows, strict=True)):
            limit = (
                limits.gate_speed
                if self.planner.gates_visited[gate.gate_id]
                else limits.unseen_speed
            )
            if i == 0:
                limit = min(limit, limits.capture_speed)
            mask = (source >= entry) & (source <= exit_)
            caps[mask] = np.minimum(caps[mask], limit)
        return caps

    def _window(
        self, source: NDArray, passes: list[GatePass]
    ) -> tuple[NDArray, list[GatePass]] | None:
        # Include the measured start and final runout as possible fixed boundaries.
        active = [
            p for p in passes if not p.completed and source[0] + 1e-6 < p.source < source[-1] - 1e-6
        ]
        if len(active) < 2:
            return None
        scores = []
        for first, second in zip(active[:-1], active[1:], strict=True):
            normal = self.planner.rotations[first.gate_id, :, 0] * first.direction
            following = self.planner.rotations[second.gate_id, :, 0] * second.direction
            delta = self.planner.gates[second.gate_id] - self.planner.gates[first.gate_id]
            delta /= max(np.linalg.norm(delta), 1e-9)
            scores.append(2 * max(0.0, -normal @ delta) + 0.5 * max(0.0, -normal @ following))
        j = int(np.argmax(scores))
        if scores[j] < 0.25 or not self.planner.gates_visited[active[j].gate_id]:
            return None
        boundaries = np.array(
            [
                active[j - 1].source if j else source[0],
                active[j].source,
                active[j + 1].source,
                active[j + 2].source if j + 2 < len(active) else source[-1],
            ]
        )
        if np.min(np.diff(boundaries)) < 0.15:
            return None
        return boundaries, active[j : j + 2]

    def improve(
        self,
        positions: NDArray,
        tangents: NDArray,
        curvatures: NDArray,
        source: NDArray,
        sharp: NDArray,
        passes: list[GatePass],
        windows: list[tuple[float, float]],
        initial_velocity: NDArray,
        limits: JointLimits,
    ) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray] | None:
        """Return a complete improved trajectory, or leave the existing route untouched."""
        started = time.perf_counter()
        self.last_report = {"status": "no_observed_turn", "accepted": False}
        if (
            len(source) < 2
            or np.any(np.diff(source) <= 0)
            or not all(
                np.isfinite(x).all()
                for x in (positions, tangents, curvatures, source, initial_velocity)
            )
        ):
            self.last_report["status"] = "invalid_input"
            return None
        selected = self._window(source, passes)
        if selected is None:
            return None
        boundaries, internal = selected
        self.attempt_count += 1
        report = self.last_report = {
            "status": "fitting",
            "accepted": False,
            "gates": [p.gate_id for p in internal],
            "iterations": 0,
        }
        caps = self._caps(source, passes, windows, limits)
        caps[sharp] = 0.0
        speed, _, old_time = self.speed_profile(
            positions,
            (limits.turning, np.linalg.norm(curvatures, axis=1)),
            caps,
            limits.acceleration,
            initial_velocity @ tangents[0],
            0.0,
        )
        endpoints = np.array(
            [[np.interp(s, source, positions[:, k]) for k in range(3)] for s in boundaries]
        )
        for i, gate in enumerate(internal):
            endpoints[i + 1] = self.planner.gates[gate.gate_id]
        endpoint_tangents = np.array(
            [
                [np.interp(s, source, tangents[:, k]) for k in range(3)]
                for s in (boundaries[0], boundaries[-1])
            ]
        )
        endpoint_tangents /= np.maximum(np.linalg.norm(endpoint_tangents, axis=1)[:, None], 1e-9)
        if boundaries[0] <= source[0] + 1e-8 and np.linalg.norm(initial_velocity) > 0.4:
            endpoint_tangents[0] = initial_velocity / np.linalg.norm(initial_velocity)
        phase = np.clip(np.diff(boundaries) / 2.5, 0.4, 2.0)
        fixed, mapping, scale, lower, upper, direction_matrix, direction_lower = self._controls(
            endpoints, endpoint_tangents, internal, phase
        )
        grids = [np.linspace(0, 1, 25) for _ in range(3)]
        warm = np.zeros(36)
        for leg in range(3):
            for free, fraction in enumerate((1 / 3, 2 / 3)):
                point = np.array(
                    [
                        np.interp(
                            boundaries[leg] + fraction * np.diff(boundaries)[leg],
                            source,
                            positions[:, k],
                        )
                        for k in range(3)
                    ]
                )
                warm[16 + 6 * leg + 3 * free : 19 + 6 * leg + 3 * free] = (
                    point / scale[16 + 6 * leg : 19 + 6 * leg]
                )
        warm[-2:] = 1.0 / scale[-2:]
        for k, gate in enumerate(internal):
            warm[8 * k + 2 : 8 * k + 5] = (
                self.planner.rotations[gate.gate_id, :, 0]
                * gate.direction
                / scale[8 * k + 2 : 8 * k + 5]
            )
        dense = [
            np.linspace(0, 1, max(24, int(np.ceil(length / 0.012))) + 1)
            for length in np.diff(boundaries)
        ]
        dense_samples = self._samples(fixed, mapping, phase, boundaries, dense)
        fitted = None
        for _ in range(3):
            samples = self._samples(fixed, mapping, phase, boundaries, grids)
            free, design, _, _, jerk, jerk_design, coordinates = samples
            reference = np.column_stack(
                [np.interp(coordinates, source, positions[:, k]) for k in range(3)]
            )
            normal, offset = self.curve_optimizer._corridor(reference)
            # A bounded tube makes distant object planes redundant. Dense validation
            # still checks all objects and openings before accepting any candidate.
            nearby = np.einsum("oki,ki->ok", normal, reference) - offset < 0.65
            matrix = np.einsum("oki,kiv->okv", normal, design)[nearby]
            bound = (offset - np.einsum("oki,ki->ok", normal, free))[nearby]
            tube = design.reshape(-1, 36)
            matrix = np.vstack((matrix, tube, -tube))
            bound = np.r_[
                bound, (reference - free - 0.35).ravel(), (-reference + free - 0.35).ravel()
            ]
            matrix = np.vstack((matrix, direction_matrix))
            bound = np.r_[bound, direction_lower]
            d, j = design.reshape(-1, 36), jerk_design.reshape(-1, 36)
            h = 2 * (d.T @ d + 1e-4 * j.T @ j + 1e-5 * np.eye(36))
            g = 2 * (d.T @ (free - reference).ravel() + 1e-4 * j.T @ jerk.ravel())
            fitted = self._qp(h, g, matrix, bound, lower, upper, warm)
            report["fit_qp"] = dict(self._last_qp_report)
            if fitted is None:
                break
            curve = self._evaluate(dense_samples, fitted)
            invalid = np.flatnonzero(~self.planner.clear_segments(curve[0][:-1], curve[0][1:]))
            if not len(invalid):
                break
            for coordinate in np.r_[
                curve[3][invalid],
                curve[3][invalid + 1],
                0.5 * (curve[3][invalid] + curve[3][invalid + 1]),
            ]:
                leg = min(2, max(0, np.searchsorted(boundaries, coordinate, side="right") - 1))
                parameter = (coordinate - boundaries[leg]) / np.diff(boundaries)[leg]
                grids[leg] = np.unique(np.r_[grids[leg], np.clip(parameter, 0, 1)])
            warm = fitted
        if fitted is None or not self._valid(self._evaluate(dense_samples, fitted), passes):
            report["status"] = "no_feasible_joint_curve"
            report["elapsed_ms"] = 1000 * (time.perf_counter() - started)
            return None
        start_speed, end_speed = np.interp(boundaries[[0, -1]], source, speed)
        objective_samples = self._samples(
            fixed, mapping, phase, boundaries, [np.linspace(0, 1, 25)] * 3
        )
        objective = self._objective(
            objective_samples,
            self._caps(objective_samples[-1], passes, windows, limits),
            limits,
            start_speed,
            end_speed,
        )
        value, gradient = objective(fitted)
        value, gradient = float(value), np.asarray(gradient).ravel()
        report["local_time_initial_s"] = value
        report["accepted_steps"] = 0
        hessian = 0.1 * np.eye(36)
        best = fitted
        for iteration in range(6):
            report["iterations"] = iteration + 1
            if not np.isfinite(gradient).all():
                break
            proposal = self._qp(
                hessian,
                gradient - hessian @ best,
                matrix,
                bound,
                np.maximum(lower, best - 0.5),
                np.minimum(upper, best + 0.5),
                best,
            )
            if proposal is None or np.linalg.norm(proposal - best) < 1e-5:
                break
            accepted = False
            for fraction in (1.0, 0.5, 0.25, 0.125):
                candidate = best + fraction * (proposal - best)
                new_value, new_gradient = objective(candidate)
                if float(new_value) < value - 1e-5 and self._valid(
                    self._evaluate(dense_samples, candidate), passes
                ):
                    delta, change = candidate - best, np.asarray(new_gradient).ravel() - gradient
                    product = float(delta @ change)
                    if product > 1e-8:
                        hd = hessian @ delta
                        hessian += np.outer(change, change) / product - np.outer(hd, hd) / max(
                            delta @ hd, 1e-9
                        )
                        eigenvalues, vectors = np.linalg.eigh(hessian)
                        hessian = (vectors * np.clip(eigenvalues, 1e-3, 1e3)) @ vectors.T
                    best, value, gradient = (
                        candidate,
                        float(new_value),
                        np.asarray(new_gradient).ravel(),
                    )
                    accepted = True
                    report["accepted_steps"] += 1
                    break
            if not accepted:
                break
        report["local_time_final_s"] = value
        candidate = self._evaluate(dense_samples, best)
        before, after = source < boundaries[0] - 1e-8, source > boundaries[-1] + 1e-8
        merged = tuple(
            np.concatenate((old[before], new, old[after]))
            for old, new in zip((positions, tangents, curvatures, source), candidate, strict=True)
        )
        new_sharp = np.array(
            [
                np.argmin(abs(merged[3] - source[i]))
                for i in sharp
                if source[i] < boundaries[0] or source[i] > boundaries[-1]
            ],
            dtype=int,
        )
        new_caps = self._caps(merged[3], passes, windows, limits)
        new_caps[new_sharp] = 0.0
        _, _, new_time = self.speed_profile(
            merged[0],
            (limits.turning, np.linalg.norm(merged[2], axis=1)),
            new_caps,
            limits.acceleration,
            initial_velocity @ merged[1][0],
            0.0,
        )
        report.update(
            time_before_s=old_time,
            time_after_s=new_time,
            elapsed_ms=1000 * (time.perf_counter() - started),
        )
        if new_time + 0.02 >= old_time:
            report["status"] = "no_time_improvement"
            return None
        report.update(status="accepted", accepted=True)
        self.accepted_count += 1
        return (*merged, new_sharp)

    def _controls(
        self, points: NDArray, tangents: NDArray, gates: list[GatePass], phase: NDArray
    ) -> tuple:
        fixed = np.zeros((3, 8, 3))
        mapping = np.zeros((3, 8, 3, 36))
        p, v, a = np.zeros((4, 3, 36)), np.zeros((4, 3, 36)), np.zeros((4, 3, 36))
        v[0, :, 34], v[-1, :, 35] = tangents
        scale = np.r_[np.tile([0.04, 0.04, 0.7, 0.7, 0.7, 2, 2, 2], 2), np.full(18, 0.25), 0.7, 0.7]
        lower, upper = np.full(36, -np.inf), np.full(36, np.inf)
        directions, offsets = [], []
        for i, gate in enumerate(gates):
            rotation = self.planner.rotations[gate.gate_id]
            forward = rotation[:, 0] * gate.direction
            p[i + 1, :, 8 * i : 8 * i + 2] = rotation[:, 1:]
            v[i + 1, :, 8 * i + 2 : 8 * i + 5] = np.eye(3)
            a[i + 1, :, 8 * i + 5 : 8 * i + 8] = np.eye(3)
            observed = self.planner.gates_visited[gate.gate_id]
            lower[8 * i : 8 * i + 2], upper[8 * i : 8 * i + 2] = (
                (-0.04, 0.04) if observed else (0, 0)
            )
            lower[8 * i + 5 : 8 * i + 8], upper[8 * i + 5 : 8 * i + 8] = (
                (-5, 5) if observed else (0, 0)
            )
            normal = np.zeros(36)
            normal[8 * i + 2 : 8 * i + 5] = forward
            directions.extend((normal, -normal))
            offsets.extend((0.2, -2.5))
            # An inscribed octagonal cone bounds the total crossing angle by 20°.
            width = np.tan(np.deg2rad(20)) * np.cos(np.pi / 8) if observed else 0.0
            for angle in np.arange(8) * np.pi / 4:
                side = np.zeros(36)
                side[8 * i + 2 : 8 * i + 5] = rotation[:, 1] * np.cos(angle) + rotation[
                    :, 2
                ] * np.sin(angle)
                directions.append(width * normal - side)
                offsets.append(0.0)
        lower[-2:], upper[-2:] = 0.2, 2.5
        for i, duration in enumerate(phase):
            fixed[i, :3], fixed[i, 5:] = points[i], points[i + 1]
            mapping[i, 0], mapping[i, 7] = p[i], p[i + 1]
            mapping[i, 1] = p[i] + duration / 7 * v[i]
            mapping[i, 2] = p[i] + 2 * duration / 7 * v[i] + duration**2 / 42 * a[i]
            mapping[i, 5] = p[i + 1] - 2 * duration / 7 * v[i + 1] + duration**2 / 42 * a[i + 1]
            mapping[i, 6] = p[i + 1] - duration / 7 * v[i + 1]
            mapping[i, 3, :, 16 + 6 * i : 19 + 6 * i] = np.eye(3)
            mapping[i, 4, :, 19 + 6 * i : 22 + 6 * i] = np.eye(3)
        return (
            fixed,
            mapping * scale,
            scale,
            lower / scale,
            upper / scale,
            np.asarray(directions) * scale,
            np.asarray(offsets),
        )

    @staticmethod
    def _samples(
        fixed: NDArray, mapping: NDArray, phase: NDArray, source: NDArray, grids: list
    ) -> tuple:
        fields = [[] for _ in range(7)]
        for i, grid in enumerate(grids):
            keep = slice(None) if i == 0 else slice(1, None)
            bases = (
                _basis(7, grid),
                7 * _basis(6, grid) / phase[i],
                42 * _basis(5, grid) / phase[i] ** 2,
                210 * _basis(4, grid) / phase[i] ** 3,
            )
            for order, slots in ((0, (0, 1)), (3, (4, 5))):
                cf, cm = np.diff(fixed[i], n=order, axis=0), np.diff(mapping[i], n=order, axis=0)
                fields[slots[0]].extend((bases[order] @ cf)[keep])
                fields[slots[1]].extend(np.einsum("ki,ijv->kjv", bases[order], cm)[keep])
            # Store first and second derivative maps together; their endpoint values
            # are shared by construction even when neighbouring phase lengths differ.
            derivatives = []
            for order in (1, 2):
                derivatives.append(
                    (
                        bases[order] @ np.diff(fixed[i], n=order, axis=0),
                        np.einsum(
                            "ki,ijv->kjv", bases[order], np.diff(mapping[i], n=order, axis=0)
                        ),
                    )
                )
            fields[2].extend(np.stack((derivatives[0][0], derivatives[1][0]), axis=1)[keep])
            fields[3].extend(np.stack((derivatives[0][1], derivatives[1][1]), axis=1)[keep])
            fields[6].extend((source[i] + grid * (source[i + 1] - source[i]))[keep])
        return tuple(np.asarray(field) for field in fields)

    @staticmethod
    def _evaluate(samples: tuple, vector: NDArray) -> tuple:
        free, mapping, derivatives, derivative_map, _, _, source = samples
        positions = free + np.einsum("kiv,v->ki", mapping, vector)
        both = derivatives + np.einsum("koiv,v->koi", derivative_map, vector)
        first, second = both[:, 0], both[:, 1]
        norm = np.linalg.norm(first, axis=1)
        unit = first / np.maximum(norm[:, None], 1e-9)
        curvature = (second - unit * np.sum(unit * second, axis=1)[:, None]) / np.maximum(
            norm[:, None] ** 2, 1e-9
        )
        return positions, unit, curvature, source

    def _valid(self, curve: tuple, passes: list[GatePass]) -> bool:
        points, tangents, curvature, source = curve
        if not all(np.isfinite(x).all() for x in curve) or np.any(
            np.linalg.norm(tangents, axis=1) < 0.9
        ):
            return False
        if not self.planner.clear_segments(points[:-1], points[1:]).all():
            return False
        events = []
        for gate_id, (gate, rotation) in enumerate(
            zip(self.planner.gates, self.planner.rotations, strict=True)
        ):
            local = (points - gate) @ rotation
            axial = local[:, 0].copy()
            axial[np.abs(axial) < 1e-8] = 0
            # An interior contact with an opening must belong to a scheduled pass.
            contacts = np.flatnonzero((axial == 0) & (np.max(abs(local[:, 1:]), axis=1) < 0.48))
            for index in contacts:
                if index in (0, len(points) - 1):
                    if not any(
                        p.gate_id == gate_id
                        and abs(p.source - source[index]) < 0.03
                        and p.direction * (tangents[index] @ rotation[:, 0]) > 0
                        for p in passes
                    ):
                        return False
                    continue
                if not any(
                    not p.completed
                    and p.gate_id == gate_id
                    and abs(p.source - source[index]) < 0.03
                    for p in passes
                ):
                    return False
            nonzero = np.flatnonzero(axial)
            for first, last in zip(nonzero[:-1], nonzero[1:], strict=True):
                if axial[first] * axial[last] >= 0:
                    continue
                fraction = -axial[first] / (axial[last] - axial[first])
                intersection = local[first] + fraction * (local[last] - local[first])
                coordinate = source[first] + fraction * (source[last] - source[first])
                if np.max(abs(intersection[1:])) < 0.48:
                    events.append((coordinate, gate_id, int(np.sign(axial[last] - axial[first]))))
        expected = [
            p for p in passes if not p.completed and source[0] + 1e-6 < p.source < source[-1] - 1e-6
        ]
        if len(events) != len(expected):
            return False
        for event, gate in zip(sorted(events), expected, strict=True):
            if event[1:] != (gate.gate_id, gate.direction) or abs(event[0] - gate.source) > 0.03:
                return False
        return True

    def _qp(
        self,
        h: NDArray,
        g: NDArray,
        a: NDArray,
        bound: NDArray,
        lower: NDArray,
        upper: NDArray,
        warm: NDArray,
    ) -> NDArray | None:
        rows = len(bound)
        pattern = a != 0
        key = (rows, np.packbits(pattern).tobytes())
        if key not in self._solvers:
            if len(self._solvers) >= 8:
                del self._solvers[next(iter(self._solvers))]
            row, column = np.nonzero(pattern)
            self._solvers[key] = ca.conic(
                "joint_curve",
                "osqp",
                {
                    "h": ca.Sparsity.dense(36, 36),
                    "a": ca.Sparsity.triplet(rows, 36, row.tolist(), column.tolist()),
                },
                {
                    "error_on_fail": False,
                    "osqp": {"verbose": False, "eps_abs": 1e-5, "eps_rel": 1e-5, "max_iter": 1600},
                },
            )
        solver = self._solvers[key]
        try:
            result = solver(
                h=h, g=g, a=a, lba=bound, uba=np.full(rows, np.inf), lbx=lower, ubx=upper, x0=warm
            )
        except RuntimeError:
            self._last_qp_report = {"status": "solver_error"}
            return None
        vector = np.asarray(result["x"]).ravel()
        if vector.shape != (36,) or not np.isfinite(vector).all():
            self._last_qp_report = {"status": "invalid_result"}
            return None
        self._last_qp_report = {
            "status": str(solver.stats()["return_status"]),
            "linear_violation": float(np.max(bound - a @ vector)),
            "bound_violation": float(max(np.max(lower - vector), np.max(vector - upper))),
        }
        # An unfinished optimization step is useful only with an explicit feasibility
        # certificate. Geometry and traversal time are checked independently afterwards.
        if (
            np.max(bound - a @ vector) > 1e-4
            or np.max(lower - vector) > 1e-4
            or np.max(vector - upper) > 1e-4
        ):
            return None
        return vector

    @staticmethod
    def _objective(
        samples: tuple, caps: NDArray, limits: JointLimits, start_speed: float, end_speed: float
    ) -> ca.Function:
        free, mapping, derivatives, derivative_map, _, _, _ = samples
        z = ca.MX.sym("z", 36)
        positions = ca.reshape(ca.DM(mapping.reshape(-1, 36)) @ z + free.ravel(), 3, len(free)).T
        first = ca.reshape(
            ca.DM(derivative_map[:, 0].reshape(-1, 36)) @ z + derivatives[:, 0].ravel(),
            3,
            len(free),
        ).T
        second = ca.reshape(
            ca.DM(derivative_map[:, 1].reshape(-1, 36)) @ z + derivatives[:, 1].ravel(),
            3,
            len(free),
        ).T
        norm2 = ca.sum2(first * first) + 1e-10
        unit = first / ca.repmat(ca.sqrt(norm2), 1, 3)
        curvature = (second - unit * ca.repmat(ca.sum2(unit * second), 1, 3)) / ca.repmat(
            norm2, 1, 3
        )
        magnitude = ca.sqrt(ca.sum2(curvature * curvature) + 1e-8)
        delta = positions[1:] - positions[:-1]
        ds = ca.sqrt(ca.sum2(delta * delta) + 1e-12)
        speed = [ca.fmin(caps[i], ca.sqrt(limits.turning / magnitude[i])) for i in range(len(free))]
        speed[-1] = ca.fmin(speed[-1], end_speed)
        for i in range(len(speed) - 2, -1, -1):
            speed[i] = ca.fmin(
                speed[i], ca.sqrt(speed[i + 1] ** 2 + 2 * limits.acceleration * ds[i])
            )
        speed[0] = ca.fmin(speed[0], start_speed)
        for i in range(1, len(speed)):
            speed[i] = ca.fmin(
                speed[i], ca.sqrt(speed[i - 1] ** 2 + 2 * limits.acceleration * ds[i - 1])
            )
        duration = sum(
            2 * ds[i] / ca.fmax(speed[i] + speed[i + 1], 1e-3) for i in range(len(speed) - 1)
        )
        return ca.Function("joint_time", [z], [duration, ca.gradient(duration, z)], {"cse": True})
