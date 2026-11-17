"""Smooth geometric routes and time them with a translational point-mass model.

Quintic Bezier blends replace waypoint corners only when the sampled blend is clear.
The time law uses ``p_dot = v`` and ``v_dot = a``: curvature limits turning speed,
and forward/backward passes enforce longitudinal acceleration and terminal braking.
The tracking MPC separately accounts for the inner controller's acceleration lag.
"""

from __future__ import annotations

from math import comb
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from lsy_drone_racing.control.state_controller_curve import GateCurveOptimizer
    from lsy_drone_racing.control.state_controller_joint import GatePass, JointGateOptimizer


def _bezier(controls: NDArray, parameter: NDArray) -> NDArray:
    """Evaluate a Bezier curve, or one of its derivative control polygons."""
    degree = len(controls) - 1
    basis = np.array(
        [
            comb(degree, index) * parameter**index * (1 - parameter) ** (degree - index)
            for index in range(degree + 1)
        ]
    ).T
    return basis @ controls


class PointMassTrajectory:
    """Build a checked spatial curve and an acceleration-limited speed envelope."""

    def __init__(
        self,
        points: NDArray,
        is_clear: Callable[[NDArray, NDArray], NDArray],
        gate_windows: list[tuple[float, float]],
        gate_centres: NDArray,
        gates_visited: NDArray,
        initial_velocity: NDArray,
        max_speed: float = 6.5,
        max_acceleration: float = 7.0,
        turning_acceleration: float = 12.0,
        gate_speed: float = 3.0,
        unseen_gate_speed: float = 2.2,
        curve_cache: dict[bytes, tuple] | None = None,
        geometry_signature: Callable[[NDArray], bytes] | None = None,
        curve_optimizer: GateCurveOptimizer | None = None,
        capture_speed: float | None = None,
        joint_optimizer: JointGateOptimizer | None = None,
        gate_passes: list[GatePass] | None = None,
    ):
        """Preserve gate centres, round free corners, and compute the point-mass time law."""
        points = np.asarray(points, dtype=float)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        source = np.r_[0.0, np.cumsum(lengths)]
        # Protect the gate centre from corner blending, including very short exits.
        anchors = list(zip(source, points, strict=True))
        for gate in gate_centres:
            for index, (start, end) in enumerate(zip(points[:-1], points[1:], strict=True)):
                delta = end - start
                fraction = np.dot(gate - start, delta) / max(np.dot(delta, delta), 1e-12)
                if 1e-6 < fraction < 1 - 1e-6:
                    if np.linalg.norm(start + fraction * delta - gate) < 1e-4:
                        anchors.append((source[index] + fraction * lengths[index], gate))
        anchors.sort(key=lambda item: item[0])
        source = np.array([item[0] for item in anchors])
        points = np.array([item[1] for item in anchors])
        keep = np.r_[True, np.diff(source) > 1e-8]
        source, points = source[keep], points[keep]
        if len(points) < 2:
            raise ValueError("A trajectory needs at least two distinct route points")
        self._capture_speed = gate_speed if capture_speed is None else capture_speed
        self._curve_cache = curve_cache
        self._geometry_signature = geometry_signature
        self._round_route(points, source, is_clear)
        if curve_optimizer is not None:
            self._replace_legs(
                points,
                source,
                gate_centres,
                gates_visited,
                initial_velocity,
                gate_windows,
                curve_optimizer,
                max_speed,
                max_acceleration,
                turning_acceleration,
                gate_speed,
                unseen_gate_speed,
            )
        self.joint_report = {"status": "disabled", "accepted": False}
        if joint_optimizer is not None and gate_passes:
            from lsy_drone_racing.control.state_controller_joint import JointLimits

            proposal = joint_optimizer.improve(
                self.positions,
                self.tangents,
                self.curvatures,
                self.source_distance,
                self.sharp_indices,
                gate_passes,
                gate_windows,
                initial_velocity,
                JointLimits(
                    max_speed,
                    max_acceleration,
                    turning_acceleration,
                    gate_speed,
                    unseen_gate_speed,
                    self._capture_speed,
                ),
            )
            self.joint_report = dict(joint_optimizer.last_report)
            if proposal is not None:
                (
                    self.positions,
                    self.tangents,
                    self.curvatures,
                    self.source_distance,
                    self.sharp_indices,
                ) = proposal
        self.distance = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(self.positions, axis=0), axis=1))
        ]
        self.gate_windows = np.array(
            [
                [
                    np.interp(entry, self.source_distance, self.distance),
                    np.interp(exit_, self.source_distance, self.distance),
                ]
                for entry, exit_ in gate_windows
            ]
        )
        self.max_acceleration = max_acceleration
        self._speed_envelope(
            max_speed,
            turning_acceleration,
            gate_speed,
            unseen_gate_speed,
            gates_visited,
            initial_velocity,
        )
        self.progress = 0.0

    def _replace_legs(
        self,
        points: NDArray,
        source: NDArray,
        centres: NDArray,
        visited: NDArray,
        initial_velocity: NDArray,
        windows: list[tuple[float, float]],
        optimizer: GateCurveOptimizer,
        max_speed: float,
        acceleration: float,
        turning_acceleration: float,
        gate_speed: float,
        unseen_gate_speed: float,
    ) -> None:
        """Keep gate anchors and replace a whole leg only if its checked curve is faster."""
        anchors = [0]
        anchors.extend(
            i
            for i, point in enumerate(points)
            if i > 0 and np.any(np.linalg.norm(centres - point, axis=1) < 1e-7)
        )
        original = (self.positions, self.tangents, self.curvatures, self.source_distance)
        sharp_source = original[3][self.sharp_indices]
        pieces, replaced = [], []

        def duration(segment: tuple, first: bool) -> float:
            """Compare curves with the same gate caps and point-mass acceleration budget."""
            curve, _, curvature, coordinates = segment
            ds = np.linalg.norm(np.diff(curve, axis=0), axis=1)
            speed = np.minimum(
                max_speed,
                np.sqrt(turning_acceleration / np.maximum(np.linalg.norm(curvature, axis=1), 1e-9)),
            )
            for i, (entry, exit_) in enumerate(windows):
                inside = (coordinates >= entry) & (coordinates <= exit_)
                limit = gate_speed if visited[i] else unseen_gate_speed
                if i == 0:
                    limit = min(limit, self._capture_speed)
                speed[inside] = np.minimum(speed[inside], limit)
            for stop in sharp_source:
                if coordinates[0] + 1e-7 < stop < coordinates[-1] - 1e-7:
                    vertex = points[np.argmin(np.abs(source - stop))]
                    if np.min(np.linalg.norm(curve - vertex, axis=1)) < 1e-7:
                        speed[np.argmin(np.abs(coordinates - stop))] = 0.0
            speed[-1] = min(speed[-1], gate_speed)
            for i in range(len(speed) - 2, -1, -1):
                speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * acceleration * ds[i]))
            speed[0] = min(speed[0], np.linalg.norm(initial_velocity) if first else gate_speed)
            for i in range(1, len(speed)):
                speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * acceleration * ds[i - 1]))
            return float(np.sum(2 * ds / np.maximum(speed[:-1] + speed[1:], 1e-3)))

        for start, end in zip(anchors[:-1], anchors[1:], strict=True):
            mask = (original[3] >= source[start] - 1e-8) & (original[3] <= source[end] + 1e-8)
            segment = tuple(array[mask] for array in original)
            target_gate = int(np.argmin(np.linalg.norm(centres - points[end], axis=1)))
            # Retain the conservative approach until the first gate pose is measured.
            observed_capture = start > 0 or bool(visited[target_gate])
            if observed_capture and end - start >= 2 and source[end] - source[start] > 0.35:
                incoming = points[start + 1] - points[start]
                incoming /= np.linalg.norm(incoming)
                if start == 0 and np.linalg.norm(initial_velocity) > 0.4:
                    incoming = initial_velocity / np.linalg.norm(initial_velocity)
                outgoing = points[end] - points[end - 1]
                outgoing /= np.linalg.norm(outgoing)
                result = optimizer.optimize(points[start : end + 1], incoming, outgoing)
                if result is not None:
                    curve, tangent, curvature = result
                    coordinates = np.linspace(source[start], source[end], len(curve))
                    candidate = (curve, tangent, curvature, coordinates)
                    if duration(candidate, start == 0) + 0.005 < duration(segment, start == 0):
                        segment = candidate
                        replaced.append((source[start], source[end]))
            pieces.append(segment)
        if not pieces:
            return
        # Preserve the final gate's exit/runout and every untouched sharp corner.
        mask = original[3] >= source[anchors[-1]] - 1e-8
        pieces.append(tuple(array[mask] for array in original))
        self.positions, self.tangents, self.curvatures, self.source_distance = tuple(
            np.concatenate([piece[k] if i == 0 else piece[k][1:] for i, piece in enumerate(pieces)])
            for k in range(4)
        )
        self.sharp_indices = np.array(
            [
                np.argmin(np.abs(self.source_distance - stop))
                for stop in sharp_source
                if not any(start < stop < end for start, end in replaced)
            ],
            dtype=int,
        )

    def _round_route(
        self, points: NDArray, source: NDArray, is_clear: Callable[[NDArray, NDArray], NDArray]
    ) -> None:
        """Use zero-end-curvature blends; retain a stopping corner if no blend is clear."""
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        directions = np.diff(points, axis=0) / lengths[:, None]
        positions = [points[0]]
        coordinates = [0.0]
        tangents = [directions[0]]
        curvatures = [np.zeros(3)]
        sharp = []
        last = points[0]

        def append_line(end: NDArray, coordinate: float, direction: NDArray) -> None:
            """Sample a straight part between rounded corners."""
            length = np.linalg.norm(end - last)
            count = max(1, int(np.ceil(length / 0.035)))
            start_coordinate = coordinates[-1]
            for fraction in np.linspace(0, 1, count + 1)[1:]:
                positions.append(last + fraction * (end - last))
                coordinates.append(start_coordinate + fraction * (coordinate - start_coordinate))
                tangents.append(direction)
                curvatures.append(np.zeros(3))

        for index in range(1, len(points) - 1):
            incoming, outgoing = directions[index - 1], directions[index]
            if np.dot(incoming, outgoing) > 0.99999:
                append_line(points[index], source[index], incoming)
                last = points[index]
                continue
            blend = min(0.60, 0.45 * min(lengths[index - 1], lengths[index]))
            triangle = points[index - 1 : index + 2]
            key = triangle.tobytes()
            signature = self._geometry_signature(triangle) if self._geometry_signature else None
            cached = self._curve_cache.get(key) if self._curve_cache is not None else None
            if cached is not None and signature is not None and cached[0] == signature:
                rounded = cached[1]
            else:
                rounded = self._blend_corner(points[index], incoming, outgoing, blend, is_clear)
                if rounded is not None and self._curve_cache is not None and signature is not None:
                    self._curve_cache[key] = (signature, rounded)
                    if len(self._curve_cache) > 256:
                        del self._curve_cache[next(iter(self._curve_cache))]
            if rounded is None:
                append_line(points[index], source[index], incoming)
                last = points[index]
                sharp.append(len(positions) - 1)
                continue
            blend, curve, unit, curvature = rounded
            start = points[index] - blend * incoming
            append_line(start, source[index] - blend, incoming)
            positions.extend(curve[1:])
            tangents.extend(unit[1:])
            curvatures.extend(curvature[1:])
            coordinates.extend(
                np.linspace(source[index] - blend, source[index] + blend, len(curve))[1:]
            )
            last = curve[-1]
        append_line(points[-1], source[-1], directions[-1])
        self.positions = np.asarray(positions)
        self.source_distance = np.asarray(coordinates)
        self.tangents = np.asarray(tangents)
        self.curvatures = np.asarray(curvatures)
        self.sharp_indices = np.asarray(sharp, dtype=int)

    @staticmethod
    def _blend_corner(
        corner: NDArray,
        incoming: NDArray,
        outgoing: NDArray,
        blend: float,
        is_clear: Callable[[NDArray, NDArray], NDArray],
    ) -> tuple[float, NDArray, NDArray, NDArray] | None:
        """Shrink a quintic blend until its sampled segments clear the inflated geometry."""
        for _ in range(8):
            start, end = corner - blend * incoming, corner + blend * outgoing
            handle = blend / 3
            controls = np.array(
                [
                    start,
                    start + handle * incoming,
                    start + 2 * handle * incoming,
                    end - 2 * handle * outgoing,
                    end - handle * outgoing,
                    end,
                ]
            )
            parameter = np.linspace(0, 1, max(12, int(2 * blend / 0.015)))
            curve = _bezier(controls, parameter)
            if is_clear(curve[:-1], curve[1:]).all():
                first = _bezier(5 * np.diff(controls, axis=0), parameter)
                second = _bezier(20 * np.diff(controls, n=2, axis=0), parameter)
                norm = np.linalg.norm(first, axis=1)
                unit = first / np.maximum(norm[:, None], 1e-9)
                curvature = (second - unit * np.sum(unit * second, axis=1)[:, None]) / np.maximum(
                    norm[:, None] ** 2, 1e-9
                )
                return blend, curve, unit, curvature
            blend *= 0.5
        return None

    def _speed_envelope(
        self,
        max_speed: float,
        turning_acceleration: float,
        gate_speed: float,
        unseen_gate_speed: float,
        gates_visited: NDArray,
        initial_velocity: NDArray,
    ) -> None:
        """Limit ``v² * curvature``, then propagate ``v_next² <= v² + 2 a ds``."""
        curvature = np.linalg.norm(self.curvatures, axis=1)
        speed = np.minimum(max_speed, np.sqrt(turning_acceleration / np.maximum(curvature, 1e-9)))
        speed[self.sharp_indices] = 0.0
        for index, (entry, exit_) in enumerate(self.gate_windows):
            limit = gate_speed if gates_visited[index] else unseen_gate_speed
            if index == 0:
                limit = min(limit, self._capture_speed)
            inside = (self.distance >= entry) & (self.distance <= exit_)
            speed[inside] = np.minimum(speed[inside], limit)
        speed[-1] = 0.0
        for index in range(len(speed) - 2, -1, -1):
            speed[index] = min(
                speed[index],
                np.sqrt(
                    speed[index + 1] ** 2
                    + 2 * self.max_acceleration * (self.distance[index + 1] - self.distance[index])
                ),
            )
        speed[0] = min(speed[0], max(0.0, np.dot(initial_velocity, self.tangents[0])))
        for index in range(1, len(speed)):
            speed[index] = min(
                speed[index],
                np.sqrt(
                    speed[index - 1] ** 2
                    + 2 * self.max_acceleration * (self.distance[index] - self.distance[index - 1])
                ),
            )
        self.speed = speed

    def references(
        self,
        position: NDArray,
        velocity: NDArray,
        steps: int,
        dt: float,
        current_exit: float,
        commit_exit: bool = False,
        gate_passed: bool = False,
    ) -> tuple[NDArray, NDArray, list[float]]:
        """Project measured motion onto the current pass and roll out point-mass references."""
        segments = np.diff(self.positions, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        fraction = np.clip(
            np.sum((position - self.positions[:-1]) * segments, axis=1)
            / np.maximum(lengths**2, 1e-12),
            0,
            1,
        )
        exit_distance = float(np.interp(current_exit, self.source_distance, self.distance))
        # A sampled segment can straddle the current exit. Cap its measured
        # projection, while still allowing the horizon to preview the safe turn.
        fraction = np.minimum(
            fraction,
            np.clip((exit_distance - self.distance[:-1]) / np.maximum(lengths, 1e-12), 0, 1),
        )
        projected = self.positions[:-1] + fraction[:, None] * segments
        distance = np.linalg.norm(projected - position, axis=1)
        distance[self.distance[1:] < self.progress - 0.05] = np.inf
        exit_distance = float(np.interp(current_exit, self.source_distance, self.distance))
        distance[self.distance[:-1] >= exit_distance - 1e-6] = np.inf
        index = int(distance.argmin())
        # Leave time to recover lateral error before advancing further into a turn.
        tracking_scale = max(0.35, 1 / (1 + (distance[index] / 0.25) ** 2))
        self.progress = min(
            exit_distance,
            max(self.progress, self.distance[index] + fraction[index] * lengths[index]),
        )
        progress = self.progress
        speed = max(0.0, np.dot(velocity, self.tangents[index]))
        positions, velocities, source_progress = [], [], []
        for _ in range(steps):
            previous_speed = speed
            # Look ahead by the distance reachable in this interval, including from rest.
            lookahead = progress + max(speed * dt, 0.5 * self.max_acceleration * dt**2)
            limit = tracking_scale * np.interp(lookahead, self.distance, self.speed)
            speed = min(limit, speed + self.max_acceleration * dt)
            progress = min(progress + 0.5 * (previous_speed + speed) * dt, self.distance[-1])
            if commit_exit and not gate_passed and progress >= exit_distance:
                progress, speed = exit_distance, 0.0
            tangent = np.array(
                [np.interp(progress, self.distance, self.tangents[:, axis]) for axis in range(3)]
            )
            tangent /= max(np.linalg.norm(tangent), 1e-9)
            positions.append(
                [np.interp(progress, self.distance, self.positions[:, axis]) for axis in range(3)]
            )
            velocities.append(tangent * speed if progress < self.distance[-1] else np.zeros(3))
            source_progress.append(
                float(current_exit)
                if commit_exit and not gate_passed and progress >= exit_distance
                else float(np.interp(progress, self.distance, self.source_distance))
            )
        return np.asarray(positions), np.asarray(velocities), source_progress
