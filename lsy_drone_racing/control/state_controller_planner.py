"""Local paths and obstacle halfspaces for the state-controller MPC.

The oriented collision boxes match ``envs/assets/gate.xml``. Poles are conservatively
treated as vertical cylinders; clearances include the drone and tracking error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from numpy.typing import NDArray

_BOX_CENTRES = np.array([[0, 0, 0.28], [0, 0, -0.28], [0, -0.28, 0], [0, 0.28, 0], [0, 0, -0.86]])
_BOX_SIZES = np.array(
    [
        [0.01, 0.36, 0.08],
        [0.01, 0.36, 0.08],
        [0.01, 0.08, 0.36],
        [0.01, 0.08, 0.36],
        [0.05, 0.05, 0.5],
    ]
)


class LocalTrackPlanner:
    """Build collision-checked local paths through oriented gates."""

    def __init__(
        self,
        lower: NDArray,
        upper: NDArray,
        avoid_unscheduled_openings: bool = False,
        tracking_reserve: float = 0.0,
    ):
        """Store configured flight bounds."""
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.avoid_unscheduled_openings = avoid_unscheduled_openings
        self.tracking_reserve = tracking_reserve
        self._recovery_state = None
        self._connector_cache: dict[bytes, tuple[NDArray, bytes]] = {}

    def update(self, obs: dict[str, NDArray]) -> None:
        """Copy observable geometry, without reading hidden simulator state."""
        self.gates = np.array(obs["gates_pos"], dtype=float, copy=True).reshape(-1, 3)
        self.quats = np.array(obs["gates_quat"], copy=True).reshape(-1, 4)
        self.rotations = Rotation.from_quat(self.quats).as_matrix().reshape(-1, 3, 3)
        self.obstacles = np.array(obs["obstacles_pos"], dtype=float, copy=True).reshape(-1, 3)
        self.gates_visited = np.array(obs["gates_visited"], copy=True)
        self.obstacles_visited = np.array(obs["obstacles_visited"], copy=True)
        self.pole_radii = np.where(self.obstacles_visited, 0.19, 0.25)
        self.box_centres = (
            self.gates[:, None, :] + np.einsum("gij,bj->gbi", self.rotations, _BOX_CENTRES)
        ).reshape(-1, 3)
        self.box_rotations = np.repeat(self.rotations, len(_BOX_CENTRES), axis=0)
        self.box_sizes = np.tile(_BOX_SIZES, (len(self.gates), 1))
        self.box_extents = np.einsum(
            "bij,bj->bi", np.abs(self.box_rotations), self.box_sizes + 0.12
        )

    def changed(self, obs: dict[str, NDArray]) -> bool:
        """Detect discovery flags, position changes, and orientation-only changes."""
        alignment = np.abs(np.sum(self.quats * obs["gates_quat"], axis=-1))
        return bool(
            not np.array_equal(obs["gates_visited"], self.gates_visited)
            or not np.array_equal(obs["obstacles_visited"], self.obstacles_visited)
            or np.any(np.abs(obs["gates_pos"] - self.gates) > 0.005)
            or np.any(np.abs(obs["obstacles_pos"] - self.obstacles) > 0.005)
            or np.any(alignment < np.cos(0.005 / 2))
        )

    def clear_segments(
        self, starts: NDArray, ends: NDArray, *, check_bounds: bool = True
    ) -> NDArray[np.bool_]:
        """Check complete segments against inflated geometry and flight bounds."""
        starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
        delta = ends - starts
        clear = np.ones(len(starts), dtype=bool)
        if check_bounds:
            clear &= np.all((starts >= self.lower) & (starts <= self.upper), axis=-1)
            clear &= np.all((ends >= self.lower) & (ends <= self.upper), axis=-1)
        if len(self.obstacles):
            relative = self.obstacles[None, :, :2] - starts[:, None, :2]
            denominator = np.maximum(np.sum(delta[:, :2] ** 2, axis=-1), 1e-10)
            fraction = np.clip(
                np.sum(relative * delta[:, None, :2], axis=-1) / denominator[:, None], 0, 1
            )
            distance = np.linalg.norm(relative - fraction[..., None] * delta[:, None, :2], axis=-1)
            clear &= np.all(distance > self.pole_radii[None, :], axis=-1)
        local_start = np.einsum(
            "gij,egi->egj", self.rotations, starts[:, None, :] - self.gates[None, :, :]
        )
        local_delta = np.einsum("gij,ei->egj", self.rotations, delta)
        parallel = np.abs(local_delta) < 1e-9
        divisor = np.where(parallel, 1, local_delta)
        for centre, size in zip(_BOX_CENTRES, _BOX_SIZES, strict=True):
            half = size + 0.12
            relative = local_start - centre
            bound1, bound2 = (-half - relative) / divisor, (half - relative) / divisor
            entry = np.where(parallel, -np.inf, np.minimum(bound1, bound2)).max(axis=-1)
            exit_ = np.where(parallel, np.inf, np.maximum(bound1, bound2)).min(axis=-1)
            separated = np.any(parallel & (np.abs(relative) > half), axis=-1)
            clear &= ~np.any(~separated & (np.maximum(entry, 0) <= np.minimum(exit_, 1)), axis=-1)
        return clear

    def clear_connections(
        self,
        starts: NDArray,
        ends: NDArray,
        *,
        check_bounds: bool = True,
        allowed_gate: int | None = None,
    ) -> NDArray[np.bool_]:
        """Check a connector while closing all unscheduled finite gate openings.

        Scheduled entry-to-exit segments use ``clear_segments`` explicitly. Visibility
        connectors must go around a gate rather than return through its empty opening.
        """
        starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
        clear = self.clear_segments(starts, ends, check_bounds=check_bounds)
        return clear & self._clear_opening_intersections(starts, ends, allowed_gate)

    def _clear_opening_intersections(
        self, starts: NDArray, ends: NDArray, allowed_gate: int | None = None
    ) -> NDArray:
        """Reject unscheduled intersections with the finite opening rectangles."""
        first = np.einsum("gij,egi->egj", self.rotations, starts[:, None, :] - self.gates[None])
        last = np.einsum("gij,egi->egj", self.rotations, ends[:, None, :] - self.gates[None])
        denominator = last[:, :, 0] - first[:, :, 0]
        fraction = -first[:, :, 0] / np.where(abs(denominator) > 1e-10, denominator, 1.0)
        intersection = first + fraction[:, :, None] * (last - first)
        crossing = (
            (first[:, :, 0] * last[:, :, 0] < -1e-14) & (fraction > 1e-8) & (fraction < 1 - 1e-8)
        )
        opening = np.max(abs(intersection[:, :, 1:]), axis=2) < 0.48
        if allowed_gate is not None:
            opening[:, allowed_gate] = False
        return ~np.any(crossing & opening, axis=1)

    def clear_recovery_connections(self, starts: NDArray, ends: NDArray) -> NDArray:
        """Check an escape from a box-corner buffer with the same 12 cm radius.

        Ordinary planning uses conservative rectangular box inflation. At a measured
        corner it can reject a point whose true Euclidean clearance is still >=12 cm.
        Only the first recovery edge uses exact segment/box distance; subsequent
        edges and its destination retain the ordinary rectangular inflation.
        """
        starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
        clear = self.clear_spherical_segments(starts, ends)
        if self.avoid_unscheduled_openings:
            clear &= self._clear_opening_intersections(starts, ends)
        return clear

    def clear_spherical_segments(
        self,
        starts: NDArray,
        ends: NDArray,
        *,
        check_bounds: bool = True,
        pole_radii: NDArray | None = None,
    ) -> NDArray:
        """Check exact swept-sphere clearance around boxes with a 12 cm radius."""
        starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
        delta = ends - starts
        clear = np.ones(len(starts), dtype=bool)
        if check_bounds:
            clear &= np.all((starts >= self.lower) & (starts <= self.upper), axis=1)
            clear &= np.all((ends >= self.lower) & (ends <= self.upper), axis=1)
        if len(self.obstacles):
            relative = self.obstacles[None, :, :2] - starts[:, None, :2]
            fraction = np.clip(
                np.sum(relative * delta[:, None, :2], axis=2)
                / np.maximum(np.sum(delta[:, :2] ** 2, axis=1)[:, None], 1e-12),
                0,
                1,
            )
            distance = np.linalg.norm(relative - fraction[:, :, None] * delta[:, None, :2], axis=2)
            clear &= np.all(
                distance > (self.pole_radii if pole_radii is None else pole_radii), axis=1
            )
        local = np.einsum("bij,ebi->ebj", self.box_rotations, starts[:, None, :] - self.box_centres)
        motion = np.einsum("bij,ei->ebj", self.box_rotations, delta)
        divisor = np.where(abs(motion) > 1e-12, motion, 1.0)
        cuts = np.concatenate(
            ((self.box_sizes - local) / divisor, (-self.box_sizes - local) / divisor), axis=2
        )
        cuts = np.where(np.tile(abs(motion) > 1e-12, (1, 1, 2)), cuts, 0.0)
        shape = (*cuts.shape[:2], 1)
        cuts = np.sort(
            np.concatenate((np.zeros(shape), np.clip(cuts, 0, 1), np.ones(shape)), axis=2), axis=2
        )
        minimum = np.full(cuts.shape[:2], np.inf)
        for i in range(cuts.shape[2] - 1):
            low, high = cuts[:, :, i], cuts[:, :, i + 1]
            midpoint = local + (0.5 * (low + high))[:, :, None] * motion
            active = abs(midpoint) > self.box_sizes
            residual = local - np.sign(midpoint) * self.box_sizes
            numerator = np.sum(np.where(active, residual * motion, 0), axis=2)
            denominator = np.sum(np.where(active, motion**2, 0), axis=2)
            parameter = np.clip(-numerator / np.maximum(denominator, 1e-20), low, high)
            excess = np.maximum(abs(local + parameter[:, :, None] * motion) - self.box_sizes, 0)
            minimum = np.minimum(minimum, np.sum(excess**2, axis=2))
        clear &= np.all(minimum >= 0.12**2 - 1e-12, axis=1)
        return clear

    def clear_pole_escape(
        self, starts: NDArray, ends: NDArray, *, require_exit: bool = True
    ) -> NDArray:
        """Allow only outward recovery from an observed pole's conservative buffer.

        The exceptional segment must retain 15 cm centre clearance (a 12 cm
        drone sphere, 1.5 cm pole radius, and 1.5 cm reserve). Its distance to
        every encroached pole must be nondecreasing along the entire segment.
        Unknown poles, boxes, bounds and unscheduled openings remain checked.
        Normal planning and tracking keep their original 19/25 cm pole radii.
        """
        starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
        radial = starts[:, None, :2] - self.obstacles[None, :, :2]
        initial = np.linalg.norm(radial, axis=2)
        final = np.linalg.norm(ends[:, None, :2] - self.obstacles[None, :, :2], axis=2)
        inside = initial <= self.pole_radii
        outward = np.sum(radial * (ends - starts)[:, None, :2], axis=2) >= -1e-12
        permitted = self.obstacles_visited & (initial >= 0.15) & outward
        if require_exit:
            permitted &= final > self.pole_radii
        clear = np.all(~inside | permitted, axis=1)
        radii = np.where(inside & permitted, 0.15 - 1e-10, self.pole_radii)
        clear &= self.clear_spherical_segments(starts, ends, pole_radii=radii)
        if self.avoid_unscheduled_openings:
            clear &= self._clear_opening_intersections(starts, ends)
        return clear

    def _recovery_handover_allowed(
        self, start: NDArray, end: NDArray, velocity: NDArray | None
    ) -> bool:
        """Avoid unnecessary sharp detours while retaining urgent close-pole escapes."""
        if velocity is None or np.linalg.norm(velocity) <= 0.4:
            return True
        delta = end - start
        if np.dot(delta, velocity) >= 0.866 * np.linalg.norm(delta) * np.linalg.norm(velocity):
            return True
        # In the inner half of the recovery buffer, clearance takes priority
        # over a smooth handover. Outer-buffer grazes can use bounded braking
        # instead of being forced into a new >30 degree reference direction.
        distance = np.linalg.norm(self.obstacles[:, :2] - start[:2], axis=1)
        return bool(np.any(distance < 0.5 * (self.pole_radii + 0.15)))

    def pole_escape(self, start: NDArray, velocity: NDArray | None = None) -> NDArray | None:
        """Find a short, fully checked outward first edge, or report no recovery."""
        radial = start[:2] - self.obstacles[:, :2]
        distance = np.linalg.norm(radial, axis=1)
        inside = distance <= self.pole_radii
        if not inside.any() or np.any(inside & (~self.obstacles_visited | (distance < 0.15))):
            return None
        candidates = []
        for pole in np.flatnonzero(inside):
            endpoint = np.array(start, dtype=float, copy=True)
            endpoint[:2] = (
                self.obstacles[pole, :2]
                + (self.pole_radii[pole] + 0.025) * radial[pole] / distance[pole]
            )
            candidates.append(endpoint)
        candidates.sort(key=lambda point: np.linalg.norm(point - start))
        for endpoint in candidates:
            if (
                self._recovery_handover_allowed(start, endpoint, velocity)
                and self.clear_segments(endpoint, endpoint)[0]
                and self.clear_pole_escape(start, endpoint)[0]
            ):
                return endpoint
        return None

    def _route_signature(self, route: NDArray) -> bytes:
        """Fingerprint geometry near a connector, including objects moving into its area."""
        lower, upper = route[:, :2].min(axis=0), route[:, :2].max(axis=0)
        boxes = np.all(
            (self.box_centres[:, :2] + self.box_extents[:, :2] >= lower)
            & (self.box_centres[:, :2] - self.box_extents[:, :2] <= upper),
            axis=1,
        )
        gates = boxes.reshape(len(self.gates), len(_BOX_CENTRES)).any(axis=1)
        poles = np.all(
            (self.obstacles[:, :2] + self.pole_radii[:, None] >= lower)
            & (self.obstacles[:, :2] - self.pole_radii[:, None] <= upper),
            axis=1,
        )
        return b"".join(
            array.tobytes()
            for array in (
                gates,
                self.gates[gates],
                self.rotations[gates],
                poles,
                self.obstacles[poles],
                self.pole_radii[poles],
            )
        )

    def _connector(self, start: NDArray, end: NDArray) -> NDArray | None:
        """Find a visibility connector, reporting failure instead of returning an unsafe edge."""
        check = self.clear_connections if self.avoid_unscheduled_openings else self.clear_segments
        if not self.clear_segments(start, start)[0]:
            velocity = None
            if self._recovery_state is not None:
                recovery_start, recovery_velocity = self._recovery_state
                if np.linalg.norm(start - recovery_start) < 1e-7:
                    velocity = recovery_velocity
            inside_pole = np.any(
                np.linalg.norm(self.obstacles[:, :2] - start[:2], axis=1) <= self.pole_radii
            )
            if (
                inside_pole
                and self._recovery_handover_allowed(start, end, velocity)
                and self.clear_segments(end, end)[0]
                and self.clear_pole_escape(start, end)[0]
            ):
                return np.array([start, end])
            escape = self.pole_escape(start, velocity)
            if escape is not None:
                continuation = self._connector(escape, end)
                if continuation is not None:
                    return np.vstack((start, continuation))
        recovery = (
            self.avoid_unscheduled_openings
            and not self.clear_segments(start, start)[0]
            and self.clear_recovery_connections(start, start)[0]
        )
        if check(start, end)[0] or (
            recovery
            and self.clear_segments(end, end)[0]
            and self.clear_recovery_connections(start, end)[0]
        ):
            return np.array([start, end])
        key = np.r_[start, end].astype(np.float64).tobytes()
        cached = self._connector_cache.get(key)
        if cached is not None:
            route, signature = cached
            if signature == self._route_signature(route):
                valid = check(route[:-1], route[1:])
                if recovery:
                    valid[0] = self.clear_recovery_connections(route[0], route[1])[0]
                if valid.all():
                    return route.copy()
        height = np.clip((start[2] + end[2]) / 2, 0.35, self.upper[2] - 0.1)
        nodes = [start, end]
        for pole, radius in zip(self.obstacles, self.pole_radii, strict=True):
            for angle in np.arange(8) * np.pi / 4:
                xy = pole[:2] + (radius + 0.05) * np.array([np.cos(angle), np.sin(angle)])
                nodes.append(np.r_[xy, height])
        for gate, rotation in zip(self.gates, self.rotations, strict=True):
            for x in (-0.25, 0.25):
                for y, z in ((-0.52, 0), (0.52, 0), (0, 0.52), (0, -0.52)):
                    nodes.append(gate + rotation @ np.array([x, y, z]))
            # Tight exits may need a sideways turn just beyond the frame to avoid a pole.
            for x in (-0.15, 0.15):
                for y in (-0.15, 0.15):
                    nodes.append(gate + rotation @ np.array([x, y, 0.0]))
        nodes = np.asarray(nodes)
        valid = self.clear_segments(nodes, nodes)
        if (not valid[0] and not recovery) or not valid[1]:
            return None
        nodes = nodes[np.r_[True, True, valid[2:]]]
        first, second = np.triu_indices(len(nodes), 1)
        valid = check(nodes[first], nodes[second])
        if recovery:
            initial = first == 0
            valid[initial] = self.clear_recovery_connections(
                nodes[first[initial]], nodes[second[initial]]
            )
        graph = np.full((len(nodes), len(nodes)), np.inf)
        graph[first[valid], second[valid]] = np.linalg.norm(
            nodes[first[valid]] - nodes[second[valid]], axis=-1
        )
        graph = np.minimum(graph, graph.T)
        distance, previous = shortest_path(
            graph, directed=False, indices=0, return_predecessors=True
        )
        if not np.isfinite(distance[1]):
            return None
        route = [1]
        while route[-1] != 0:
            route.append(int(previous[route[-1]]))
        result = nodes[route[::-1]]
        self._connector_cache[key] = (result.copy(), self._route_signature(result))
        if len(self._connector_cache) > 128:
            del self._connector_cache[next(iter(self._connector_cache))]
        return result

    def gate_path(
        self, start: NDArray, gate_id: int, direction: int
    ) -> tuple[NDArray | None, float]:
        """Connect to a gate approach, then cross its opening in the requested direction."""
        gate = self.gates[gate_id]
        normal = self.rotations[gate_id, :, 0] * direction
        endpoints = []

        def crossing_clear(start: NDArray, end: NDArray) -> bool:
            if self.avoid_unscheduled_openings:
                return bool(self.clear_connections(start, end, allowed_gate=gate_id)[0])
            return bool(self.clear_segments(start, end)[0])

        for sign in (-1, 1):
            point = None
            for distance in (0.35, 0.28, 0.22, 0.16, 0.12, 0.08, 0.05):
                candidate = gate + normal * sign * distance
                if crossing_clear(gate, candidate):
                    point = candidate
                    break
            if point is None:
                return None, 0.0
            endpoints.append(point)
        entry, exit_ = endpoints
        connector = self._connector(np.asarray(start), entry)
        if connector is None or not crossing_clear(entry, exit_):
            return None, 0.0
        points = np.vstack((connector, exit_))
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=-1) > 0.01]
        return points[keep], float(np.dot(exit_ - gate, normal))

    def separating_planes(
        self,
        reference: NDArray,
        openings_allowed: NDArray | None = None,
        *,
        rounded_boxes: bool = False,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return local halfspaces ``normal @ position >= offset`` for each prediction stage."""
        stages, normals, offsets = [], [], []
        if len(self.obstacles):
            delta = reference[:, None, :2] - self.obstacles[None, :, :2]
            distance = np.linalg.norm(delta, axis=-1)
            stage, pole = np.nonzero(distance < 1.0)
            normal = np.column_stack(
                (
                    delta[stage, pole] / np.maximum(distance[stage, pole, None], 1e-6),
                    np.zeros(len(stage)),
                )
            )
            stages.extend(stage)
            normals.extend(normal)
            offsets.extend(np.sum(normal * self.obstacles[pole], axis=-1) + self.pole_radii[pole])
        relative = np.einsum(
            "bij,kbi->kbj", self.box_rotations, reference[:, None, :] - self.box_centres[None, :, :]
        )
        half = self.box_sizes + 0.115
        excess = np.abs(relative) - half[None, :, :]
        stage, box = np.nonzero(excess.max(axis=-1) < 0.4)
        axis = excess[stage, box].argmax(axis=-1)
        sign = np.where(relative[stage, box, axis] >= 0, 1, -1)
        normal = self.box_rotations[box, :, axis] * sign[:, None]
        box_offset = np.sum(normal * self.box_centres[box], axis=-1) + half[box, axis]
        if rounded_boxes:
            local = relative[stage, box]
            difference = local - np.clip(local, -self.box_sizes[box], self.box_sizes[box])
            distance = np.linalg.norm(difference, axis=1)
            unit = difference / np.maximum(distance[:, None], 1e-12)
            inside = distance < 1e-10
            unit[inside] = np.eye(3)[axis[inside]] * sign[inside, None]
            normal = np.einsum("bij,bj->bi", self.box_rotations[box], unit)
            box_offset = (
                np.sum(normal * self.box_centres[box], axis=1)
                + np.sum(abs(unit) * self.box_sizes[box], axis=1)
                + 0.12
            )
        stages.extend(stage)
        normals.extend(normal)
        offsets.extend(box_offset)
        if openings_allowed is not None:
            local = np.einsum(
                "gij,kgi->kgj", self.rotations, reference[:, None, :] - self.gates[None]
            )
            excess = abs(local) - np.array([0.0, 0.48, 0.48])
            stage, gate = np.nonzero((excess.max(axis=2) < 0.4) & ~openings_allowed)
            if len(stage):
                axis = excess[stage, gate].argmax(axis=1)
                sign = np.where(local[stage, gate, axis] >= 0, 1.0, -1.0)
                normal = self.rotations[gate, :, axis] * sign[:, None]
                half = np.array([0.0, 0.48, 0.48])[axis]
                stages.extend(stage)
                normals.extend(normal)
                offsets.extend(np.sum(normal * self.gates[gate], axis=1) + half)
        return (
            np.asarray(stages, dtype=int),
            np.asarray(normals).reshape(-1, 3),
            np.asarray(offsets),
        )
