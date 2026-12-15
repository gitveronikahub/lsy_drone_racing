"""Buffered flight telemetry compatible with the logging branch's NPZ replay format."""

from __future__ import annotations

import atexit
import logging
import time
import weakref
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.utils.sensor_telemetry import STREAM_FIELDS

if TYPE_CHECKING:
    from ml_collections import ConfigDict
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def _flush_on_exit(ref: weakref.ReferenceType) -> None:
    """Save a live controller on normal interpreter shutdown, including uncaught Ctrl+C."""
    controller = ref()
    if controller is not None:
        controller.save_log()


class FlightLoggingMixin:
    """Collect state pipeline telemetry in RAM and save it outside the control loop."""

    def _init_flight_logger(self, obs: dict[str, NDArray], info: dict, config: ConfigDict) -> None:
        """Initialize non-intrusive RAM telemetry buffers for post-flight evaluation."""
        self._log_enabled = bool(config.controller.get("log_enabled", True))
        self._log_dir = Path(config.controller.get("log_dir", "flight_logs"))
        self._log_saved = False
        self._step_counter = 0
        self._last_ref_pos = np.asarray(obs["pos"], dtype=np.float64).copy()
        self._last_ref_vel = np.zeros(3, dtype=np.float64)
        self._last_mpc_acc = np.zeros(3, dtype=np.float64)
        self._route_snapshots: list[NDArray[np.float32]] = []
        self._last_route_sig: tuple[int, int, int] | None = None
        self._sensor_telemetry = info.get("sensor_telemetry")
        self._sensor_streams = {stream: [] for stream in STREAM_FIELDS}
        self._sensor_latest: dict[str, dict] = {}
        self._buffers: dict[str, list] = {
            "tick": [],
            "wall_time": [],
            "observation_time": [],
            "obs_age": [],
            "compute_time_s": [],
            "mpc_solve_time_s": [],
            "pos": [],
            "vel": [],
            "quat": [],
            "ang_vel": [],
            "gates_pos": [],
            "gates_quat": [],
            "gates_visited": [],
            "obstacles_pos": [],
            "obstacles_visited": [],
            "n_gates_passed": [],
            "target_pass": [],
            "ref_pos": [],
            "ref_vel": [],
            "predicted_positions": [],
            "estimated_acc": [],
            "disturbance": [],
            "mpc_acc": [],
            "command": [],
            "action": [],
            "route_progress": [],
            "route_blocked": [],
            "map_revision": [],
            "route_revision": [],
            "route_snapshot_idx": [],
            "solver_failures": [],
            "solver_status": [],
            "planning_failures": [],
            "planning_status": [],
        }
        for stream in STREAM_FIELDS:
            for field in ("age_s", "stamp_s", "receive_time", "sequence", "valid"):
                self._buffers[f"{stream}_{field}"] = []
        self._buffers["mocap_pos"] = []
        self._buffers["mocap_quat"] = []
        self._metadata = {
            "sensor_receive_clock": "time.perf_counter (local monotonic seconds)",
            "sensor_stamp_clock": "publisher ROS header stamp; may differ between publishers",
            "observation_time_source": "observation read time, not a sensor stamp",
            "sensor_pose_units": "position=m; quaternion=xyzw",
            "sensor_twist_units": "velocity=m/s; angular_velocity=rad/s; see frame_id",
            "controller": type(self).__name__,
            "timestamp": datetime.now().isoformat(),
            "dt": float(self._dt),
            "mpc_backend": str(self._mpc_backend),
            "horizon_steps": int(self._horizon_steps),
            "prediction_dt": float(self._prediction_dt),
            "gate_sequence": np.asarray(self._gate_sequence, dtype=np.int32),
            "gate_directions": np.asarray(self._gate_directions, dtype=np.int32),
            "safety_lower": np.asarray(self._planner.lower, dtype=np.float32),
            "safety_upper": np.asarray(self._planner.upper, dtype=np.float32),
            "real_time": bool(info.get("real_time", False)),
        }
        if self._log_enabled and not hasattr(self, "_log_exit_callback"):
            self._log_exit_callback = partial(_flush_on_exit, weakref.ref(self))
            atexit.register(self._log_exit_callback)

    def _capture_sensor_telemetry(self, info: dict | None = None) -> None:
        """Drain native-rate streams once, including events received after the last command."""
        if not self._log_enabled:
            return
        source = (info or {}).get("sensor_telemetry")
        if source is not None:
            self._sensor_telemetry = source
        if self._sensor_telemetry is None:
            return
        batches, self._sensor_latest = self._sensor_telemetry.drain()
        for stream, samples in batches.items():
            self._sensor_streams[stream].extend(samples)
        self._metadata["sensor_capture_error"] = self._sensor_telemetry.error

    def _record_route_snapshot(self) -> int:
        """Store the active green curve only when a replan or pass update alters it."""
        route = (
            self._trajectory.positions
            if getattr(self, "_trajectory", None) is not None
            else self._path
        )
        sig = (id(route), self._route_revision, self._target_pass)
        if sig != self._last_route_sig:
            self._route_snapshots.append(np.asarray(route, dtype=np.float32).copy())
            self._last_route_sig = sig
        return len(self._route_snapshots) - 1

    def _log_step(
        self, t0: float, obs: dict[str, NDArray], info: dict | None, action: NDArray[np.float32]
    ) -> None:
        """Append one tick of flight telemetry to the in-memory buffers."""
        if not self._log_enabled:
            return
        compute_time = time.perf_counter() - t0
        self._capture_sensor_telemetry(info)
        sample_time = time.perf_counter()
        for stream in STREAM_FIELDS:
            latest = self._sensor_latest.get(stream, {})
            received = latest.get("receive_time", np.nan)
            self._buffers[f"{stream}_age_s"].append(
                max(0.0, sample_time - received) if np.isfinite(received) else np.nan
            )
            for field in ("stamp_s", "receive_time", "sequence", "valid"):
                default = False if field == "valid" else (-1 if field == "sequence" else np.nan)
                self._buffers[f"{stream}_{field}"].append(latest.get(field, default))
        mocap = self._sensor_latest.get("mocap", {})
        self._buffers["mocap_pos"].append(mocap.get("pos", np.full(3, np.nan)).copy())
        self._buffers["mocap_quat"].append(mocap.get("quat", np.full(4, np.nan)).copy())
        obs_time = (info or {}).get("observation_time")
        obs_time_val = float(obs_time) if obs_time is not None else np.nan
        obs_age = max(0.0, time.perf_counter() - obs_time_val) if obs_time is not None else 0.0

        pred = np.asarray(self.predicted_positions, dtype=np.float32)
        if not len(pred):
            pred = np.asarray(obs["pos"], dtype=np.float32)[None, :]
        if len(pred) < self._horizon_steps:
            pad = np.repeat(pred[-1:], self._horizon_steps - len(pred), axis=0)
            pred = np.vstack((pred, pad))
        else:
            pred = pred[: self._horizon_steps].copy()

        b = self._buffers
        b["tick"].append(self._step_counter)
        b["wall_time"].append(t0)
        b["observation_time"].append(obs_time_val)
        b["obs_age"].append(obs_age)
        b["compute_time_s"].append(compute_time)
        b["mpc_solve_time_s"].append(float(self.mpc_solve_time_s))

        b["pos"].append(np.asarray(obs["pos"], dtype=np.float32).copy())
        b["vel"].append(np.asarray(obs["vel"], dtype=np.float32).copy())
        b["quat"].append(np.asarray(obs.get("quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32).copy())
        b["ang_vel"].append(np.asarray(obs.get("ang_vel", np.zeros(3)), dtype=np.float32).copy())

        b["gates_pos"].append(np.asarray(obs["gates_pos"], dtype=np.float32).copy())
        b["gates_quat"].append(
            np.asarray(
                obs.get("gates_quat", np.tile([0.0, 0.0, 0.0, 1.0], (len(obs["gates_pos"]), 1))),
                dtype=np.float32,
            ).copy()
        )
        b["gates_visited"].append(np.asarray(obs["gates_visited"], dtype=bool).copy())
        b["obstacles_pos"].append(np.asarray(obs["obstacles_pos"], dtype=np.float32).copy())
        b["obstacles_visited"].append(np.asarray(obs["obstacles_visited"], dtype=bool).copy())
        b["n_gates_passed"].append(int(obs["n_gates_passed"]))
        b["target_pass"].append(int(self._target_pass))

        b["ref_pos"].append(self._last_ref_pos.astype(np.float32))
        b["ref_vel"].append(self._last_ref_vel.astype(np.float32))
        b["predicted_positions"].append(pred)
        b["estimated_acc"].append(np.asarray(self._estimated_acceleration, dtype=np.float32).copy())
        b["disturbance"].append(np.asarray(self._disturbance, dtype=np.float32).copy())
        b["mpc_acc"].append(self._last_mpc_acc.astype(np.float32))
        b["command"].append(np.asarray(action[6:9], dtype=np.float32).copy())
        b["action"].append(np.asarray(action, dtype=np.float32).copy())

        b["route_progress"].append(float(self._route_progress))
        b["route_blocked"].append(bool(self._route_blocked))
        b["map_revision"].append(int(self._map_revision))
        b["route_revision"].append(int(self._route_revision))
        b["route_snapshot_idx"].append(self._record_route_snapshot())
        b["solver_failures"].append(int(self.solver_failures))
        b["solver_status"].append(str(self.last_solver_status))
        b["planning_failures"].append(int(self.planning_failures))
        b["planning_status"].append(str(self.last_planning_status))

        self._step_counter += 1

    def save_log(self, filepath: str | Path | None = None) -> Path | None:
        """Write buffered flight telemetry to a compressed .npz archive."""
        if getattr(self, "_log_saved", True) or not getattr(self, "_buffers", {}).get("tick"):
            return None
        self._capture_sensor_telemetry()
        if filepath is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            mode = "real" if self._metadata.get("real_time") else "sim"
            filepath = self._log_dir / f"flight_{mode}_{stamp}.npz"
        else:
            filepath = Path(filepath)

        payload: dict[str, NDArray] = {}
        for key, values in self._buffers.items():
            payload[key] = np.asarray(values)
        for key, value in self._metadata.items():
            payload[f"meta_{key}"] = np.asarray(value)

        payload["num_route_snapshots"] = np.asarray(len(self._route_snapshots), dtype=np.int32)
        for idx, snap in enumerate(self._route_snapshots):
            payload[f"route_snap_{idx}"] = snap

        for stream, samples in self._sensor_streams.items():
            fields = (
                *STREAM_FIELDS[stream],
                "stamp_s",
                "receive_time",
                "receive_unix_s",
                "sequence",
                "valid",
                "frame_id",
                "child_frame_id",
            )
            for field in fields:
                if samples:
                    values = np.asarray([sample[field] for sample in samples])
                elif field in STREAM_FIELDS[stream]:
                    values = np.empty((0, 4 if field == "quat" else 3))
                else:
                    dtype = (
                        str if field.endswith("frame_id") else (bool if field == "valid" else float)
                    )
                    values = np.empty(0, dtype=dtype)
                payload[f"{stream}_stream_{field}"] = values

        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(filepath, **payload)
        self._log_saved = True
        logger.info("Saved flight log (%d ticks) to %s", len(self._buffers["tick"]), filepath)
        return filepath
