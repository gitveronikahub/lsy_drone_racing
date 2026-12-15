"""Capture raw mocap and estimator messages without changing controller observations."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Source stamps use the publisher's ROS clock; receive_time uses local perf_counter.
STREAM_FIELDS = {
    "mocap": ("pos", "quat"),
    "estimator_pose": ("pos", "quat"),
    "estimator_twist": ("vel", "ang_vel"),
}


class SensorTelemetryBuffer:
    """Keep every received sample, including invalid values, until the logger drains it."""

    def __init__(self) -> None:
        """Create buffers shared by the ROS callback thread and the flight logger."""
        self._lock = threading.Lock()
        self._pending = {stream: [] for stream in STREAM_FIELDS}
        self._latest: dict[str, dict] = {}
        self._counts = {stream: 0 for stream in STREAM_FIELDS}
        self.error = ""

    def append(
        self, stream: str, header: Any, values: tuple[NDArray, NDArray], child_frame_id: str = ""
    ) -> None:
        """Copy a sample and both clocks before returning from its ROS callback."""
        received = time.perf_counter()
        unix_time = time.time()
        stamp = float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9
        sample = {
            "stamp_s": stamp,
            "receive_time": received,
            "receive_unix_s": unix_time,
            "frame_id": str(header.frame_id),
            "child_frame_id": child_frame_id,
        }
        for field, value in zip(STREAM_FIELDS[stream], values):
            sample[field] = np.asarray(value, dtype=np.float64).copy()
        sample["valid"] = all(np.isfinite(value).all() for value in values)
        if "quat" in sample:
            sample["valid"] &= np.linalg.norm(sample["quat"]) > 1e-8
        with self._lock:
            self._counts[stream] += 1
            sample["sequence"] = self._counts[stream]
            self._pending[stream].append(sample)
            self._latest[stream] = sample

    def clear(self) -> None:
        """Discard preflight history while keeping the most recent sample available."""
        with self._lock:
            self._pending = {stream: [] for stream in STREAM_FIELDS}

    def drain(self) -> tuple[dict[str, list[dict]], dict[str, dict]]:
        """Transfer pending messages once, with a consistent latest-sample snapshot."""
        with self._lock:
            pending = self._pending
            self._pending = {stream: [] for stream in STREAM_FIELDS}
            return pending, dict(self._latest)


class RosSensorTelemetry(SensorTelemetryBuffer):
    """Receive the drone's raw TF, estimated pose, and estimated twist on a ROS thread."""

    def __init__(self, drone_name: str):
        """Subscribe before flight; defer ROS imports so offline tools remain usable."""
        super().__init__()
        import rclpy
        from geometry_msgs.msg import PoseStamped, TwistStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
        from tf2_msgs.msg import TFMessage

        self._drone_name = drone_name
        self._stop = threading.Event()
        self._node = rclpy.create_node("flight_telemetry_" + uuid4().hex)
        self._executor = SingleThreadedExecutor(context=self._node.context)
        self._executor.add_node(self._node)
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=200,
        )
        try:
            self._node.create_subscription(TFMessage, "/tf", self._tf_callback, qos)
            self._node.create_subscription(
                PoseStamped, f"/drones/{drone_name}/estimate/pose", self._pose_callback, qos
            )
            self._node.create_subscription(
                TwistStamped, f"/drones/{drone_name}/estimate/twist", self._twist_callback, qos
            )
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        except BaseException:
            self._executor.shutdown()
            self._node.destroy_node()
            raise

    def _spin(self) -> None:
        try:
            while not self._stop.is_set() and self._node.context.ok():
                self._executor.spin_once(timeout_sec=0.05)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"

    def _tf_callback(self, msg: Any) -> None:
        for transform in msg.transforms:
            if transform.child_frame_id.split("/")[-1] != self._drone_name:
                continue
            pos, quat = transform.transform.translation, transform.transform.rotation
            self.append(
                "mocap",
                transform.header,
                (np.array([pos.x, pos.y, pos.z]), np.array([quat.x, quat.y, quat.z, quat.w])),
                str(transform.child_frame_id),
            )

    def _pose_callback(self, msg: Any) -> None:
        pos, quat = msg.pose.position, msg.pose.orientation
        self.append(
            "estimator_pose",
            msg.header,
            (np.array([pos.x, pos.y, pos.z]), np.array([quat.x, quat.y, quat.z, quat.w])),
        )

    def _twist_callback(self, msg: Any) -> None:
        vel, angular = msg.twist.linear, msg.twist.angular
        self.append(
            "estimator_twist",
            msg.header,
            (np.array([vel.x, vel.y, vel.z]), np.array([angular.x, angular.y, angular.z])),
        )

    def close(self) -> None:
        """Stop callbacks and release ROS resources without stopping the global ROS context."""
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._executor.shutdown(timeout_sec=1.0)
        self._node.destroy_node()
