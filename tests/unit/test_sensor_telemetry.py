"""Exercise raw-message collection and diagnostics without ROS or live hardware."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lsy_drone_racing.utils.sensor_telemetry import RosSensorTelemetry, SensorTelemetryBuffer
from scripts.replay_log import matched_sensor_residuals, sensor_stream_diagnostics


def test_ros_callbacks_keep_raw_pose_and_estimated_twist_separate():
    source = RosSensorTelemetry.__new__(RosSensorTelemetry)
    SensorTelemetryBuffer.__init__(source)
    source._drone_name = "cf1"
    header = SimpleNamespace(stamp=SimpleNamespace(sec=500, nanosec=123), frame_id="world")
    pos = SimpleNamespace(x=1.0, y=2.0, z=3.0)
    quat = SimpleNamespace(x=0.1, y=0.2, z=0.3, w=0.9)
    transform = SimpleNamespace(
        child_frame_id="vicon/cf1",
        header=header,
        transform=SimpleNamespace(translation=pos, rotation=quat),
    )
    other = SimpleNamespace(child_frame_id="gate1")
    source._tf_callback(SimpleNamespace(transforms=[other, transform]))
    source._pose_callback(
        SimpleNamespace(header=header, pose=SimpleNamespace(position=pos, orientation=quat))
    )
    source._twist_callback(
        SimpleNamespace(header=header, twist=SimpleNamespace(linear=pos, angular=pos))
    )
    pending, latest = source.drain()
    assert set(latest) == {"mocap", "estimator_pose", "estimator_twist"}
    np.testing.assert_array_equal(pending["mocap"][0]["quat"], [0.1, 0.2, 0.3, 0.9])
    assert pending["mocap"][0]["child_frame_id"] == "vicon/cf1"
    assert pending["mocap"][0]["stamp_s"] == 500 + 123e-9
    assert pending["mocap"][0]["receive_time"] > 0
    assert pending["mocap"][0]["receive_unix_s"] > 0
    assert len(pending["estimator_twist"]) == 1
    empty, last = source.drain()
    assert all(not samples for samples in empty.values())
    assert last["mocap"]["sequence"] == 1
    source.clear()
    assert source.drain()[1]["mocap"]["sequence"] == 1


def test_raw_outliers_and_invalid_quaternions_are_preserved():
    source = SensorTelemetryBuffer()
    header = SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0), frame_id="world")
    source.append("mocap", header, (np.array([100.0, -50.0, np.nan]), np.zeros(4)))
    pending, _ = source.drain()
    sample = pending["mocap"][0]
    assert not sample["valid"]
    assert sample["pos"][0] == 100
    assert np.isnan(sample["pos"][2])
    np.testing.assert_array_equal(sample["quat"], np.zeros(4))


def test_residuals_require_matching_frames_and_nearby_receipts():
    data = {
        "meta_dt": np.asarray(0.02),
        "mocap_stream_receive_time": np.array([1.0, 1.005, 2.0]),
        "estimator_pose_stream_receive_time": np.array([1.001, 1.006]),
        "mocap_stream_frame_id": np.array(["world", "other", "world"]),
        "estimator_pose_stream_frame_id": np.array(["world", "world"]),
        "mocap_stream_pos": np.array([[1.1, 0, 0], [1, 0, 0], [1, 0, 0]]),
        "estimator_pose_stream_pos": np.array([[1, 0, 0], [1, 0, 0]]),
        "mocap_stream_valid": np.ones(3, dtype=bool),
        "estimator_pose_stream_valid": np.ones(2, dtype=bool),
    }
    times, residual = matched_sensor_residuals(data)
    np.testing.assert_allclose(times, [1.0])
    np.testing.assert_allclose(residual, [[0.1, 0, 0]])


def test_stream_diagnostics_reports_timestamp_regression():
    data = {
        "mocap_stream_stamp_s": np.array([1.0, 1.005, 1.002]),
        "mocap_stream_receive_time": np.array([10.0, 10.005, 10.010]),
        "mocap_stream_valid": np.ones(3, dtype=bool),
    }
    stats = sensor_stream_diagnostics(data, "mocap")
    assert stats["samples"] == 3
    assert stats["backwards_stamps"] == 1
    assert stats["duplicate_stamps"] == 0
    assert sensor_stream_diagnostics({}, "mocap") == {"samples": 0}


def test_ros_receiver_subscribes_to_actual_topics_and_closes(monkeypatch: pytest.MonkeyPatch):
    import sys
    from unittest.mock import MagicMock

    node = MagicMock()
    node.context.ok.return_value = False
    ros = SimpleNamespace(create_node=lambda name: node)
    executor = MagicMock()
    modules = {
        "rclpy": ros,
        "rclpy.executors": SimpleNamespace(SingleThreadedExecutor=lambda **kw: executor),
        "rclpy.qos": SimpleNamespace(
            QoSProfile=lambda **kw: kw,
            QoSHistoryPolicy=SimpleNamespace(KEEP_LAST=1),
            QoSReliabilityPolicy=SimpleNamespace(BEST_EFFORT=2),
        ),
        "geometry_msgs.msg": SimpleNamespace(PoseStamped=object, TwistStamped=object),
        "tf2_msgs.msg": SimpleNamespace(TFMessage=object),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    source = RosSensorTelemetry("cf12")
    topics = [call.args[1] for call in node.create_subscription.call_args_list]
    assert topics == ["/tf", "/drones/cf12/estimate/pose", "/drones/cf12/estimate/twist"]
    source.close()
    assert not source._thread.is_alive()
    executor.shutdown.assert_called_once()
    node.destroy_node.assert_called_once()


def test_real_environment_attaches_receiver_and_cleans_up_after_radio_error(
    monkeypatch: pytest.MonkeyPatch,
):
    import importlib.util
    import sys
    from pathlib import Path
    from unittest.mock import MagicMock

    # Load the actual environment while replacing deployment-only dependencies.
    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "drone_estimators.ros", SimpleNamespace(ROSConnector=object))
    monkeypatch.setitem(
        sys.modules, "lsy_drone_racing.utils.crazyflie", SimpleNamespace(Crazyflie=object)
    )
    path = Path(__file__).parents[2] / "lsy_drone_racing/envs/real_race_env.py"
    spec = importlib.util.spec_from_file_location("sensor_env_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    source = MagicMock()
    monkeypatch.setattr(module, "RosSensorTelemetry", lambda name: source)
    env = module.RealRaceCoreEnv.__new__(module.RealRaceCoreEnv)
    env._sensor_telemetry = None
    env._ros_connector = MagicMock()
    env._ros_connector.est_pos = {"cf1": np.zeros(3)}
    env.drone_name, env.drone_names = "cf1", ["cf1"]
    env.data = MagicMock()
    env.data.taken_off = False
    env.randomize_track = False
    env.drone = MagicMock()
    env.obs = lambda: {"pos": np.zeros((1, 3))}
    _, info = env._reset(
        options={
            "real_track_objects": False,
            "check_race_track": False,
            "check_drone_start_pos": False,
        }
    )
    assert info["sensor_telemetry"] is source
    source.clear.assert_called_once()
    env.drone.connect.assert_called_once_with(timeout=10.0)
    env.drone.close.side_effect = RuntimeError("radio error")
    with pytest.raises(RuntimeError, match="radio error"):
        env.close()
    env._ros_connector.close.assert_called_once()
    source.close.assert_called_once()
