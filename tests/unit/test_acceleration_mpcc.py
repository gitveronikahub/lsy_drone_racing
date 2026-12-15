"""Verify optimized progress and command-interface compatibility of acceleration MPCC."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lsy_drone_racing.control.acceleration_mpcc import MPCCController
from lsy_drone_racing.control.acceleration_mpcc_acados import ContouringSettings
from lsy_drone_racing.utils import load_config, load_controller

if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.fixture
def controller(tmp_path: Path) -> MPCCController:
    config = load_config(Path(__file__).parents[2] / "config/level2.toml")
    config.controller.log_dir = str(tmp_path / "flight_logs")
    obs = dict(
        pos=np.array([-0.8, 0.0, 1.0]),
        vel=np.zeros(3),
        quat=np.array([0.0, 0.0, 0.0, 1.0]),
        ang_vel=np.zeros(3),
        n_gates_passed=np.asarray(0),
        gate_sequence=np.array([0]),
        gate_sequence_direction=np.array([1]),
        gates_pos=np.array([[0.0, 0.0, 1.0]]),
        gates_quat=np.array([[0.0, 0.0, 0.0, 1.0]]),
        gates_visited=np.ones(1, dtype=bool),
        obstacles_pos=np.empty((0, 3)),
        obstacles_visited=np.empty(0, dtype=bool),
    )
    result = MPCCController(obs, {}, config)
    result.test_observation = obs
    return result


def straight_solve(controller: MPCCController, end: float = 3.0) -> tuple[NDArray, NDArray]:
    solver = controller._contouring_solver
    n = controller._horizon_steps
    state = np.r_[controller.test_observation["pos"], np.zeros(10)]
    progress = np.minimum(end, np.linspace(0.03, 0.6, n))
    position = np.tile(state[:3], (n, 1))
    position[:, 0] += progress
    return solver.solve(
        state,
        progress,
        position,
        np.tile(np.eye(3), (n, 1, 1)),
        np.tile([0.2, 0.03, 0.03], (n, 1)),
        np.full(n, 6.5),
        end,
        np.zeros((n, solver.planes, 3)),
        np.full((n, solver.planes), -1e6),
        np.ones((n, solver.planes)),
        np.full((n, 3), -15.4),
        np.full((n, 3), 15.4),
        np.zeros((n, 5)),
    )


def test_entry_point_selects_acceleration_variant():
    entry = Path(__file__).parents[2] / "lsy_drone_racing/control/mpcc++.py"
    assert issubclass(load_controller(entry), MPCCController)


def test_model_and_first_command_slew_match_state_pipeline(controller: MPCCController):
    contour, tracking = controller._contouring_solver, controller._qp_solver
    np.testing.assert_array_equal(contour._a[:12, :12], tracking._a)
    np.testing.assert_array_equal(contour._b[:12, :3], tracking._b[:, :3])
    states, control = straight_solve(controller)
    assert contour.stats()["success"], contour.stats()
    assert np.all(np.diff(states[:, 12]) >= -1e-6)
    assert np.max(np.abs(control[0, :3])) <= 1.4 * 120 * 0.02 + 1e-4
    assert np.all(np.abs(np.diff(control[:, :3], axis=0)) <= 45 * 0.06 + 1e-4)
    np.testing.assert_allclose(states[1:, 12], np.cumsum(control[:, 3]) * 0.06, atol=1e-7)


def test_progress_reward_changes_physical_and_virtual_motion(controller: MPCCController):
    solver = controller._contouring_solver
    solver._settings = replace(solver._settings, progress_speed=1.0)
    slow_states, slow = straight_solve(controller)
    assert solver.stats()["success"]
    solver._settings = replace(solver._settings, progress_speed=6.5)
    fast_states, fast = straight_solve(controller)
    assert solver.stats()["success"]
    assert fast_states[-1, 12] > slow_states[-1, 12] + 0.05
    assert fast_states[-1, 0] > slow_states[-1, 0] + 0.02
    assert fast[:, 0].sum() > slow[:, 0].sum()


def test_progress_cannot_run_past_checked_route_end(controller: MPCCController):
    states, control = straight_solve(controller, end=0.15)
    assert controller._contouring_solver.stats()["success"]
    assert np.max(states[:, 12]) <= 0.15 + 1e-5
    assert np.all(control[:, 3] >= -1e-5)
    # There is no centerline terminal equality: lag/contour error remains a cost and tube.
    assert np.linalg.norm(states[-1, :3] - np.array([-0.65, 0, 1])) > 0.001


def test_qp_failure_recovers_with_tracking_before_braking(
    controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    def unavailable(*args: object, **kwargs: object) -> tuple:
        raise RuntimeError("injected contouring failure")

    monkeypatch.setattr(controller._contouring_solver, "solve", unavailable)
    action = controller.compute_control(controller.test_observation)
    assert controller.qp_failures == 1
    assert controller.tracking_recoveries == 1
    assert controller.braking_commands == 0
    assert "tracking recovery" in controller.last_solver_status
    assert np.isfinite(action).all()
    assert action[6] > 0
    assert np.max(np.abs(action[6:9])) <= 120 * 0.02 + 1e-6


@pytest.mark.parametrize("corruption", ["state", "input"])
def test_rejects_nonfinite_native_predictions(
    controller: MPCCController, monkeypatch: pytest.MonkeyPatch, corruption: str
):
    solver = controller._contouring_solver
    original = solver._solver.get_flat

    def invalid(field: str) -> NDArray:
        value = original(field)
        if field == ("x" if corruption == "state" else "u"):
            value[0] = np.nan
        return value

    monkeypatch.setattr(solver._solver, "get_flat", invalid)
    straight_solve(controller)
    assert not solver.stats()["success"]


@pytest.mark.parametrize(
    "key,value",
    [("lag_limit", 0), ("gate_width", 0.09), ("iterations", 1.5), ("progress_speed", np.nan)],
)
def test_invalid_contouring_settings_fail_early(key: str, value: float):
    with pytest.raises(ValueError):
        ContouringSettings.from_config({f"mpcc_{key}": value})


def test_map_replan_and_reset_clear_old_progress_predictions(controller: MPCCController):
    obs = controller.test_observation
    controller.compute_control(obs)
    assert controller._contouring_warm is not None
    native = controller._contouring_solver._solver
    controller._replan(obs)
    assert controller._contouring_warm is None
    assert controller._contouring_solver._solver is native
    controller.reset()
    controller.compute_control(obs)
    assert controller.qp_failures == 0
    assert controller._contouring_warm is not None


def test_takeoff_optimizes_translation_and_climb_together(controller: MPCCController):
    obs = controller.test_observation
    obs["pos"][2] = 0.04
    controller.reset()
    action = controller.compute_control(obs)
    assert action[6] > 0.1
    assert action[8] > 0.1
    np.testing.assert_array_equal(action[:3], obs["pos"].astype(np.float32))
    np.testing.assert_array_equal(action[3:6], obs["vel"].astype(np.float32))


def test_flight_archive_records_optimized_reference_and_owned_arrays(
    controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    from scripts.replay_log import get_time_axis, load_flight_log

    controls = []
    solve = controller._contouring_solver.solve

    def capture(*args: object, **kwargs: object) -> tuple:
        states, control = solve(*args, **kwargs)
        controls.append(control.copy())
        return states, control

    monkeypatch.setattr(controller._contouring_solver, "solve", capture)
    obs = controller.test_observation
    action = controller.compute_control(obs)
    expected_pos = obs["pos"].copy()
    expected_ref, frames, _ = controller._path_geometry(controller.predicted_progress[:1])
    expected_velocity = frames[0, 0] * controls[-1][0, 3]
    assert np.linalg.norm(controller._buffers["ref_vel"][0]) > 0
    np.testing.assert_allclose(controller._buffers["ref_pos"][0], expected_ref[0], atol=1e-6)
    np.testing.assert_allclose(controller._buffers["ref_vel"][0], expected_velocity, atol=1e-6)
    obs["pos"][:] += 0.001
    controller.compute_control(obs)
    assert len(controller._route_snapshots) == 1
    path = controller.save_log()
    assert path is not None
    data, snapshots = load_flight_log(path)
    assert len(snapshots) == 1
    for key in controller._buffers:
        assert len(data[key]) == 2, key
        assert not data[key].dtype.hasobject, key
    np.testing.assert_allclose(data["pos"][0], expected_pos, atol=1e-6)
    np.testing.assert_array_equal(data["action"][0], action)
    np.testing.assert_array_equal(data["command"][0], action[6:9])
    assert data["predicted_positions"].shape == (2, controller._horizon_steps, 3)
    assert data["predicted_progress"].shape == (2, controller._horizon_steps)
    assert np.all(data["mpcc_prediction_valid"])
    np.testing.assert_allclose(get_time_axis(data)[0], [0, controller._dt])
    assert controller.save_log() is None


def test_failed_contouring_step_does_not_log_previous_progress(
    controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    obs = controller.test_observation
    controller.compute_control(obs)

    def unavailable(*args: object, **kwargs: object) -> tuple:
        raise RuntimeError("injected logging recovery")

    monkeypatch.setattr(controller._contouring_solver, "solve", unavailable)
    controller.compute_control(obs)
    path = controller.save_log()
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["mpcc_prediction_valid"], [True, False])
        assert np.isfinite(data["predicted_progress"][0]).all()
        assert np.isnan(data["predicted_progress"][1]).all()
        assert np.isnan(data["progress_speed"][1])
        assert data["tracking_recoveries"][-1] == 1
        assert "tracking recovery" in data["solver_status"][-1]
        np.testing.assert_allclose(data["mpc_acc"][-1], controller._last_mpc_acc)


def test_episode_reset_and_close_save_separate_archives(controller: MPCCController):
    obs = controller.test_observation
    callback = controller._log_exit_callback
    controller.compute_control(obs)
    controller.episode_callback()
    controller.compute_control(obs)
    assert controller._log_exit_callback is callback
    assert len(controller._buffers["tick"]) == 1
    controller.close()
    controller.close()
    paths = list(controller._log_dir.glob("flight_sim_*.npz"))
    assert len(paths) == 2
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["tick"], [0])


def test_log_write_can_retry_after_io_failure(
    controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    controller.compute_control(controller.test_observation)
    original = np.savez_compressed

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("injected disk error")

    monkeypatch.setattr(np, "savez_compressed", unavailable)
    with pytest.raises(OSError, match="injected disk error"):
        controller.save_log()
    assert not controller._log_saved
    monkeypatch.setattr(np, "savez_compressed", original)
    assert controller.save_log().is_file()


def test_logging_can_be_disabled_without_changing_command(controller: MPCCController):
    obs = controller.test_observation
    logged_action = controller.compute_control(obs)
    controller.reset()
    controller._config.controller.log_enabled = False
    np.testing.assert_array_equal(controller.compute_control(obs), logged_action)
    assert not controller._buffers["tick"]
    assert controller.save_log() is None


def test_state_pipeline_uses_same_archive_schema(controller: MPCCController):
    from lsy_drone_racing.control.state_controller_main import StateController

    state = StateController(controller.test_observation, {"real_time": True}, controller._config)
    state.compute_control(controller.test_observation)
    state.close()
    paths = list(state._log_dir.glob("flight_real_*.npz"))
    assert len(paths) == 1
    with np.load(paths[0], allow_pickle=False) as data:
        assert bool(data["meta_real_time"])
        assert str(data["meta_controller"]) == "StateController"
        assert data["predicted_positions"].shape == (1, state._horizon_steps, 3)
        assert "predicted_progress" not in data


def test_sim_interrupt_flushes_log_before_environment_close(
    controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    from scripts import sim

    closed = []

    def interrupt(action: NDArray) -> None:
        raise KeyboardInterrupt

    def close() -> None:
        assert len(list(controller._log_dir.glob("*.npz"))) == 1
        closed.append(True)

    env = SimpleNamespace(
        reset=lambda: (controller.test_observation, {}), step=interrupt, close=close
    )
    monkeypatch.setattr(sim.gymnasium, "make", lambda *a, **k: env)
    monkeypatch.setattr(sim, "JaxToNumpy", lambda env: env)
    monkeypatch.setattr(sim, "load_controller", lambda path: lambda *a: controller)
    with pytest.raises(KeyboardInterrupt):
        sim.simulate(config="level2.toml", render=False)
    assert closed == [True]


def test_report_includes_gate_passed_on_final_environment_step(
    controller: MPCCController, capsys: pytest.CaptureFixture
):
    from scripts.replay_log import load_flight_log, print_evaluation

    obs = controller.test_observation
    action = controller.compute_control(obs)
    final_obs = {**obs, "n_gates_passed": np.asarray(1)}
    controller.step_callback(action, final_obs, 0.0, True, False, {})
    path = controller.save_log()
    data, _ = load_flight_log(path)
    print_evaluation(path, data)
    assert "Gates Passed   : 1 / 1" in capsys.readouterr().out
    assert bool(data["meta_terminated"])
    assert not bool(data["meta_truncated"])


def test_native_mocap_stream_survives_between_ticks_and_close(controller: MPCCController):
    from lsy_drone_racing.utils.sensor_telemetry import SensorTelemetryBuffer
    from scripts.replay_log import load_flight_log, plot_sensor_telemetry, sensor_stream_diagnostics

    source = SensorTelemetryBuffer()
    position = np.array([0.1, 0.2, 1.0])
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    for i, stamp in enumerate((0, 5_000_000, 5_000_000, 40_000_000)):
        header = SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=stamp), frame_id="world")
        source.append("mocap", header, (position + i * 0.001, quat), "cf1")
    position[:] = 99  # The logger owns its raw samples independently of callback memory.
    obs = controller.test_observation
    action = controller.compute_control(obs, {"sensor_telemetry": source})
    header = SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=45_000_000), frame_id="world")
    source.append("estimator_pose", header, (np.array([0.104, 0.204, 1.004]), quat))
    source.append("estimator_twist", header, (np.zeros(3), np.zeros(3)))
    controller.step_callback(action, obs, 0.0, False, False, {"sensor_telemetry": source})
    source.append("mocap", header, (np.array([np.nan, 0.2, 1.0]), quat), "cf1")
    source.error = "test receiver error"
    controller.close()  # Includes the message received after the final controller callback.
    path = next(controller._log_dir.glob("*.npz"))
    data, _ = load_flight_log(path)
    assert len(data["tick"]) == 1
    assert len(data["mocap_stream_pos"]) == 5
    assert len(data["estimator_pose_stream_pos"]) == 1
    assert data["estimator_twist_stream_vel"].shape == (1, 3)
    np.testing.assert_array_equal(data["mocap_stream_sequence"], np.arange(1, 6))
    np.testing.assert_allclose(data["mocap_stream_pos"][0], [0.1, 0.2, 1.0])
    assert np.isnan(data["mocap_stream_pos"][-1, 0])
    assert not data["mocap_stream_valid"][-1]
    assert data["mocap_sequence"][0] == 4
    assert data["mocap_age_s"][0] >= 0
    assert np.isnan(data["estimator_pose_age_s"][0])
    assert str(data["meta_sensor_capture_error"]) == "test receiver error"
    stats = sensor_stream_diagnostics(data, "mocap")
    assert stats["duplicate_stamps"] == 1
    assert stats["source_gaps"] == 1
    assert stats["invalid_samples"] == 1
    assert all(not array.dtype.hasobject for array in data.values())
    import matplotlib.pyplot as plt

    plot_sensor_telemetry(data)
    plt.gcf().savefig(controller._log_dir / "sensor-diagnostics.png")
    plt.close("all")


def test_simulation_marks_raw_mocap_unavailable(controller: MPCCController):
    controller.compute_control(controller.test_observation)
    path = controller.save_log()
    with np.load(path, allow_pickle=False) as data:
        assert np.isnan(data["mocap_pos"]).all()
        assert np.isnan(data["mocap_age_s"]).all()
        assert not data["mocap_valid"].any()
        assert data["mocap_stream_pos"].shape == (0, 3)
