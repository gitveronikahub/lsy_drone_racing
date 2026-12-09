"""Verify optimized progress and command-interface compatibility of acceleration MPCC."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lsy_drone_racing.control.acceleration_mpcc import MPCCController
from lsy_drone_racing.control.acceleration_mpcc_acados import ContouringSettings
from lsy_drone_racing.utils import load_config, load_controller

if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.fixture
def controller() -> MPCCController:
    config = load_config(Path(__file__).parents[2] / "config/level2.toml")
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
