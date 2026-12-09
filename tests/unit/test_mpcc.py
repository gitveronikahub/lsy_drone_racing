"""Regression checks for the paper formulation and its native acados implementation."""

from pathlib import Path
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest
from crazyflow.control import parametrize
from crazyflow.control.mellinger import body_rate2force_torque
from crazyflow.dynamics import load_params

from lsy_drone_racing.control.mpcc import MPCCController
from lsy_drone_racing.control.mpcc_acados import MPCCSettings
from lsy_drone_racing.control.mpcc_model import PolynomialResidual, QuadrotorModel
from lsy_drone_racing.control.mpcc_path import ContouringPath
from lsy_drone_racing.control.state_controller_planner import LocalTrackPlanner
from lsy_drone_racing.utils import load_config, load_controller


@pytest.fixture(scope="module")
def physical() -> QuadrotorModel:
    return QuadrotorModel(load_params("first_principles", "cf21B_500"))


@pytest.fixture
def native_controller() -> MPCCController:
    config = load_config(Path(__file__).parents[2] / "config/level2.toml")
    config.controller.mpcc_path_samples = 32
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
    controller = MPCCController(obs, {}, config)
    controller.test_observation = obs
    return controller


def test_hover_and_rotor_torque_match_drone_calibration(physical: QuadrotorModel):
    state = physical.hover.copy()
    np.testing.assert_allclose(physical.dynamics(state, np.zeros(5)), 0, atol=1e-8)
    state[13] += 0.01
    state[18] += 0.01
    derivative = np.asarray(physical.dynamics(state, np.zeros(5))).ravel()
    # cf21B rotor 0 has negative x/y lever arms and negative yaw spin direction.
    assert np.all(derivative[10:13] < 0)
    assert derivative[5] > 0
    np.testing.assert_allclose(
        derivative[10:12], -0.01 * 0.035355 / np.diag(physical.inertia)[:2], atol=1e-10
    )
    assert derivative[5] == pytest.approx(0.01 / physical.mass)


def test_fitted_constant_residual_changes_terminal_equilibrium():
    residual = PolynomialResidual(fx=np.array([0, 0, 1e-10, 0]), tx=np.array([0, 1e-12, 0]))
    model = QuadrotorModel(load_params("first_principles", "cf21B_500"), residual)
    np.testing.assert_allclose(model.dynamics(model.hover, np.zeros(5)), 0, atol=1e-6)
    assert np.linalg.norm(model.hover[6:8]) > 0.001
    assert np.ptp(model.hover[13:17]) > 0.001


def test_motor_drag_and_gyroscopic_prediction_match_physics(physical: QuadrotorModel):
    from crazyflow.dynamics.first_principles import dynamics
    from scipy.spatial.transform import Rotation

    params = load_params("first_principles", "cf21B_500")
    state = physical.hover.copy()
    state[3:6] = [2, -1, 0.3]
    state[6:10] = Rotation.from_euler("xyz", [0.3, -0.2, 0.1]).as_quat()
    state[10:13] = [0.5, -0.2, 0.3]
    state[22:25] = [0.3, -0.4, 0.2]
    state[25] = 1.1
    state[13:17], state[18:22] = [0.09, 0.11, 0.12, 0.10], [0.13, 0.10, 0.08, 0.12]
    c, b, a = params["rpm2thrust"]
    actual_rpm = (-b + np.sqrt(b**2 + 4 * a * (state[13:17] - c))) / (2 * a)
    command_rpm = (-b + np.sqrt(b**2 + 4 * a * (state[18:22] - c))) / (2 * a)
    names = (
        "mass",
        "L",
        "prop_inertia",
        "gravity_vec",
        "J",
        "J_inv",
        "rpm2thrust",
        "rpm2torque",
        "mixing_matrix",
        "drag_matrix",
        "rotor_dyn_coef",
    )
    result = dynamics(
        state[:3],
        state[6:10],
        state[3:6],
        state[10:13],
        command_rpm,
        actual_rpm,
        dist_f=state[22:25] * physical.mass / state[25],
        **{name: params[name] if name != "mass" else params[name] / state[25] for name in names},
    )
    expected = np.r_[
        result[0],
        result[2],
        result[1],
        result[3],
        (b + 2 * a * actual_rpm) * result[4],
        0,
        np.zeros(4),
        np.zeros(4),
    ]
    np.testing.assert_allclose(
        np.asarray(physical.dynamics(state, np.zeros(5))).ravel(), expected, atol=1e-10
    )
    # A held command changes actual force gradually rather than instantaneously.
    next_force = np.asarray(physical.rotor_step(state[13:17], state[18:22], 0.02)).ravel()
    assert np.all((next_force - state[13:17]) * (state[18:22] - next_force) > 0)


@pytest.mark.parametrize("yaw", [0.0, 0.7])
def test_rounded_box_planes_preserve_twelve_centimetre_clearance(yaw: float):
    from scipy.spatial.transform import Rotation

    planner = LocalTrackPlanner(np.full(3, -5.0), np.full(3, 5.0))
    rotation = Rotation.from_euler("z", yaw).as_matrix()
    planner.obstacles = np.empty((0, 3))
    planner.pole_radii = np.empty(0)
    planner.box_centres = np.zeros((1, 3))
    planner.box_rotations = rotation[None]
    planner.box_sizes = np.full((1, 3), 0.1)
    safe = np.array([0.19, 0.19, 0]) @ rotation.T
    unsafe = np.array([0.18, 0.18, 0]) @ rotation.T
    assert planner.clear_spherical_segments(safe, safe)[0]
    assert not planner.clear_spherical_segments(unsafe, unsafe)[0]
    assert np.max(np.abs(safe @ rotation) - 0.1) < 0.12
    _, normal, offset = planner.separating_planes(safe[None], rounded_boxes=True)
    assert (normal @ safe >= offset).all()
    assert (normal @ unsafe < offset).all()
    # Safe endpoints do not suffice: the swept segment still intersects the buffer.
    start, end = np.array([[-0.25, 0.2, 0], [0.25, 0.2, 0]]) @ rotation.T
    assert planner.clear_spherical_segments(start, start)[0]
    assert planner.clear_spherical_segments(end, end)[0]
    assert not planner.clear_spherical_segments(start, end)[0]


@pytest.mark.parametrize("end_x", [0.0, 1.0], ids=["blocked-runout", "clear-runout"])
def test_spline_repair_retains_the_mpc_pole_margin(physical: QuadrotorModel, end_x: float):
    planner = LocalTrackPlanner(np.full(3, -5.0), np.full(3, 5.0))
    planner.obstacles = np.array([[0.0, 0.0, 1.55]])
    planner.pole_radii = np.array([0.19])
    planner.box_centres = planner.box_sizes = np.empty((0, 3))
    planner.box_rotations = np.empty((0, 3, 3))
    distance = np.linspace(0, 1 + end_x, 101)
    trajectory = SimpleNamespace(
        distance=distance,
        source_distance=distance,
        positions=np.column_stack((distance - 1, np.full(101, 0.195), np.ones(101))),
    )
    # This reference clears the planner's 19 cm buffer, but intersects MPC's
    # additional 1.5 cm margin. A terminal point pinned to it would get stuck.
    original = ContouringPath(trajectory, planner, 32, np.empty(0), model=physical)
    repaired = ContouringPath(
        trajectory, planner, 32, np.empty(0), model=physical, pole_margin=0.015
    )
    grid = np.linspace(0, distance[-1], 2001)
    assert np.linalg.norm(original.position(grid)[:, :2], axis=1).min() < 0.205
    assert np.linalg.norm(repaired.position(grid)[:, :2], axis=1).min() > 0.205
    np.testing.assert_allclose(planner.pole_radii, [0.19])
    np.testing.assert_allclose(repaired.position(0), trajectory.positions[0], atol=2e-5)
    if end_x:
        np.testing.assert_allclose(
            repaired.position(distance[-1]), trajectory.positions[-1], atol=2e-5
        )
    else:
        assert np.linalg.norm(repaired.position(distance[-1]) - trajectory.positions[-1]) < 0.05


def test_zero_extra_obstacle_margins_are_valid():
    settings = MPCCSettings(pole_margin=0, frame_margin=0)
    assert settings.pole_margin == settings.frame_margin == 0


def test_online_mass_and_bias_fit_uses_acceleration_excitation():
    c = MPCCController.__new__(MPCCController)
    c._model = SimpleNamespace(gravity=np.array([0, 0, -9.81]), mass=0.0434)
    c._mass_scale, c._disturbance = 1.0, np.zeros(3)
    c._acceleration_covariance = np.diag([0.04, 0.25, 0.25, 0.25])
    c._dt = 0.02
    true_scale, true_bias = 1.12, np.array([0.2, -0.15, 0.1])
    for t in np.linspace(0, 15, 200):
        nominal = np.array([3 * np.sin(t), 2 * np.cos(t), 10 + np.sin(2 * t)])
        c._expected_acceleration = c._model.gravity + c._mass_scale * nominal + c._disturbance
        c._update_dynamics_estimate(c._model.gravity + true_scale * nominal + true_bias)
    assert c._mass_scale == pytest.approx(true_scale, abs=0.003)
    np.testing.assert_allclose(c._disturbance, true_bias, atol=0.02)
    assert c.estimated_mass == pytest.approx(0.0434 / true_scale, abs=0.0002)
    c._update_dynamics_estimate(np.full(3, 1000.0))
    assert 0.75 <= c._mass_scale <= 1.35
    assert np.max(abs(c._disturbance)) <= 3


def test_rk4_preserves_quaternion_and_integrates_progress(physical: QuadrotorModel):
    state = physical.hover.copy()
    state[:3] = [1, 2, 3]
    state[3:6] = [0.3, -0.2, 0.1]
    control = np.r_[np.zeros(4), 2.0]
    result = np.asarray(physical.discrete(0.05)(state, control)).ravel()
    assert np.linalg.norm(result[3:6]) < np.linalg.norm(state[3:6])
    np.testing.assert_allclose(result[:3], state[:3] + 0.05 * state[3:6], atol=2e-4)
    assert np.linalg.norm(result[6:10]) == pytest.approx(1.0, abs=1e-12)
    assert result[17] == pytest.approx(0.1)
    q = ca.MX.sym("q", 4)
    rotation = ca.Function("rotation", [q], [physical.rotation(q)])
    np.testing.assert_allclose(rotation(state[6:10]), rotation(-state[6:10]), atol=1e-12)


def test_polynomial_residual_fit_recovers_forces_and_torques():
    random = np.random.default_rng(123)
    residual = PolynomialResidual(
        fx=np.array([0.02, -0.001, 1e-10, 2e-11]),
        fy=np.array([0.03, -0.002, -1e-10, 3e-11]),
        fz=np.array([0.01, -0.001, 0.02, -0.002, 1e-11, -1e-11, 2e-12]),
        tx=np.array([0.001, 1e-12, 2e-13]),
        ty=np.array([0.002, -1e-12, 3e-13]),
        tz=np.array([0.001, -0.001]),
    )
    velocity = random.normal(size=(100, 3))
    rpm_squared = random.uniform(1e7, 1e8, 100)
    v, r = ca.MX.sym("v", 3), ca.MX.sym("r")
    function = ca.Function("residual", [v, r], [residual.expression(v, r)])
    targets = np.array(
        [np.asarray(function(vi, ri)).ravel() for vi, ri in zip(velocity, rpm_squared)]
    )
    fitted = PolynomialResidual.fit(velocity, rpm_squared, targets)
    actual = ca.Function("fitted", [v, r], [fitted.expression(v, r)])
    for vi, ri, expected in zip(velocity[:10], rpm_squared[:10], targets[:10]):
        np.testing.assert_allclose(np.asarray(actual(vi, ri)).ravel(), expected, atol=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"progress_weight": 0},
        {"gate_width": 0.2},
        {"path_samples": 4},
        {"iterations": 1.5},
        {"lag_weight": float("nan")},
        {"pole_margin": -0.001},
        {"frame_margin": float("nan")},
    ],
)
def test_invalid_settings_fail_early(kwargs: dict):
    with pytest.raises(ValueError):
        MPCCSettings(**kwargs)


@pytest.mark.parametrize("filename", ["mpcc.py", "mpcc++.py"])
def test_file_loader_finds_exactly_one_controller(filename: str):
    cls = load_controller(Path(__file__).parents[2] / "lsy_drone_racing/control" / filename)
    assert issubclass(cls, MPCCController) or cls.__name__ == "MPCCController"


def test_native_solve_makes_progress_and_satisfies_hard_constraints(
    native_controller: MPCCController,
):
    c = native_controller
    c._mpcc.reset()
    action = c.compute_control(c.test_observation)
    assert action.shape == (16,) and action.dtype == np.float32
    assert np.isfinite(action).all()
    assert np.linalg.norm(action[9:13]) == pytest.approx(1.0, abs=1e-6)
    assert c._mpcc._warm_x is not None, c.last_solver_status
    states, controls = c._mpcc._warm_x, c._mpcc._warm_u
    assert states[-1, 17] > 0.05
    assert np.min(np.diff(states[:, 17])) >= -1e-6
    progress = np.interp(states[1:, 17], c._trajectory.distance, c._trajectory.source_distance)
    planes = c._contouring_planes(c.test_observation, states[1:, :3], progress)
    parameters = c._mpcc.parameters(c._contouring_path, *planes)
    assert (
        c._mpcc._violation(states, controls, parameters, c._contouring_path.length)
        <= c._settings.feasibility_tolerance
    )
    # A moving horizon endpoint must retain forward speed across an upcoming gate.
    assert np.linalg.norm(states[-1, 3:6]) > 0.3


def test_compiled_validation_matches_physical_model(native_controller: MPCCController):
    from scipy.spatial.transform import Rotation

    c = native_controller
    state = c._model.hover.copy()
    state[:3], state[3:6] = [-0.5, 0.1, 1.0], [1.0, -0.3, 0.2]
    state[6:10] = Rotation.from_euler("xyz", [0.2, 0.1, -0.1]).as_quat()
    state[10:13] = [0.2, 0.3, -0.1]
    state[22:25], state[25] = [0.2, -0.3, 0.1], 1.1
    c._mpcc._model_parameters = state[22:].copy()
    control = np.array([0.2, -0.1, 0.1, -0.2, 1.5])
    np.testing.assert_allclose(
        c._mpcc.step(state, control),
        c._model.discrete(c._prediction_dt)(state, control),
        atol=1e-11,
        rtol=1e-11,
    )
    zero = np.zeros((c._horizon_steps, c._planes_per_stage))
    p = c._mpcc.parameters(c._contouring_path, np.zeros((*zero.shape, 3)), zero - 10, zero + 1)
    states = np.tile(state, (c._horizon_steps, 1))
    controls = np.tile(control, (c._horizon_steps, 1))
    actual = c._mpcc._batch_constraints(states.T, controls.T, p.T)
    expected = np.asarray(c._mpcc._constraints(state, control, p[0]))
    np.testing.assert_allclose(actual, np.tile(expected, c._horizon_steps), atol=1e-10)
    native = c._mpcc._ocp.model
    rhs = ca.Function("native_parameter_rhs", [native.x, native.u, native.p], [native.f_expl_expr])
    derivative = np.asarray(rhs(state[:22] / c._mpcc.state_scale[:22], control, p[0])).ravel()
    np.testing.assert_allclose(
        derivative * c._mpcc.state_scale[:22],
        np.asarray(c._model.dynamics(state, control)).ravel()[:22],
        atol=1e-11,
    )


def test_terminal_continuation_moves_and_stops_only_at_route_end(native_controller: MPCCController):
    c = native_controller
    path = c._contouring_path
    zeros = np.zeros((c._horizon_steps, c._planes_per_stage))
    parameters = c._mpcc.parameters(path, np.zeros((*zeros.shape, 3)), zeros - 1e3, zeros + 1)
    state = c._model.hover.copy()
    state[17] = path.length / 2
    state[:3] = path.position(state[17])
    continuation = path.terminal_spline(0.5)
    state[3:9] = continuation[:6]
    state[9] = np.sqrt(1 - np.sum(continuation[3:6] ** 2))
    state[10:17] = continuation[6:13]
    np.testing.assert_allclose(c._mpcc._terminal_tracking(state, parameters[0]), 0, atol=1e-8)
    assert np.linalg.norm(state[3:6]) > 0.3
    state[3:6] = 0
    assert (
        np.linalg.norm(np.asarray(c._mpcc._terminal_tracking(state, parameters[0])).ravel()[:3])
        > 0.3
    )
    state[17] = path.length
    state[:3] = path.position(path.length)
    state[3:17] = c._model.hover[3:17]
    np.testing.assert_allclose(c._mpcc._terminal_tracking(state, parameters[0]), 0, atol=1e-8)


def test_stopping_constraint_reserves_room_at_the_actual_route_end(
    native_controller: MPCCController,
):
    c = native_controller
    path = c._contouring_path
    zeros = np.zeros((c._horizon_steps, c._planes_per_stage))
    parameters = c._mpcc.parameters(path, np.zeros((*zeros.shape, 3)), zeros - 1e3, zeros + 1)
    state = c._model.hover.copy()
    state[17] = 0
    state[:3] = path.position(0)
    state[3] = 1.0
    assert float(c._mpcc._terminal(state, parameters[0])[-1]) > 0
    state[17] = path.length
    state[:3] = path.position(path.length)
    assert float(c._mpcc._terminal(state, parameters[0])[-1]) < 0
    state[3:6] = 0
    assert float(c._mpcc._terminal(state, parameters[0])[-1]) == pytest.approx(0)


def test_consecutive_native_updates_keep_accelerating(native_controller: MPCCController):
    obs = {
        key: np.array(value, copy=True) for key, value in native_controller.test_observation.items()
    }
    c = MPCCController(obs, {}, native_controller._config)
    for _ in range(10):
        state = np.r_[
            obs["pos"],
            obs["vel"],
            obs["quat"],
            obs["ang_vel"],
            c._rotor_thrust,
            0,
            c._commanded_rotor_thrust,
            c._disturbance,
            c._mass_scale,
        ]
        action = c.compute_control(obs)
        assert c._mpcc._warm_u is not None, c.last_solver_status
        next_state = np.asarray(c._mpcc.command_step(state, c._mpcc._warm_u[0])).ravel()
        obs.update(
            pos=next_state[:3],
            vel=next_state[3:6],
            quat=next_state[6:10],
            ang_vel=next_state[10:13],
        )
        c.step_callback(action, obs, 0, False, False, {})
    assert c.solver_failures == 0
    assert np.linalg.norm(obs["vel"]) > 0.05


def test_tunnel_frame_and_gate_width(native_controller: MPCCController):
    c = native_controller
    path = c._contouring_path
    assert path is not None
    state = c._model.hover.copy()
    state[17] = path.gate_progress[0]
    zeros = np.zeros((c._horizon_steps, c._planes_per_stage))
    parameters = c._mpcc.parameters(path, np.zeros((*zeros.shape, 3)), zeros - 1e6, zeros + 1)
    centre, tangent, normal, binormal, width = c._mpcc._reference(state, parameters[0])
    frame = np.column_stack([np.asarray(axis).ravel() for axis in (tangent, normal, binormal)])
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-9)
    assert float(width) == pytest.approx(c._settings.gate_width)
    for shift in (-0.95 * c._settings.gate_inner_length, 0.95 * c._settings.gate_inner_length):
        state[17] = path.gate_progress[0] + shift
        assert float(c._mpcc._reference(state, parameters[0])[-1]) == pytest.approx(
            c._settings.gate_width
        )
    state[17] = path.gate_progress[0]
    assert np.linalg.norm(np.asarray(centre).ravel() - c._planner.gates[0]) < 0.015
    state[:3] = np.asarray(centre).ravel() + np.asarray(normal).ravel() * (float(width) + 0.01)
    constraints = np.asarray(c._mpcc._constraints(state, np.zeros(5), parameters[0])).ravel()
    assert constraints[1] < 0  # A cost weight cannot trade this bound away.


def test_discovery_speed_limit_releases_when_gate_is_observed(native_controller: MPCCController):
    c = native_controller
    path = SimpleNamespace(unseen_gate_progress=[4.0])
    states = np.tile(c._model.hover, (c._horizon_steps + 1, 1))
    c._mpcc._set_progress_bounds(states, path)
    far_limit = c._mpcc._current_ubu[0, 4]
    states[:, 17] = 3.5
    c._mpcc._set_progress_bounds(states, path)
    assert c._mpcc._current_ubu[0, 4] == c._settings.unseen_gate_speed < far_limit
    path.unseen_gate_progress = []
    c._mpcc._set_progress_bounds(states, path)
    np.testing.assert_allclose(c._mpcc._current_ubu[:, 4], c._settings.speed_limit)


def test_measured_projection_can_correct_an_ahead_cursor_without_undoing_a_pass(
    native_controller: MPCCController,
):
    c = native_controller
    crossing = c._contouring_path.gate_progress[0]
    c._trajectory.progress = crossing + 0.2
    previous = c._trajectory.progress
    obs = dict(
        c.test_observation, pos=c._planner.gates[0] + [0.02, 0, 0], n_gates_passed=np.asarray(1)
    )
    c._references(obs)
    assert crossing <= c._trajectory.progress < previous


def test_nonfinite_constraint_evaluation_is_rejected(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    monkeypatch.setattr(
        c._mpcc,
        "_batch_constraints",
        lambda *args: np.full((len(c._mpcc.lh), c._horizon_steps), np.nan),
    )
    states = np.tile(c._model.hover, (c._horizon_steps + 1, 1))
    controls = np.zeros((c._horizon_steps, 5))
    zeros = np.zeros((c._horizon_steps, c._planes_per_stage))
    parameters = c._mpcc.parameters(c._contouring_path, np.zeros((*zeros.shape, 3)), zeros, zeros)
    assert c._mpcc._violation(states, controls, parameters, c._contouring_path.length) == float(
        "inf"
    )


def test_blocked_route_does_not_report_an_old_native_solve_time(native_controller: MPCCController):
    c = native_controller
    c.mpc_solve_time_s = 1.23
    c._route_blocked = True
    c._path_error = "blocked test route"
    action = c.compute_control(c.test_observation)
    assert np.isfinite(action).all()
    assert c.last_solver_status == "path unavailable: blocked test route"
    assert c.mpc_solve_time_s == 0.0


def test_native_failure_returns_finite_braking(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    c._mpcc.reset()
    failures = c.solver_failures
    monkeypatch.setattr(c._mpcc._solver, "solve", lambda: 4)
    obs = dict(c.test_observation, vel=np.array([0.4, -0.2, 0.0]))
    action = c.compute_control(obs)
    assert c.solver_failures == failures + 1
    assert "status 4" in c.last_solver_status
    assert np.isfinite(action).all()
    assert np.dot(action[6:8], obs["vel"][:2]) < 0
    assert c._mpcc._warm_x is None


def test_clipped_model_estimates_do_not_create_qp_nan(native_controller: MPCCController):
    c = native_controller
    c._mass_scale = 1.35
    c._disturbance = np.array([3.0, -3.0, 3.0])
    action = c.compute_control(c.test_observation)
    assert np.isfinite(action).all()
    assert c.qp_failures == 0, c.last_solver_status


def test_measured_rate_violation_does_not_make_the_qp_infeasible(native_controller: MPCCController):
    c = native_controller
    obs = dict(c.test_observation, ang_vel=np.array([0.0, 0.0, 6.3]))
    action = c.compute_control(obs)
    assert np.isfinite(action).all()
    assert c.qp_failures == 0, c.last_solver_status
    if c._mpcc._warm_x is not None:
        assert np.max(abs(c._mpcc._warm_x[1:, 10:13])) <= (
            c._settings.body_rate_limit + c._settings.feasibility_tolerance
        )


@pytest.mark.parametrize("safe", [True, False])
def test_previous_plan_is_reused_only_after_fresh_safety_validation(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch, safe: bool
):
    c = native_controller
    obs = dict(c.test_observation)
    # A previously checked hover plan has no retiming error. An arbitrary
    # accelerating plan need not remain feasible after resampling its inputs.
    c._backup_controls = np.zeros((c._horizon_steps, 5))
    monkeypatch.setattr(c._mpcc._solver, "solve", lambda: 4)
    if not safe:
        monkeypatch.setattr(c, "_checked_prediction", lambda *args: False)
    action = c.compute_control(obs)
    assert np.isfinite(action).all()
    if safe:
        assert c.backup_commands == 1
        assert c.braking_commands == 0
        assert c.last_solver_status.startswith("validated previous plan:")
    else:
        assert c.backup_commands == 0
        assert c.braking_commands == 1
        assert c._mpcc._warm_x is None


def test_nonfinite_native_iterate_is_rejected(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    c._mpcc.reset()
    original = c._mpcc._solver.get_flat
    monkeypatch.setattr(c._mpcc._solver, "solve", lambda: 0)
    monkeypatch.setattr(
        c._mpcc._solver,
        "get_flat",
        lambda field: (
            np.full((c._horizon_steps + 1) * c._mpcc.nx, np.nan)
            if field == "x"
            else original(field)
        ),
    )
    action = c.compute_control(c.test_observation)
    assert np.isfinite(action).all()
    assert c.last_solver_status == "nonfinite acados iterate"
    assert c._mpcc._warm_x is None


def test_midpoint_constraint_prevents_cutting_through_pole(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    monkeypatch.setattr(c._planner, "obstacles", np.array([[-0.6, 0, 1.0]]))
    monkeypatch.setattr(c._planner, "pole_radii", np.array([0.25]))
    state = c._model.hover.copy()
    state[:3], state[3:6] = [-0.82, -0.15, 1.0], [0, 6.0, 0]
    obs = dict(c.test_observation, pos=state[:3])
    end = np.asarray(c._mpcc.step(state, np.zeros(5))).ravel()[:3]
    # Both endpoint distances exceed 25 cm; their connecting chord hits the pole.
    assert np.linalg.norm(state[:2] - c._planner.obstacles[0, :2]) > 0.25
    assert np.linalg.norm(end[:2] - c._planner.obstacles[0, :2]) > 0.25
    reference = np.tile(end, (c._horizon_steps, 1))
    planes = c._contouring_planes(obs, reference, np.zeros(c._horizon_steps))
    parameters = c._mpcc.parameters(c._contouring_path, *planes)
    constraints = np.asarray(c._mpcc._constraints(state, np.zeros(5), parameters[0])).ravel()
    assert np.min(constraints[5:]) < -0.02
    assert np.any(planes[2][0] == 0.5)


def test_rate_adapter_realizes_mean_torque_through_existing_inner_controller(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    monkeypatch.setattr(c, "_last_rate_command", np.zeros(3))
    state = c._model.hover.copy()
    state[10:13] = [0.2, -0.1, 0.03]
    obs = dict(c.test_observation, ang_vel=state[10:13])
    rates = c._body_rate_command(obs, state, state.copy(), np.array([0, 0, 1.0]))
    command = np.r_[rates, np.sum(state[13:17])]
    previous = np.r_[np.zeros(3), command[-1]]
    inner = parametrize(body_rate2force_torque, "cf21B_500")
    torques = []
    for _ in range(10):
        _, torque, _ = inner(
            state[6:10],
            state[10:13],
            command,
            prev_ang_vel=state[10:13],
            prev_cmd=previous,
            ctrl_freq=500,
        )
        torques.append(torque)
        previous = command
    np.testing.assert_allclose(np.mean(torques, axis=0), 0, atol=1e-8)


def test_repeated_failures_repair_route_from_measurement(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    monkeypatch.setattr(c, "_consecutive_failures", 0)
    monkeypatch.setattr(c._mpcc._solver, "solve", lambda: 4)
    original = c._replan
    repaired = []

    def record(obs: dict):
        repaired.append(obs)
        original(obs)

    monkeypatch.setattr(c, "_replan", record)
    for _ in range(4):
        c.compute_control(c.test_observation)
    assert repaired == [c.test_observation]
    assert c._contouring_path is not None


@pytest.mark.parametrize(
    "direction, passed, expected", [(1, 0, True), (-1, 0, False), (1, 1, False)]
)
def test_prediction_checks_order_and_direction_even_on_plane_nodes(
    native_controller: MPCCController, direction: int, passed: int, expected: bool
):
    c = native_controller
    states = [c._model.hover.copy()]
    states[0][:3] = [-0.3 * direction, 0, 1]
    states[0][3] = 0.8 * direction
    controls = np.zeros((c._horizon_steps, 5))
    for control in controls:
        states.append(np.asarray(c._mpcc.step(states[-1], control)).ravel())
    assert c._checked_prediction(np.asarray(states), controls, passed) == expected


def test_map_update_reuses_native_solver(native_controller: MPCCController):
    c = native_controller
    native = c._mpcc._solver
    obs = dict(c.test_observation, gates_pos=np.array([[0.02, 0.0, 1.0]]))
    c._planner.update(obs)
    c._replan(obs)
    assert c._mpcc._solver is native
    assert c._contouring_path is not None
    assert c._mpcc._warm_x is None
    c.reset()
    assert c._needs_reset


def test_passed_opening_closes_before_exit_cursor_advances(
    native_controller: MPCCController, monkeypatch: pytest.MonkeyPatch
):
    c = native_controller
    monkeypatch.setattr(c, "_target_pass", 0)
    obs = dict(c.test_observation, n_gates_passed=np.asarray(1))
    permissions = []
    original = c._planner.separating_planes

    def record(reference: np.ndarray, allowed: np.ndarray, *, rounded_boxes: bool = False) -> tuple:
        permissions.append(allowed.copy())
        return original(reference, allowed, rounded_boxes=rounded_boxes)

    monkeypatch.setattr(c._planner, "separating_planes", record)
    progress = np.full(c._horizon_steps, c._gate_windows[0][1] - 0.1)
    c._contouring_planes(obs, np.tile(obs["pos"], (c._horizon_steps, 1)), progress)
    assert permissions and not any(allowed[:, 0].any() for allowed in permissions)
