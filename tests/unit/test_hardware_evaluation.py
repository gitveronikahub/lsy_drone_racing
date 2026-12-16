"""Exercise the hardware runner with fake radios, observations and time; never use ROS."""

# Test names describe the assertions; fake interfaces intentionally use loose types.
# ruff: noqa: ANN001, ANN002, ANN003, ANN201, D101, D102, D107

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from ml_collections import ConfigDict

SCRIPT = Path(__file__).parents[1] / "deploy/test_controllers_hardware.py"
SPEC = importlib.util.spec_from_file_location("hardware_evaluation", SCRIPT)
hardware = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = hardware
SPEC.loader.exec_module(hardware)


def observation(height=0.0, progress=0):
    return {
        "pos": np.array([0.0, 0.0, height]),
        "quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "vel": np.zeros(3),
        "ang_vel": np.zeros(3),
        "n_gates_passed": np.array(progress),
        "gate_sequence": np.array([0, 1]),
    }


def config():
    return ConfigDict(
        {
            "controller": {"file": "mpcc++.py"},
            "deploy": {"drones": [{"drone": "cf21B_500"}]},
            "sim": {"drone": "cf21B_500"},
            "env": {
                "freq": 50,
                "seed": 1,
                "control_mode": "state",
                "track": {
                    "randomize": True,
                    "safety_limits": {
                        "pos_limit_low": [-2.0, -2.0, -0.01],
                        "pos_limit_high": [2.0, 2.0, 2.0],
                    },
                },
            },
        }
    )


class FakeEnv:
    def __init__(self, observations, events):
        self.unwrapped = self
        self.observations = iter(observations)
        self.current = observation()
        self.events = events
        self.data = SimpleNamespace(taken_off=False)
        self.drone = SimpleNamespace(is_connected=True)
        self.steps = 0
        self.allow_return = None

    def reset(self, **kwargs):
        self.events.append("arm")
        return observation(), {}

    def obs(self):
        return {key: value[None] for key, value in self.current.items()}

    def info(self):
        return {"real_time": True}

    def step(self, action):
        self.steps += 1
        self.current = next(self.observations)
        self.data.taken_off |= self.current["pos"][2] > 0.1
        return self.current, 0.0, False, False, {}

    def close(self):
        self.allow_return = self.data.taken_off
        self.events.append("stop_radio")


class FakeController:
    def __init__(self, obs, info, cfg):
        self.events = []

    def compute_control(self, obs, info):
        action = np.zeros(16)
        action[2], action[12] = 0.4, 1.0
        return action

    def step_callback(self, *args):
        return False

    def close(self):
        self.events.append("close_controller")


class HardwareEvaluationTests(unittest.TestCase):
    def run_flight(self, observations, controller=None, limits=None, env=None):
        events = []
        env = env or FakeEnv(observations, events)
        instance = controller or FakeController(None, None, None)
        instance.events = env.events
        # A deterministic clock advances on every call, so timeout tests cannot hang.
        ticks = iter(np.arange(0, 200, 0.001))
        with (
            patch.object(hardware.time, "perf_counter", side_effect=lambda: next(ticks)),
            patch.object(hardware.time, "sleep"),
        ):
            result, samples = hardware.run_trial(
                env,
                lambda *args: instance,
                config(),
                np.zeros(3),
                limits or hardware.Limits(),
                lambda: True,
            )
        return result, samples, env

    def test_completion_and_orderly_cleanup(self):
        result, samples, env = self.run_flight([observation(0.4, 1), observation(0.4, 2)])
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["gate_times_s"]), 2)
        self.assertEqual(len(samples["action"]), 2)
        self.assertTrue(env.allow_return)
        self.assertEqual(env.events[-2:], ["stop_radio", "close_controller"])
        self.assertTrue(result["takeoff_detected"])
        self.assertIsNotNone(result["takeoff_time_s"])
        self.assertAlmostEqual(result["max_height_gain_m"], 0.4)
        self.assertIsNone(result["failure_stage"])

    def test_no_liftoff_records_commands_and_stops_without_speed_tuning(self):
        controller = FakeController(None, None, None)
        controller.last_solver_status = "success"
        limits = hardware.Limits(takeoff_timeout=0.03)
        result, samples, env = self.run_flight([observation()] * 100, controller, limits)
        self.assertEqual(result["status"], "takeoff_timeout")
        self.assertEqual(result["failure_stage"], "takeoff")
        self.assertFalse(result["takeoff_detected"])
        self.assertIsNone(result["takeoff_time_s"])
        self.assertEqual(result["max_height_gain_m"], 0)
        self.assertFalse(env.allow_return)
        diagnostics = result["takeoff_diagnostics"]
        self.assertEqual(diagnostics["transmitted_control_steps"], len(samples["action"]))
        self.assertGreater(diagnostics["transmitted_control_steps"], 0)
        self.assertAlmostEqual(diagnostics["commanded_position_z_m_range"][0], 0.4)
        self.assertEqual(diagnostics["commanded_acceleration_z_m_s2_range"], [0, 0])
        self.assertEqual(diagnostics["last_solver_status"], "success")
        self.assertTrue(all(status == "success" for status in samples["solver_status"]))
        self.assertIn("no speed adjustment or retry", hardware.session_stop_reason(result))

    def test_frozen_ground_pose_also_ends_session_before_tuning(self):
        result, _, _ = self.run_flight(
            [observation()] * 100, limits=hardware.Limits(frozen_pose=0.02)
        )
        self.assertEqual(result["status"], "frozen_pose")
        self.assertFalse(result["takeoff_detected"])
        self.assertIsNotNone(hardware.session_stop_reason(result))

    def test_ground_gate_count_cannot_fake_successful_takeoff(self):
        result, _, env = self.run_flight(
            [observation(progress=2)] * 100, limits=hardware.Limits(takeoff_timeout=0.02)
        )
        self.assertFalse(result["success"])
        self.assertFalse(result["takeoff_detected"])
        self.assertFalse(env.allow_return)

    def test_takeoff_uses_configured_height_relative_to_start(self):
        record = {
            "max_height_gain_m": 0.0,
            "takeoff_detected": False,
            "takeoff_time_s": None,
            "phase": "takeoff",
        }
        home = np.array([0, 0, 0.3])
        limits = hardware.Limits(takeoff_height=0.2)
        hardware.update_takeoff(record, observation(0.45), home, 1.0, limits)
        self.assertFalse(record["takeoff_detected"])
        hardware.update_takeoff(record, observation(0.55), home, 2.0, limits)
        self.assertTrue(record["takeoff_detected"])
        self.assertEqual(record["takeoff_time_s"], 2.0)
        self.assertAlmostEqual(record["max_height_gain_m"], 0.25)

    def test_unchecked_position_uses_measured_start_for_takeoff(self):
        start = observation(0.3)
        start["pos"][:2] = [-1.5, 0.75]
        halfway, finish = observation(0.4, 1), observation(0.7, 2)
        for obs in (halfway, finish):
            obs["pos"][:2] = start["pos"][:2]
        env = FakeEnv([halfway, finish], [])
        env.current = start
        env.reset = Mock(return_value=(start, {}))
        result, samples, _ = self.run_flight(
            [], env=env, limits=hardware.Limits(check_start_position=False)
        )
        self.assertTrue(result["success"])
        self.assertEqual(len(samples["action"]), 2)
        self.assertAlmostEqual(result["max_height_gain_m"], 0.4)

    def test_main_skips_position_checks_only_for_level3(self):
        import gymnasium

        for filename, check_position in (("level2.toml", True), ("level3.toml", False)):
            with self.subTest(config=filename), tempfile.TemporaryDirectory() as root:
                cfg = config()
                cfg.env.track.drones = [{"pos": [0.0, 0.0, 0.0]}]
                cfg.env.randomizations = {}
                cfg.env.sensor_range = 0.7
                cfg.sim.dynamics = "first_principles"
                ros = SimpleNamespace(init=Mock(), ok=Mock(return_value=True), shutdown=Mock())
                result = {
                    "status": "interrupted",
                    "success": False,
                    "takeoff_detected": False,
                    "phase": "setup",
                }
                with (
                    patch.dict(sys.modules, {"rclpy": ros}),
                    patch.object(
                        sys,
                        "argv",
                        [
                            str(SCRIPT),
                            "--config",
                            filename,
                            "--fly",
                            "--output",
                            str(Path(root) / "run"),
                        ],
                    ),
                    patch("lsy_drone_racing.utils.load_controller", return_value=FakeController),
                    patch("lsy_drone_racing.utils.load_config", return_value=cfg),
                    patch.object(gymnasium, "make", return_value=FakeEnv([], [])),
                    patch.object(hardware, "confirm_start", return_value=True) as confirm,
                    patch.object(hardware, "run_trial", return_value=(result, {})) as run,
                    patch("builtins.print"),
                ):
                    hardware.main()
                trial_config = run.call_args.args[2]
                self.assertEqual(trial_config.deploy.check_drone_start_pos, check_position)
                self.assertEqual(confirm.call_args.args[3].check_start_position, check_position)
                self.assertEqual(run.call_args.args[4].check_start_position, check_position)
                self.assertTrue(trial_config.deploy.check_race_track)
                self.assertEqual(trial_config.env.track.drones[0]["pos"], [0.0, 0.0, 0.0])

    def test_main_saves_no_takeoff_and_never_rearms_or_tunes(self):
        import gymnasium

        env = FakeEnv([observation()] * 100, [])
        cfg = config()
        cfg.env.track.drones = [{"pos": [0.0, 0.0, 0.0]}]
        cfg.env.randomizations = {}
        cfg.env.sensor_range = 0.7
        cfg.sim.dynamics = "first_principles"
        ros = SimpleNamespace(init=Mock(), ok=Mock(return_value=True), shutdown=Mock())
        ticks = iter(np.arange(0, 200, 0.001))
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            with (
                patch.dict(sys.modules, {"rclpy": ros}),
                patch.object(
                    sys,
                    "argv",
                    [str(SCRIPT), "--fly", "--output", str(output), "--takeoff-timeout", "0.03"],
                ),
                patch("lsy_drone_racing.utils.load_controller", return_value=FakeController),
                patch("lsy_drone_racing.utils.load_config", return_value=cfg),
                patch.object(gymnasium, "make", return_value=env) as make,
                patch.object(hardware, "confirm_start", return_value=True),
                patch.object(hardware.SpeedTuner, "update") as tune,
                patch.object(hardware.time, "perf_counter", side_effect=lambda: next(ticks)),
                patch.object(hardware.time, "sleep"),
                patch("builtins.input") as operator_input,
                patch("builtins.print"),
            ):
                with self.assertRaisesRegex(RuntimeError, "Takeoff was not confirmed"):
                    hardware.main()
            make.assert_called_once()
            tune.assert_not_called()
            operator_input.assert_not_called()
            ros.shutdown.assert_called_once()
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(len(report["trials"]), 1)
            self.assertEqual(report["trials"][0]["status"], "takeoff_timeout")
            summary = report["summary"]["mpcc++.py"]
            self.assertEqual(summary["takeoff_failures"], 1)
            self.assertIsNone(summary["validated_speed_scale"])
            self.assertFalse(list(output.glob("*-validated.toml")))
            with np.load(output / "mpcc++-001.npz", allow_pickle=False) as samples:
                self.assertGreater(len(samples["solver_status"]), 0)

    def test_ground_contact_never_attempts_return(self):
        result, _, env = self.run_flight([observation(0.4, 1), observation(0.01, 1)])
        self.assertEqual(result["status"], "ground_contact")
        self.assertFalse(result["success"])
        self.assertFalse(env.allow_return)
        self.assertEqual(result["failure_stage"], "race")
        self.assertIsNone(hardware.session_stop_reason(result))

    def test_last_gate_does_not_override_crash(self):
        crashed = observation(0.4, 2)
        crashed["quat"] = np.array([1.0, 0.0, 0.0, 0.0])
        result, _, env = self.run_flight([crashed])
        self.assertEqual(result["status"], "excessive_tilt")
        self.assertFalse(env.allow_return)

    def test_invalid_action_is_not_sent(self):
        controller = FakeController(None, None, None)
        controller.compute_control = Mock(return_value=np.full(16, np.nan))
        result, _, env = self.run_flight([], controller)
        self.assertEqual(result["status"], "invalid_action")
        self.assertEqual(env.steps, 0)
        self.assertFalse(env.allow_return)

    def test_wrong_action_shape_and_unsafe_setpoint(self):
        for action, expected in (
            (np.zeros(4), "invalid_action"),
            (np.full(16, 5), "setpoint_out_of_bounds"),
        ):
            with self.subTest(expected):
                controller = FakeController(None, None, None)
                controller.compute_control = Mock(return_value=action)
                result, _, env = self.run_flight([], controller)
                self.assertEqual(result["status"], expected)
                self.assertEqual(env.steps, 0)

    def test_interrupt_stops_and_records_trial(self):
        controller = FakeController(None, None, None)
        controller.compute_control = Mock(side_effect=KeyboardInterrupt)
        result, _, env = self.run_flight([], controller)
        self.assertEqual(result["status"], "interrupted")
        self.assertFalse(result["success"])
        self.assertFalse(env.allow_return)
        self.assertEqual(env.events[-2:], ["stop_radio", "close_controller"])

    def test_controller_exception_stops_radio(self):
        controller = FakeController(None, None, None)
        controller.compute_control = Mock(side_effect=RuntimeError("solver failed"))
        result, _, env = self.run_flight([], controller)
        self.assertEqual(result["status"], "exception")
        self.assertIn("solver failed", result["error"])
        self.assertFalse(env.allow_return)

    def test_frozen_mocap_and_timeouts_stop_trials(self):
        for field, status in (
            ("frozen_pose", "frozen_pose"),
            ("timeout", "timeout"),
            ("no_progress", "no_gate_progress"),
            ("takeoff_timeout", "takeoff_timeout"),
        ):
            with self.subTest(field):
                limits = hardware.Limits(**{field: 0.02})
                result, _, env = self.run_flight([observation()] * 100, limits=limits)
                self.assertEqual(result["status"], status)
                self.assertFalse(env.allow_return)

    def test_no_command_after_lost_connection(self):
        env = FakeEnv([], [])
        env.drone.is_connected = False
        result, _, env = self.run_flight([], env=env)
        self.assertEqual(result["status"], "connection_lost")
        self.assertEqual(env.steps, 0)

    def test_failed_reset_is_cleaned_up(self):
        env = FakeEnv([], [])
        env.reset = Mock(side_effect=RuntimeError("wrong track"))
        result, _, env = self.run_flight([], env=env)
        self.assertEqual(result["status"], "setup_error")
        self.assertEqual(env.events, ["stop_radio"])

    def test_cleanup_error_invalidates_success(self):
        env = FakeEnv([observation(0.4, 2)], [])
        env.close = Mock(side_effect=RuntimeError("return failed"))
        result, _, _ = self.run_flight([], env=env)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "cleanup_error")

    def test_start_requires_position_attitude_and_stillness(self):
        low, high, home = np.full(3, -2), np.full(3, 2), np.zeros(3)
        limits = hardware.Limits()
        self.assertIsNone(hardware.start_fault(observation(), home, low, high, limits))
        self.assertEqual(
            hardware.start_fault(observation(0.3), home, low, high, limits), "not_at_start"
        )
        moving = observation()
        moving["vel"][0] = 0.2
        self.assertEqual(hardware.start_fault(moving, home, low, high, limits), "not_stationary")
        tilted = observation()
        tilted["quat"] = np.array([1, 0, 0, 0])
        self.assertEqual(hardware.start_fault(tilted, home, low, high, limits), "excessive_tilt")

    def test_operator_prompt_cannot_override_bad_start(self):
        env = FakeEnv([], [])
        env.current = observation(0.3)
        with (
            patch("builtins.input", side_effect=["READY", "q"]),
            patch.object(hardware.time, "sleep"),
        ):
            self.assertFalse(hardware.confirm_start(env, np.zeros(3), config(), hardware.Limits()))
        self.assertNotIn("arm", env.events)

    def test_skipping_position_retains_other_start_checks(self):
        low, high, home = np.full(3, -2), np.full(3, 2), np.zeros(3)
        limits = hardware.Limits(check_start_position=False)
        obs = observation(0.3)
        obs["pos"][:2] = [-1.5, 0.75]
        self.assertIsNone(hardware.start_fault(obs, home, low, high, limits))
        obs["vel"][0] = 0.2
        self.assertEqual(hardware.start_fault(obs, home, low, high, limits), "not_stationary")
        obs["vel"][:] = 0
        obs["quat"] = np.array([1.0, 0.0, 0.0, 0.0])
        self.assertEqual(hardware.start_fault(obs, home, low, high, limits), "excessive_tilt")
        obs["quat"] = np.array([0.0, 0.0, 0.0, 1.0])
        obs["pos"][0] = 3.0
        self.assertEqual(hardware.start_fault(obs, home, low, high, limits), "out_of_bounds")

    def test_tuner_requires_repeats_and_retains_proven_speed(self):
        tuner = hardware.SpeedTuner()
        tuner.update(True)
        self.assertIsNone(tuner.best)
        self.assertEqual(tuner.candidate, 0.5)
        tuner.update(True)
        self.assertEqual(tuner.best, 0.5)
        self.assertEqual(tuner.candidate, 0.6)
        tuner.update(False)
        self.assertEqual(tuner.best, 0.5)
        self.assertTrue(tuner.done)

    def test_tuner_backs_off_until_first_valid_speed_and_obeys_bounds(self):
        tuner = hardware.SpeedTuner(candidate=0.3)
        tuner.update(False)
        self.assertEqual(tuner.candidate, 0.25)
        tuner.update(True)
        tuner.update(False)
        self.assertIsNone(tuner.best)
        self.assertTrue(tuner.done)
        fast = hardware.SpeedTuner(candidate=0.95)
        for _ in range(4):
            fast.update(True)
        self.assertEqual(fast.best, 1)
        self.assertTrue(fast.done)

    def test_scaled_configs_preserve_baseline_and_actual_mpcc_caps(self):
        base = config()
        base.controller.mpcc_progress_speed = 5.0
        acceleration = hardware.scaled_config(base, Path("mpcc++.py"), 0.5)
        self.assertEqual(acceleration.controller.mpcc_progress_speed, 2.5)
        rigid = hardware.scaled_config(base, Path("mpcc.py"), 0.5)
        self.assertEqual(rigid.controller.mpcc_speed_limit, 3.25)
        self.assertEqual(rigid.controller.mpcc_unseen_gate_speed, 0.75)
        self.assertNotIn("speed_scale", base.controller)

    def test_report_contains_results_and_best_validated_setting(self):
        record = {
            "controller": "mpcc++.py",
            "success": True,
            "flight_time_s": 12.0,
            "deadline_misses": 2,
        }
        with tempfile.TemporaryDirectory() as output:
            directory = Path(output)
            hardware.write_report(directory, [record], {"mpcc++.py": hardware.SpeedTuner(best=0.5)})
            report = json.loads((directory / "report.json").read_text())
            self.assertEqual(report["summary"]["mpcc++.py"]["validated_speed_scale"], 0.5)
            self.assertEqual(report["summary"]["mpcc++.py"]["success_rate"], 1)
            self.assertFalse((directory / "report.tmp").exists())

    def test_spline_controller_scaling_stretches_reference_time(self):
        from lsy_drone_racing.control.state_controller import StateController

        cfg = config()
        normal = StateController(observation(), {}, cfg)
        cfg.controller.speed_scale = 0.5
        slow = StateController(observation(), {}, cfg)
        np.testing.assert_allclose(normal._des_pos_spline(10), slow._des_pos_spline(20))
        self.assertEqual(slow._t_total, 45.0)
        cfg.controller.speed_scale = float("nan")
        with self.assertRaises(ValueError):
            StateController(observation(), {}, cfg)

    def test_attitude_scaling_stretches_position_and_reference_velocity(self):
        from lsy_drone_racing.control.attitude_controller import AttitudeController

        cfg = config()
        cfg.sim.dynamics = "first_principles"
        normal = AttitudeController(observation(), {}, cfg)
        cfg.controller.speed_scale = 0.5
        slow = AttitudeController(observation(), {}, cfg)
        np.testing.assert_allclose(normal._des_pos_spline(10), slow._des_pos_spline(20))
        np.testing.assert_allclose(normal._des_vel_spline(10) * 0.5, slow._des_vel_spline(20))

    def test_mpc_speed_caps_are_set_before_building_solver(self):
        from lsy_drone_racing.control.state_controller_main import StateController

        cfg = config()
        cfg.controller.speed_scale = 0.5
        obs = observation()
        obs["gate_sequence_direction"] = np.array([1, 1])
        captured = []

        def capture(instance):
            captured.append(
                (
                    instance._max_speed,
                    instance._gate_speed,
                    instance._unseen_gate_speed,
                    instance._capture_speed,
                )
            )

        module = sys.modules[StateController.__module__]
        with (
            patch.object(module, "LocalTrackPlanner"),
            patch.object(module, "GateCurveOptimizer"),
            patch.object(StateController, "_build_prediction_matrices", capture),
            patch.object(StateController, "_replan"),
        ):
            StateController(obs, {}, cfg)
        self.assertEqual(captured, [(3.25, 2.0, 1.0, 1.1)])


if __name__ == "__main__":
    unittest.main()
