"""Opt-in hardware evaluation and bounded speed tuning; never flies under pytest.

Run from the repository root in a deploy shell, with mocap and the estimator running::

    python tests/deploy/test_controllers_hardware.py --config level2.toml \
        --controllers mpcc++.py state_controller_main.py mpcc.py --trials 6 --fly

Without --fly, print the plan without importing ROS or connecting to a radio.
Every flight requires an operator, including manual crash recovery. See
docs/challenge/hardware_evaluation.md for metrics, limitations and saved configurations.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
SUPPORTED = {
    "state_controller.py": "state",
    "state_controller_main.py": "state",
    "mpcc++.py": "state",
    "mpcc.py": "state",
    "attitude_controller.py": "attitude",
}


@dataclass
class Limits:
    """Finite trial limits and start checks, in seconds, metres and degrees."""

    timeout: float = 60.0
    no_progress: float = 15.0
    takeoff_timeout: float = 8.0
    takeoff_height: float = 0.15
    frozen_pose: float = 1.0
    max_control_time: float = 0.25
    max_tilt: float = 70.0
    start_tolerance: float = 0.10
    start_speed: float = 0.10
    start_tilt: float = 15.0
    check_start_position: bool = True


@dataclass
class SpeedTuner:
    """Accept only speeds with consecutive clean completions; roll back on failure."""

    candidate: float = 0.5
    minimum: float = 0.25
    maximum: float = 1.0
    step: float = 0.1
    repeats: int = 2
    streak: int = 0
    best: float | None = None
    done: bool = False

    def update(self, success: bool) -> None:
        """Increase speed after a validated batch; back off or retain a proven speed."""
        if self.done:
            return
        if success:
            self.streak += 1
            if self.streak < self.repeats:
                return
            self.best = self.candidate if self.best is None else max(self.best, self.candidate)
            self.streak = 0
            if self.candidate >= self.maximum:
                self.done = True
            else:
                self.candidate = min(self.maximum, round(self.candidate + self.step, 8))
        else:
            self.streak = 0
            if self.best is not None or self.candidate <= self.minimum:
                self.done = True
            else:
                self.candidate = max(self.minimum, round(self.candidate - self.step, 8))


def scaled_config(base: Any, controller: Path, scale: float) -> Any:
    """Build a deployable config; scale actual MPCC bounds as well as planner caps."""
    config = copy.deepcopy(base)
    config.controller.file = str(controller.resolve())
    config.env.control_mode = SUPPORTED[controller.name]
    config.sim.drone = config.deploy.drones[0]["drone"]
    config.controller.speed_scale = scale
    if controller.name == "mpcc++.py":
        config.controller.mpcc_progress_speed = (
            base.controller.get("mpcc_progress_speed", 6.5) * scale
        )
    elif controller.name == "mpcc.py":
        for key, default in (
            ("mpcc_speed_limit", 6.5),
            ("mpcc_terminal_speed", 4.0),
            ("mpcc_unseen_gate_speed", 1.5 if config.env.track.randomize else 2.0),
        ):
            config.controller[key] = base.controller.get(key, default) * scale
    return config


def tilt_degrees(quat: np.ndarray) -> float:
    """Return the angle between body and world up for an xyzw quaternion."""
    quat = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(quat)
    if quat.shape != (4,) or not np.isfinite(quat).all() or norm < 1e-6:
        return math.inf
    x, y, _, _ = quat / norm
    return math.degrees(math.acos(float(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def observation_fault(obs: dict, low: np.ndarray, high: np.ndarray, max_tilt: float) -> str | None:
    """Reject nonfinite state, invalid quaternions, bounds violations and excessive tilt."""
    for key in ("pos", "vel", "quat", "ang_vel"):
        value = np.asarray(obs[key])
        if value.shape != ((4,) if key == "quat" else (3,)) or not np.isfinite(value).all():
            return "invalid_observation"
    if not 0.9 <= np.linalg.norm(obs["quat"]) <= 1.1:
        return "invalid_quaternion"
    if np.any(obs["pos"] < low) or np.any(obs["pos"] > high):
        return "out_of_bounds"
    if tilt_degrees(obs["quat"]) > max_tilt:
        return "excessive_tilt"
    return None


def start_fault(
    obs: dict, home: np.ndarray, low: np.ndarray, high: np.ndarray, limits: Limits
) -> str | None:
    """Check optional start coordinates, upright attitude and near-zero velocity."""
    fault = observation_fault(obs, low, high, limits.start_tilt)
    if fault:
        return fault
    if limits.check_start_position and np.linalg.norm(obs["pos"] - home) > limits.start_tolerance:
        return "not_at_start"
    if np.linalg.norm(obs["vel"]) > limits.start_speed:
        return "not_stationary"
    return None


def fresh_obs(env: Any) -> dict:
    """Read the single-drone state without advancing the environment or sending commands."""
    return {key: np.asarray(value[0]).copy() for key, value in env.unwrapped.obs().items()}


def close_trial(env: Any, successful: bool) -> None:
    """Allow a normal return only on success; failed trials stop without recovery flight."""
    core = env.unwrapped
    if not successful:
        # RealRaceCoreEnv.close otherwise returns whenever taken_off is true, even on failure.
        core.data.taken_off = False
    env.close()  # Stops/disconnects the radio and closes mocap even if return-to-start fails.


def update_takeoff(
    record: dict, obs: dict, home: np.ndarray, elapsed: float, limits: Limits
) -> None:
    """Record lift-off from measured height, independently of controller/solver success."""
    height_gain = float(obs["pos"][2] - home[2])
    record["max_height_gain_m"] = max(record["max_height_gain_m"], height_gain)
    if not record["takeoff_detected"] and height_gain > limits.takeoff_height:
        record.update(takeoff_detected=True, takeoff_time_s=elapsed, phase="race")


def takeoff_diagnostics(samples: dict, controller: Any, control_mode: str) -> dict:
    """Describe transmitted commands without treating them as measured thrust or arming status."""
    actions = np.asarray(samples["action"])
    diagnostics = {
        "transmitted_control_steps": len(actions),
        "last_transmitted_action": actions[-1].tolist() if len(actions) else None,
        "last_solver_status": str(getattr(controller, "last_solver_status", "unavailable")),
    }
    if len(actions):
        if control_mode == "state":
            for name, column in (
                ("position_z_m", 2),
                ("velocity_z_m_s", 5),
                ("acceleration_z_m_s2", 8),
            ):
                diagnostics[f"commanded_{name}_range"] = [
                    float(np.min(actions[:, column])),
                    float(np.max(actions[:, column])),
                ]
        else:
            diagnostics["commanded_collective_thrust_n_range"] = [
                float(np.min(actions[:, 3])),
                float(np.max(actions[:, 3])),
            ]
    return diagnostics


def session_stop_reason(record: dict) -> str | None:
    """Keep startup failures and fatal errors out of the racing-speed tuning search."""
    if record["status"] in {"setup_error", "exception", "cleanup_error", "ros_shutdown"}:
        return str(record.get("error", record["status"]))
    if not record["takeoff_detected"]:
        return (
            f"Takeoff was not confirmed ({record['status']}); no speed adjustment or retry. "
            "Inspect the drone, battery, arming/link state, mocap and full-state command response "
            "before starting a new session. See takeoff_diagnostics and the saved samples."
        )
    return None


def run_trial(
    env: Any,
    controller_cls: Any,
    config: Any,
    home: np.ndarray,
    limits: Limits,
    check_ok: Callable[[], bool],
) -> tuple[dict, dict]:
    """Run one bounded flight, always closing hardware and recording operator interrupts."""
    controller = None
    successful = False
    record = {
        "status": "setup_error",
        "success": False,
        "gates_passed": 0,
        "gate_times_s": [],
        "phase": "setup",
        "takeoff_detected": False,
        "takeoff_time_s": None,
        "max_height_gain_m": 0.0,
    }
    samples = {
        key: [] for key in ("time_s", "pos", "quat", "vel", "action", "control_ms", "solver_status")
    }
    low = np.asarray(config.env.track.safety_limits.pos_limit_low)
    high = np.asarray(config.env.track.safety_limits.pos_limit_high)
    period = 1 / config.env.freq
    started = None
    try:
        obs, info = env.reset(seed=config.env.seed, options=config.deploy)
        fault = start_fault(obs, home, low, high, limits)
        if fault:
            record["error"] = f"Start check after reset: {fault}"
            return record, samples
        if not limits.check_start_position:
            # Level 3's nominal origin is a placeholder, so measure takeoff from the real start.
            home = np.array(obs["pos"], dtype=float, copy=True)
        initialized = time.perf_counter()
        controller = controller_cls(obs, info, config)
        record["initialization_s"] = time.perf_counter() - initialized
        started = last_progress = last_pose_change = time.perf_counter()
        record["phase"] = "takeoff"
        previous_pose = None
        while True:
            tick = time.perf_counter()
            elapsed = tick - started
            if not check_ok():
                record["status"] = "ros_shutdown"
                break
            if not env.unwrapped.drone.is_connected:
                record["status"] = "connection_lost"
                break
            obs = fresh_obs(env)
            fault = observation_fault(obs, low, high, limits.max_tilt)
            pose = np.r_[obs["pos"], obs["quat"]]
            if previous_pose is None or not np.array_equal(previous_pose, pose):
                last_pose_change, previous_pose = tick, pose
            if fault:
                record["status"] = fault
                break
            update_takeoff(record, obs, home, elapsed, limits)
            if record["takeoff_detected"] and obs["pos"][2] < home[2] + 0.06:
                record["status"] = "ground_contact"
                break
            if elapsed >= limits.timeout:
                record["status"] = "timeout"
                break
            if not record["takeoff_detected"] and elapsed >= limits.takeoff_timeout:
                record["status"] = "takeoff_timeout"
                break
            if tick - last_progress >= limits.no_progress:
                record["status"] = "no_gate_progress"
                break
            if tick - last_pose_change >= limits.frozen_pose:
                record["status"] = "frozen_pose"
                break
            info = env.unwrapped.info()
            info["observation_time"] = tick
            control_started = time.perf_counter()
            action = np.asarray(controller.compute_control(obs, info), dtype=np.float32)
            control_time = time.perf_counter() - control_started
            if control_time > limits.max_control_time:
                record["status"] = "control_timeout"
                break
            shape = (16,) if config.env.control_mode == "state" else (4,)
            if action.shape != shape or not np.isfinite(action).all():
                record["status"] = "invalid_action"
                break
            if shape == (16,) and (np.any(action[:3] < low) or np.any(action[:3] > high)):
                record["status"] = "setpoint_out_of_bounds"
                break
            obs, reward, terminated, truncated, info = env.step(action)
            for key, value in (
                ("time_s", time.perf_counter() - started),
                ("pos", obs["pos"]),
                ("quat", obs["quat"]),
                ("vel", obs["vel"]),
                ("action", action),
                ("control_ms", control_time * 1000),
                ("solver_status", str(getattr(controller, "last_solver_status", "unavailable"))),
            ):
                samples[key].append(np.array(value, copy=True))
            progress = int(obs["n_gates_passed"])
            if progress > record["gates_passed"]:
                record["gate_times_s"].extend(
                    [time.perf_counter() - started] * (progress - record["gates_passed"])
                )
                last_progress = time.perf_counter()
                record["gates_passed"] = progress
            # Inspect post-step state before accepting completion or a controller callback.
            fault = observation_fault(obs, low, high, limits.max_tilt)
            if fault:
                record["status"] = fault
                break
            update_takeoff(record, obs, home, time.perf_counter() - started, limits)
            if record["takeoff_detected"] and obs["pos"][2] < home[2] + 0.06:
                record["status"] = "ground_contact"
                break
            finished = controller.step_callback(action, obs, reward, terminated, truncated, info)
            if record["takeoff_detected"] and progress == len(obs["gate_sequence"]):
                record["status"] = "completed"
                successful = True
                break
            if terminated or truncated or finished:
                record["status"] = (
                    "terminated"
                    if terminated
                    else ("truncated" if truncated else "controller_stopped")
                )
                break
            time.sleep(max(0.0, period - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        successful = False
        record["status"] = "interrupted"
    except Exception as exc:
        record["status"] = "setup_error" if started is None else "exception"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        record["success"] = successful
        record["failure_stage"] = None if successful else record["phase"]
        record["flight_time_s"] = time.perf_counter() - started if started is not None else 0.0
        try:
            # Stop the radio before potentially slow controller/worker cleanup.
            close_trial(env, successful)
        except KeyboardInterrupt:
            record.update(success=False, status="interrupted", failure_stage="cleanup")
        except Exception as exc:
            record.update(
                success=False, status="cleanup_error", failure_stage="cleanup", error=str(exc)
            )
        finally:
            if not record["takeoff_detected"]:
                record["takeoff_diagnostics"] = takeoff_diagnostics(
                    samples, controller, config.env.control_mode
                )
            if controller is not None:
                for key in ("solver_failures", "qp_failures", "braking_commands"):
                    value = getattr(controller, key, None)
                    record[key] = int(value) if value is not None else None
                try:
                    if hasattr(controller, "close"):
                        controller.close()
                except Exception as exc:
                    record.update(
                        success=False,
                        status="cleanup_error",
                        failure_stage="cleanup",
                        error=str(exc),
                    )
    latency = np.asarray(samples["control_ms"])
    record.update(
        control_steps=len(latency),
        control_p99_ms=float(np.percentile(latency, 99)) if len(latency) else None,
        deadline_misses=int(np.count_nonzero(latency > period * 1000)),
    )
    return record, samples


def confirm_start(env: Any, home: np.ndarray, config: Any, limits: Limits) -> bool:
    """Wait disarmed until the operator explicitly confirms a valid measured start pose."""
    low = np.asarray(config.env.track.safety_limits.pos_limit_low)
    high = np.asarray(config.env.track.safety_limits.pos_limit_high)
    placement = (
        f"at {home.tolist()}"
        if limits.check_start_position
        else "at the physical start (Level 3 position check disabled)"
    )
    while True:
        answer = input(
            f"Inspect drone/props/battery; place upright {placement}. "
            "Clear the track. Type READY to arm and fly, or q to quit: "
        ).strip()
        if answer.lower() == "q":
            return False
        if answer != "READY":
            continue
        # Require a full second of acceptable state while still disarmed.
        for _ in range(10):
            obs = fresh_obs(env)
            fault = start_fault(obs, home, low, high, limits)
            if fault:
                print(f"Cannot arm: {fault}, measured position {obs['pos']}. Readjust manually.")
                break
            time.sleep(0.1)
        else:
            return True


def write_report(output: Path, records: list[dict], tuners: dict[str, SpeedTuner]) -> None:
    """Atomically checkpoint results and per-controller completion/latency summaries."""
    summaries = {}
    for name, tuner in tuners.items():
        runs = [record for record in records if record["controller"] == name]
        times = [record["flight_time_s"] for record in runs if record["success"]]
        summaries[name] = {
            "trials": len(runs),
            "success_rate": len(times) / len(runs) if runs else None,
            "mean_success_time_s": float(np.mean(times)) if times else None,
            "validated_speed_scale": tuner.best,
            "deadline_misses": sum(record.get("deadline_misses", 0) for record in runs),
            "takeoff_failures": sum(
                record.get("phase") == "takeoff" and not record["takeoff_detected"]
                for record in runs
            ),
        }
    temporary = output / "report.tmp"
    temporary.write_text(json.dumps({"summary": summaries, "trials": records}, indent=2) + "\n")
    temporary.replace(output / "report.json")


def parse_args() -> argparse.Namespace:
    """Validate the finite trial budget and bounded speed search before connecting hardware."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="level2.toml")
    parser.add_argument("--controllers", nargs="+")
    parser.add_argument("--trials", type=int, default=6, help="Maximum flights per controller")
    parser.add_argument("--repeats", type=int, default=2, help="Clean flights to validate a speed")
    parser.add_argument("--initial-speed", type=float, default=0.5)
    parser.add_argument("--min-speed", type=float, default=0.25)
    parser.add_argument("--max-speed", type=float, default=1.0)
    parser.add_argument("--speed-step", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--no-progress", type=float, default=15.0)
    parser.add_argument("--takeoff-timeout", type=float, default=8.0)
    parser.add_argument(
        "--takeoff-height",
        type=float,
        default=0.15,
        help="Measured height gain in metres required to confirm takeoff",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/hardware" / time.strftime("%Y%m%d-%H%M%S", time.gmtime()),
    )
    parser.add_argument("--fly", action="store_true", help="Enable interactive hardware flights")
    args = parser.parse_args()
    values = (
        args.min_speed,
        args.initial_speed,
        args.max_speed,
        args.speed_step,
        args.timeout,
        args.no_progress,
        args.takeoff_timeout,
        args.takeoff_height,
    )
    if not all(math.isfinite(value) and value > 0 for value in values):
        parser.error("Speed and time limits must be finite and positive")
    if not 0 < args.min_speed <= args.initial_speed <= args.max_speed <= 1:
        parser.error("Require 0 < min-speed <= initial-speed <= max-speed <= 1")
    if args.repeats < 2 or args.trials < args.repeats:
        parser.error("Require repeats >= 2 and trials >= repeats")
    return args


def main() -> None:
    """Evaluate selected controllers with manual recovery and persist deployable tuning."""
    from lsy_drone_racing.utils import load_config, load_controller

    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_file():
        config_path = ROOT / "config" / config_path
    base = load_config(config_path)
    if len(base.deploy.drones) != 1 or len(base.env.track.drones) != 1:
        raise ValueError("This runner supports exactly one drone")
    if not math.isfinite(base.env.freq) or base.env.freq <= 0:
        raise ValueError("env.freq must be finite and positive")
    controllers = [Path(name) for name in (args.controllers or [base.controller.file])]
    controllers = [
        path if path.is_file() else ROOT / "lsy_drone_racing/control" / path for path in controllers
    ]
    for path in controllers:
        if path.name not in SUPPORTED or not path.is_file():
            raise ValueError(f"Unsupported controller {path}; supported: {', '.join(SUPPORTED)}")
    if len({path.name for path in controllers}) != len(controllers):
        raise ValueError("Specify each controller only once")
    print(
        f"Config: {config_path.resolve()}\nControllers: {[p.name for p in controllers]}\n"
        f"Up to {args.trials} flights each, {args.repeats} clean flights per speed; "
        f"speed range {args.min_speed}–{args.max_speed}; output: {args.output}"
    )
    if not args.fly:
        print("Plan only. Add --fly in a deploy shell to connect hardware.")
        return

    import gymnasium
    import rclpy
    import toml

    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "base.toml").open("w") as handle:
        toml.dump(base.to_dict(), handle)
    records: list[dict] = []
    tuners: dict[str, SpeedTuner] = {}
    limits = Limits(
        timeout=args.timeout,
        no_progress=args.no_progress,
        takeoff_timeout=args.takeoff_timeout,
        takeoff_height=args.takeoff_height,
        check_start_position=config_path.name != "level3.toml",
    )
    home = np.asarray(base.env.track.drones[0]["pos"], dtype=float)
    if home[2] + limits.takeoff_height >= base.env.track.safety_limits.pos_limit_high[2]:
        raise ValueError("Takeoff detection height must be below the configured altitude limit")
    rclpy.init()
    try:
        for path in controllers:
            tuner = SpeedTuner(
                args.initial_speed, args.min_speed, args.max_speed, args.speed_step, args.repeats
            )
            tuners[path.name] = tuner
            controller_cls = load_controller(path)
            for trial in range(1, args.trials + 1):
                config = scaled_config(base, path, tuner.candidate)
                # Level 3 uses a placeholder nominal start; retain the other environment checks.
                config.deploy.check_drone_start_pos = limits.check_start_position
                config.deploy.check_race_track = True
                print(f"\n{path.name}: flight {trial}, speed scale {tuner.candidate:.2f}")
                env = gymnasium.make(
                    "RealDroneRacing-v0",
                    drones=config.deploy.drones,
                    freq=config.env.freq,
                    track=config.env.track,
                    randomizations=config.env.randomizations,
                    dynamics=config.sim.dynamics,
                    sensor_range=config.env.sensor_range,
                    control_mode=config.env.control_mode,
                )
                handed_to_trial = False
                try:
                    if not confirm_start(env, home, config, limits):
                        return
                    handed_to_trial = True
                    record, samples = run_trial(env, controller_cls, config, home, limits, rclpy.ok)
                finally:
                    if not handed_to_trial:
                        close_trial(env, False)
                record.update(controller=path.name, trial=trial, speed_scale=tuner.candidate)
                record["automatic_success"] = record["success"]
                record["success"] = False  # Until the human has confirmed a clean flight.
                records.append(record)
                np.savez_compressed(args.output / f"{path.stem}-{trial:03d}.npz", **samples)
                write_report(args.output, records, tuners)
                print(json.dumps(record, indent=2))
                if record["status"] == "interrupted":
                    return
                stop_reason = session_stop_reason(record)
                if stop_reason:
                    raise RuntimeError(f"Session stopped: {stop_reason}")
                # Hardware is stopped/disconnected before waiting for a human.
                try:
                    answer = input("Was the flight collision-free with normal hardware? [y/N/q]: ")
                except (EOFError, KeyboardInterrupt):
                    record.update(success=False, operator_verdict="unconfirmed")
                    write_report(args.output, records, tuners)
                    raise
                record["operator_verdict"] = answer.strip().lower()
                record["success"] = (
                    record["automatic_success"] and record["operator_verdict"] == "y"
                )
                tuner.update(record["success"])
                if tuner.best is not None:
                    accepted = scaled_config(base, path, tuner.best)
                    accepted.deploy.check_drone_start_pos = limits.check_start_position
                    accepted.deploy.check_race_track = True
                    with (args.output / f"{path.stem}-validated.toml").open("w") as handle:
                        toml.dump(accepted.to_dict(), handle)
                write_report(args.output, records, tuners)
                if record["operator_verdict"] == "q":
                    return
                if tuner.done:
                    break
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Reposition/inspect manually before another flight.")
    finally:
        write_report(args.output, records, tuners)
        if rclpy.ok():
            rclpy.shutdown()
        print(f"Results saved to {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
