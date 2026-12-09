"""Compare acceleration MPCC, the previous rigid-body MPCC, and state MPC on fixed seeds."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import fields
from pathlib import Path

import gymnasium
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.control.acceleration_mpcc import MPCCController
from lsy_drone_racing.control.acceleration_mpcc_acados import ContouringSettings
from lsy_drone_racing.control.mpcc import MPCCController as RigidBodyMPCCController
from lsy_drone_racing.control.mpcc_acados import MPCCSettings
from lsy_drone_racing.control.state_controller_main import StateController
from lsy_drone_racing.utils import load_config


def benchmark(
    config_name: str,
    seeds: list[int],
    nominal: bool,
    max_time: float,
    controller_settings: dict | None = None,
    formulation: str = "acceleration",
) -> list[dict]:
    """Run the actual environment interface without changing observations or track limits."""
    config = load_config(Path(__file__).resolve().parents[1] / "config" / config_name)
    config.sim.render = False
    controller_types = {
        "acceleration": MPCCController,
        "rigid-body": RigidBodyMPCCController,
        "state": StateController,
    }
    if formulation not in controller_types:
        raise ValueError(f"Unknown formulation: {formulation}")
    settings_type = MPCCSettings if formulation == "rigid-body" else ContouringSettings
    allowed = {"mpc_steps", "mpc_dt"}
    if formulation != "state":
        allowed |= {f"mpcc_{field.name}" for field in fields(settings_type)}
    for name, value in (controller_settings or {}).items():
        key = name if name.startswith(("mpcc_", "mpc_")) else f"mpcc_{name}"
        if key not in allowed:
            raise ValueError(f"Unknown controller setting: {name}")
        config.controller[key] = value
    results = []
    env = JaxToNumpy(
        gymnasium.make(
            config.env.id,
            freq=config.env.freq,
            sim_config=config.sim,
            sensor_range=config.env.sensor_range,
            control_mode=config.env.control_mode,
            track=config.env.track,
            seed=seeds[0],
            randomizations=None if nominal else config.env.get("randomizations"),
            disturbances=None if nominal else config.env.get("disturbances"),
        )
    )
    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            controller = controller_types[formulation](obs, info, config)
            calls, native, gate_times, gate_speeds = [], [], [], []
            leg_minimum_speeds = np.full(len(obs["gate_sequence"]) - 1, np.inf)
            failures = Counter()
            previous_failures = slow_steps = 0
            max_speed = 0.0
            peak_rate = peak_rotor_force = peak_command_force = 0.0
            near_force_limit_steps = 0
            for step in range(max(1, int(max_time * config.env.freq))):
                start = time.perf_counter()
                action = controller.compute_control(obs, info)
                calls.append(time.perf_counter() - start)
                native.append(controller.mpc_solve_time_s)
                if formulation == "rigid-body":
                    peak_rotor_force = max(
                        peak_rotor_force, float(np.max(controller._rotor_thrust))
                    )
                    peak_command_force = max(
                        peak_command_force, float(np.max(controller._commanded_rotor_thrust))
                    )
                    near_force_limit_steps += int(
                        np.max(controller._rotor_thrust) >= 0.95 * controller._model.thrust_max
                    )
                if controller.solver_failures > previous_failures:
                    status = controller.last_solver_status
                    if "violation" in status:
                        component = status.rsplit("(", 1)[-1].rstrip(")")
                        mode = (
                            "validated backup"
                            if status.startswith("validated previous")
                            else "rejected plan"
                        )
                        status = f"{mode}: {component}"
                    failures[status] += 1
                    previous_failures = controller.solver_failures
                obs, reward, terminated, truncated, info = env.step(action)
                controller.step_callback(action, obs, reward, terminated, truncated, info)
                elapsed = (step + 1) / config.env.freq
                passed = int(obs["n_gates_passed"])
                speed = float(np.linalg.norm(obs["vel"]))
                max_speed = max(max_speed, speed)
                peak_rate = max(peak_rate, float(np.max(np.abs(obs["ang_vel"]))))
                slow_steps += int(0 < passed < len(obs["gate_sequence"]) and speed < 0.15)
                if 0 < passed < len(obs["gate_sequence"]):
                    leg_minimum_speeds[passed - 1] = min(leg_minimum_speeds[passed - 1], speed)
                while len(gate_times) < passed:
                    gate_times.append(elapsed)
                    gate_speeds.append(speed)
                if terminated or truncated:
                    break
            settings = getattr(controller, "_settings", None)
            result = dict(
                formulation=formulation,
                config=config_name,
                seed=seed,
                nominal_dynamics=nominal,
                randomized_track=bool(config.env.track.randomize),
                horizon_steps=controller._horizon_steps,
                prediction_dt=controller._prediction_dt,
                control_hz=config.env.freq,
                mpcc_settings=vars(settings) if settings is not None else {},
                success=passed == len(obs["gate_sequence"]),
                time_s=elapsed,
                gates=passed,
                gate_times_s=gate_times,
                gate_speeds_m_s=gate_speeds,
                minimum_speed_between_gates_m_s=[
                    float(value) if np.isfinite(value) else None for value in leg_minimum_speeds
                ],
                max_speed_m_s=max_speed,
                max_measured_body_rate_rad_s=peak_rate,
                max_estimated_rotor_thrust_n=peak_rotor_force
                if formulation == "rigid-body"
                else None,
                max_commanded_rotor_thrust_n=peak_command_force
                if formulation == "rigid-body"
                else None,
                rotor_thrust_limit_n=(
                    controller._model.thrust_max if formulation == "rigid-body" else None
                ),
                estimated_force_near_limit_steps=(
                    near_force_limit_steps if formulation == "rigid-body" else None
                ),
                slow_between_gates_steps=slow_steps,
                solver_failures=controller.solver_failures,
                qp_failures=getattr(controller, "qp_failures", None),
                braking_commands=getattr(controller, "braking_commands", None),
                tracking_recoveries=getattr(controller, "tracking_recoveries", None),
                backup_commands=getattr(controller, "backup_commands", None),
                estimated_mass_kg=getattr(controller, "estimated_mass", None),
                failure_details=dict(failures),
                mean_call_ms=1000 * float(np.mean(calls)),
                p95_call_ms=1000 * float(np.percentile(calls, 95)),
                max_call_ms=1000 * max(calls),
                mean_native_ms=1000 * float(np.mean(native)),
                deadline_misses=int(np.sum(np.asarray(calls) > 1 / config.env.freq)),
            )
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        env.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="level2.toml")
    parser.add_argument(
        "--formulation", choices=["acceleration", "rigid-body", "state"], default="acceleration"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 12])
    parser.add_argument(
        "--nominal",
        action="store_true",
        help="Disable perturbations while retaining configured track randomization.",
    )
    parser.add_argument("--max-time", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--settings",
        type=json.loads,
        default={},
        help="JSON object of controller setting overrides.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.max_time) or args.max_time <= 0:
        parser.error("--max-time must be finite and positive")
    if not isinstance(args.settings, dict):
        parser.error("--settings must be a JSON object")
    records = benchmark(
        args.config, args.seeds, args.nominal, args.max_time, args.settings, args.formulation
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2) + "\n")
