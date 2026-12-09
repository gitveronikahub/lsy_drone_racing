"""Evaluate a controller on reproducible seeds without changing competition evaluation.

Example:
    python scripts/benchmark_controller.py --runs 20 --start-seed 100 --output /tmp/mpc.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.utils import load_config, load_controller


def benchmark(
    controller_file: Path,
    config_file: Path,
    start_seed: int,
    runs: int,
    async_planning: bool | None = None,
) -> dict:
    """Measure completion, simulation time, solver failures, and controller latency."""
    config = load_config(config_file)
    config.sim.render = False
    if async_planning is not None:
        config.controller.async_planning = async_planning
    paced = bool(config.controller.get("async_planning", False))
    controller_cls = load_controller(controller_file)
    env = JaxToNumpy(
        gymnasium.make(
            config.env.id,
            freq=config.env.freq,
            sim_config=config.sim,
            sensor_range=config.env.sensor_range,
            control_mode=config.env.control_mode,
            track=config.env.track,
            disturbances=config.env.get("disturbances"),
            randomizations=config.env.get("randomizations"),
            seed=start_seed,
        )
    )
    records, control_times = [], []
    controller = None
    try:
        for seed in range(start_seed, start_seed + runs):
            obs, info = env.reset(seed=seed)
            started = time.perf_counter()
            controller = controller_cls(obs, info, config)
            initialization_ms = (time.perf_counter() - started) * 1000
            elapsed, gate_times = [], []
            progress = int(obs["n_gates_passed"])
            steps = 0
            while True:
                started = time.perf_counter()
                loop_started = started
                action = controller.compute_control(obs, info)
                compute_time = time.perf_counter() - started
                obs, reward, terminated, truncated, info = env.step(action)
                started = time.perf_counter()
                finished = controller.step_callback(
                    action, obs, reward, terminated, truncated, info
                )
                elapsed.append(compute_time + time.perf_counter() - started)
                steps += 1
                if int(obs["n_gates_passed"]) != progress:
                    progress = int(obs["n_gates_passed"])
                    gate_times.append(steps / config.env.freq)
                if terminated or truncated or finished:
                    break
                if paced:
                    time.sleep(max(0.0, 1 / config.env.freq - (time.perf_counter() - loop_started)))
            success = progress == len(obs["gate_sequence"])
            record = {
                "seed": seed,
                "success": success,
                "time_s": steps / config.env.freq,
                "gates_passed": progress,
                "gate_times_s": gate_times,
                "initialization_ms": initialization_ms,
                "solver_failures": getattr(controller, "solver_failures", None),
            }
            records.append(record)
            control_times.extend(elapsed)
            print(
                f"seed={seed}: {'finished' if success else 'failed'} "
                f"time={record['time_s']:.2f}s gates={progress}",
                flush=True,
            )
            controller.episode_callback()
    finally:
        if controller is not None and hasattr(controller, "close"):
            controller.close()
        env.close()
    successful_times = [record["time_s"] for record in records if record["success"]]
    latency_ms = np.asarray(control_times) * 1000
    return {
        "controller": str(controller_file),
        "config": str(config_file),
        "paced": paced,
        "runs": runs,
        "start_seed": start_seed,
        "success_rate": len(successful_times) / runs,
        "mean_success_time_s": float(np.mean(successful_times)) if successful_times else None,
        "control_mean_ms": float(np.mean(latency_ms)),
        "control_p99_ms": float(np.percentile(latency_ms, 99)),
        "control_max_ms": float(np.max(latency_ms)),
        "deadline_misses": int(np.count_nonzero(latency_ms > 1000 / config.env.freq)),
        "control_steps": len(control_times),
        "episodes": records,
    }


def main() -> None:
    """Parse the controller, config, and seed range and optionally save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default="state_controller.py")
    parser.add_argument("--config", default="level2.toml")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--async-planning", action="store_true", default=None)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    root = Path(__file__).resolve().parents[1]
    controller = Path(args.controller)
    if not controller.is_file():
        controller = root / "lsy_drone_racing/control" / controller
    config = Path(args.config)
    if not config.is_file():
        config = root / "config" / config
    report = benchmark(
        controller.resolve(), config.resolve(), args.start_seed, args.runs, args.async_planning
    )
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
