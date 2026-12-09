"""Exercise the MPCC++ file entry point through the real simulation command interface."""

from pathlib import Path

import gymnasium
import numpy as np
import pytest
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.utils import load_config, load_controller


@pytest.mark.integration
@pytest.mark.parametrize("nominal", [True, False], ids=["nominal", "disturbed"])
def test_mpcc_completes_level2_without_stopping_before_gate_four(nominal: bool):
    """Keep moving through the pole approach with nominal and disturbed dynamics."""
    root = Path(__file__).parents[2]
    config = load_config(root / "config/level2.toml")
    config.sim.render = False
    controller_type = load_controller(root / "lsy_drone_racing/control/mpcc++.py")
    env = JaxToNumpy(
        gymnasium.make(
            config.env.id,
            freq=config.env.freq,
            sim_config=config.sim,
            sensor_range=config.env.sensor_range,
            control_mode=config.env.control_mode,
            track=config.env.track,
            randomizations=None if nominal else config.env.get("randomizations"),
            disturbances=None if nominal else config.env.get("disturbances"),
            seed=11,
        )
    )
    try:
        obs, info = env.reset(seed=11)
        controller = controller_type(obs, info, config)
        slow_steps = 0
        gate_four_minimum_speed = float("inf")
        gate_times = []
        for step in range(1000):
            action = controller.compute_control(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            controller.step_callback(action, obs, reward, terminated, truncated, info)
            passed = int(obs["n_gates_passed"])
            speed = float(np.linalg.norm(obs["vel"]))
            while len(gate_times) < passed:
                gate_times.append((step + 1) / config.env.freq)
            if passed == 3:
                gate_four_minimum_speed = min(gate_four_minimum_speed, speed)
            slow_steps += int(0 < passed < len(obs["gate_sequence"]) and speed < 0.15)
            if terminated or truncated:
                break
        assert int(obs["n_gates_passed"]) == len(obs["gate_sequence"]), (
            f"MPCC passed {int(obs['n_gates_passed'])} gates; "
            f"last status: {controller.last_solver_status}"
        )
        assert (step + 1) / config.env.freq < (7.0 if nominal else 8.0)
        assert slow_steps == 0
        assert gate_four_minimum_speed > 0.35
        assert gate_times[3] - gate_times[2] < 2.4
        assert controller.qp_failures == 0
        if nominal:
            assert controller.braking_commands < 10
    finally:
        env.close()
