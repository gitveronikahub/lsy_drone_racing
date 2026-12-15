"""Evaluate a logged real-world or simulated flight and replay it in the 3D simulator."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium
import matplotlib.pyplot as plt
import numpy as np
from crazyflow.sim.visualize import draw_line, draw_points

import lsy_drone_racing  # noqa: F401
from lsy_drone_racing.utils import load_config


def find_latest_log(log_dir: Path = Path("flight_logs")) -> Path:
    """Find the most recently written flight archive."""
    files = sorted(log_dir.glob("flight_*.npz"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No flight logs found in {log_dir.resolve()}")
    return files[-1]


def load_flight_log(path: Path) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """Load state-controller or MPCC telemetry without unpickling objects."""
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    n_snaps = int(data.get("num_route_snapshots", 0))
    snapshots = [data[f"route_snap_{i}"] for i in range(n_snaps)]
    return data, snapshots


def get_time_axis(data: dict[str, np.ndarray]) -> tuple[np.ndarray, str]:
    """Choose measured observation times, simulation ticks, or wall time."""
    obs_t = data["observation_time"]
    if np.all(np.isfinite(obs_t)) and len(obs_t) > 1:
        return obs_t - obs_t[0], "Observation Read Time (s)"
    is_real_time = bool(np.asarray(data.get("meta_real_time", False)).item())
    if not is_real_time and "tick" in data and "meta_dt" in data:
        return data["tick"].astype(np.float64) * float(data["meta_dt"]), "Simulation Time (s)"
    wall_t = data["wall_time"]
    return wall_t - wall_t[0], "Wall Time (s)"


def print_evaluation(path: Path, data: dict[str, np.ndarray]) -> None:
    """Report tracking, timing, gate passage, and solver health."""
    t, time_label = get_time_axis(data)
    pos = data["pos"]
    vel = data["vel"]
    ref_pos = data["ref_pos"]
    ref_vel = data["ref_vel"]
    cmd = data["command"]
    dist = data["disturbance"]
    n_passed = data["n_gates_passed"]
    gate_seq = data["meta_gate_sequence"]

    pos_err = np.linalg.norm(pos - ref_pos, axis=1)
    vel_err = np.linalg.norm(vel - ref_vel, axis=1)
    speed = np.linalg.norm(vel, axis=1)
    cmd_norm = np.linalg.norm(cmd, axis=1)
    dist_norm = np.linalg.norm(dist, axis=1)

    dt_samples = np.diff(t) if len(t) > 1 else np.array([float(data["meta_dt"])])
    wall_t = data["wall_time"]
    wall_dur = float(wall_t[-1] - wall_t[0]) if len(wall_t) > 1 else 0.0
    loop_ms = data["compute_time_s"] * 1000.0
    mpc_ms = data["mpc_solve_time_s"] * 1000.0
    age_ms = data["obs_age"] * 1000.0

    print("\n" + "=" * 68)
    print(f"FLIGHT EVALUATION REPORT: {path.name}")
    print("=" * 68)
    print(
        f"Samples        : {len(t)} ticks | Duration: {t[-1]:.3f} s ({time_label}) | "
        f"Wall: {wall_dur:.2f} s"
    )
    print(
        f"Effective Rate : {1.0 / max(np.mean(dt_samples), 1e-6):.1f} Hz "
        f"(dt std: {np.std(dt_samples) * 1000:.2f} ms)"
    )
    final_passed = int(data.get("meta_final_n_gates_passed", n_passed[-1]))
    print(f"Gates Passed   : {final_passed} / {len(gate_seq)}")

    pass_events = np.flatnonzero(np.diff(n_passed) > 0) + 1
    if len(pass_events):
        print("\n--- Gate Crossing Splits ---")
        prev_t = 0.0
        for pass_num, idx in enumerate(pass_events):
            gate_id = int(gate_seq[min(pass_num, len(gate_seq) - 1)])
            gate_center = data["gates_pos"][idx, gate_id]
            offset = float(np.linalg.norm(pos[idx] - gate_center))
            split = t[idx] - prev_t
            prev_t = t[idx]
            print(
                f"  Pass {pass_num + 1} (Gate {gate_id}): t = {t[idx]:6.3f} s "
                f"(split +{split:5.3f} s) | speed = {speed[idx]:4.2f} m/s | "
                f"center offset = {offset * 100:5.1f} cm"
            )

    print("\n--- Tracking & Dynamics ---")
    print(
        f"Position Error : RMSE = {np.sqrt(np.mean(pos_err**2)) * 100:5.1f} cm | "
        f"Max = {np.max(pos_err) * 100:5.1f} cm"
    )
    print(
        f"Velocity Error : RMSE = {np.sqrt(np.mean(vel_err**2)):5.2f} m/s | "
        f"Max = {np.max(vel_err):5.2f} m/s"
    )
    print(
        f"Peak Speed     : {np.max(speed):5.2f} m/s | Peak Accel Cmd: {np.max(cmd_norm):5.2f} m/s²"
    )
    print(
        f"Disturbance Est: Mean = {np.mean(dist_norm):5.2f} m/s² | "
        f"Max = {np.max(dist_norm):5.2f} m/s² | Final = {np.round(dist[-1], 2)}"
    )

    print("\n--- Real-Time Compute & Observation Reads ---")
    print(
        f"Read-to-log Age: Mean = {np.mean(age_ms):5.2f} ms | "
        f"P95 = {np.percentile(age_ms, 95):5.2f} ms | Max = {np.max(age_ms):5.2f} ms"
    )
    print(f"Control Loop   : Mean = {np.mean(loop_ms):5.2f} ms | Max = {np.max(loop_ms):5.2f} ms")
    print(f"MPC Solve Time : Mean = {np.mean(mpc_ms):5.2f} ms | Max = {np.max(mpc_ms):5.2f} ms")
    print(
        f"Solver Failures: {int(data['solver_failures'][-1])} | "
        f"Planning Failures: {int(data['planning_failures'][-1])}"
    )
    if "qp_failures" in data:
        print(
            f"MPCC QP Failures: {int(data['qp_failures'][-1])} | "
            f"Tracking Recoveries: {int(data['tracking_recoveries'][-1])} | "
            f"Braking Commands: {int(data['braking_commands'][-1])}"
        )
    print_sensor_evaluation(data)
    print("=" * 68 + "\n")


def sensor_stream_diagnostics(data: dict[str, np.ndarray], stream: str) -> dict:
    """Measure timestamp gaps and raw steps; these are diagnostics, not noise estimates."""
    prefix = f"{stream}_stream_"
    stamp = data.get(prefix + "stamp_s", np.array([]))
    receive = data.get(prefix + "receive_time", np.array([]))
    if not len(stamp):
        return {"samples": 0}
    source_dt = np.diff(stamp)
    receive_dt = np.diff(receive)
    positive = source_dt[np.isfinite(source_dt) & (source_dt > 0)]
    nominal = float(np.median(positive)) if len(positive) else np.nan
    receive_positive = receive_dt[np.isfinite(receive_dt) & (receive_dt > 0)]
    receive_nominal = float(np.median(receive_positive)) if len(receive_positive) else np.nan
    result = {
        "samples": len(stamp),
        "duplicate_stamps": int(np.count_nonzero(source_dt == 0)),
        "backwards_stamps": int(np.count_nonzero(source_dt < 0)),
        "source_gaps": int(np.count_nonzero(source_dt > 3 * nominal)),
        "receipt_gaps": int(np.count_nonzero(receive_dt > 3 * receive_nominal)),
        "nominal_period_s": nominal,
        "max_receipt_gap_s": float(np.max(receive_positive)) if len(receive_positive) else np.nan,
        "invalid_stamps": int(np.count_nonzero(~np.isfinite(stamp) | (stamp <= 0))),
        "invalid_samples": int(np.count_nonzero(~data[prefix + "valid"])),
    }
    if prefix + "pos" in data:
        position = data.get(prefix + "pos", np.empty((0, 3)))
        steps = np.linalg.norm(np.diff(position, axis=0), axis=1)
        finite = steps[np.isfinite(steps)]
        result["max_position_step_m"] = float(np.max(finite)) if len(finite) else np.nan
    return result


def matched_sensor_residuals(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compare nearest local receipts in a common frame without assuming source clock sync."""
    raw_t = data.get("mocap_stream_receive_time", np.array([]))
    est_t = data.get("estimator_pose_stream_receive_time", np.array([]))
    if not len(raw_t) or not len(est_t):
        return np.empty(0), np.empty((0, 3))
    indices = np.searchsorted(est_t, raw_t)
    right = np.clip(indices, 0, len(est_t) - 1)
    left = np.clip(indices - 1, 0, len(est_t) - 1)
    nearest = np.where(np.abs(est_t[left] - raw_t) < np.abs(est_t[right] - raw_t), left, right)
    same_frame = data["mocap_stream_frame_id"] == data["estimator_pose_stream_frame_id"][nearest]
    valid = (
        same_frame
        & (data["mocap_stream_frame_id"] != "")
        & data["mocap_stream_valid"]
        & data["estimator_pose_stream_valid"][nearest]
        & (np.abs(est_t[nearest] - raw_t) <= 2 * float(data["meta_dt"]))
    )
    residual = data["mocap_stream_pos"] - data["estimator_pose_stream_pos"][nearest]
    return raw_t[valid], residual[valid]


def print_sensor_evaluation(data: dict[str, np.ndarray]) -> None:
    """Report raw/filtered stream coverage and avoid labelling read time as Vicon latency."""
    print("\n--- Native-Rate Mocap / Estimator Diagnostics ---")
    for stream in ("mocap", "estimator_pose", "estimator_twist"):
        stats = sensor_stream_diagnostics(data, stream)
        if not stats["samples"]:
            print(f"{stream}: no native sensor messages recorded")
            continue
        print(
            f"{stream}: {stats['samples']} messages | "
            f"median source period {stats['nominal_period_s'] * 1000:.2f} ms | "
            f"invalid samples/stamps {stats['invalid_samples']}/{stats['invalid_stamps']} | "
            f"duplicate stamps {stats['duplicate_stamps']} | "
            f"backwards stamps {stats['backwards_stamps']}"
        )
        print(
            f"  Gaps >3x median: source {stats['source_gaps']}, receipt {stats['receipt_gaps']} | "
            f"max receipt gap {stats['max_receipt_gap_s'] * 1000:.2f} ms"
        )
        if "max_position_step_m" in stats:
            print(f"  Maximum raw position step: {stats['max_position_step_m'] * 100:.2f} cm")
        age = data.get(f"{stream}_age_s", np.array([]))
        finite_age = age[np.isfinite(age)]
        if len(finite_age):
            print(
                f"  Local receipt age: P95 {np.percentile(finite_age, 95) * 1000:.2f} ms | "
                f"max {np.max(finite_age) * 1000:.2f} ms"
            )
    _, residual = matched_sensor_residuals(data)
    if len(residual):
        norm = np.linalg.norm(residual, axis=1)
        print(
            f"Receipt-aligned raw/estimated position difference: "
            f"RMS {np.sqrt(np.mean(norm**2)) * 100:.2f} cm | max {np.max(norm) * 100:.2f} cm"
        )
        print("  Includes timing/filter delay and real motion; it is not measurement-noise RMS.")
    error = str(data.get("meta_sensor_capture_error", ""))
    if error:
        print(f"Sensor capture error: {error}")


def plot_sensor_telemetry(data: dict[str, np.ndarray]) -> None:
    """Expose raw pose jitter, finite differences, quaternion quality, and message timing."""
    raw_t = data.get("mocap_stream_receive_time", np.array([]))
    if not len(raw_t):
        return
    origin = data["wall_time"][0]
    raw_pos = data["mocap_stream_pos"]
    raw_stamp = data["mocap_stream_stamp_s"]
    est_t = data.get("estimator_pose_stream_receive_time", np.array([]))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig.suptitle("Raw Vicon / mocap and estimator diagnostics (local receipt time)")
    for axis, color in enumerate(("tab:blue", "tab:orange", "tab:green")):
        axes[0, 0].plot(
            raw_t - origin, raw_pos[:, axis], color=color, alpha=0.6, label=f"Raw {'xyz'[axis]}"
        )
        if len(est_t):
            axes[0, 0].plot(
                est_t - origin,
                data["estimator_pose_stream_pos"][:, axis],
                color=color,
                ls="--",
                label=f"Estimated {'xyz'[axis]}",
            )
    axes[0, 0].set_title("Raw and estimated position (check frame_id before comparing)")
    axes[0, 0].set_ylabel("Position (m)")
    delta = np.diff(raw_stamp)
    valid = np.isfinite(delta) & (delta > 0)
    speed = np.full(len(delta), np.nan)
    speed[valid] = np.linalg.norm(np.diff(raw_pos, axis=0)[valid] / delta[valid, None], axis=1)
    axes[0, 1].plot(raw_t[1:] - origin, speed, label="Raw finite-difference speed")
    twist_t = data.get("estimator_twist_stream_receive_time", np.array([]))
    if len(twist_t):
        axes[0, 1].plot(
            twist_t - origin,
            np.linalg.norm(data["estimator_twist_stream_vel"], axis=1),
            ls="--",
            label="Estimated speed",
        )
    quat = data["mocap_stream_quat"]
    norms = np.linalg.norm(quat, axis=1)
    quat_valid = valid & (norms[:-1] > 1e-8) & (norms[1:] > 1e-8)
    angular_speed = np.full(len(delta), np.nan)
    dot = np.sum(quat[:-1][quat_valid] * quat[1:][quat_valid], axis=1)
    cosine = np.clip(np.abs(dot) / (norms[:-1][quat_valid] * norms[1:][quat_valid]), 0, 1)
    angular_speed[quat_valid] = np.degrees(2 * np.arccos(cosine)) / delta[quat_valid]
    angular_axis = axes[0, 1].twinx()
    angular_axis.plot(
        raw_t[1:] - origin,
        angular_speed,
        color="tab:orange",
        alpha=0.5,
        label="Raw angular speed (quaternion sign invariant)",
    )
    if len(twist_t):
        angular_axis.plot(
            twist_t - origin,
            np.degrees(np.linalg.norm(data["estimator_twist_stream_ang_vel"], axis=1)),
            color="tab:red",
            ls="--",
            alpha=0.6,
            label="Estimated angular speed",
        )
    angular_axis.set_ylabel("Angular speed (deg/s)")
    angular_axis.legend(loc="lower right", fontsize=8)
    axes[0, 1].set_title("Unfiltered pose derivatives (motion and measurement noise)")
    axes[0, 1].set_ylabel("Speed (m/s)")
    axes[1, 0].plot(raw_t[1:] - origin, delta * 1000, label="Source stamp interval")
    axes[1, 0].plot(raw_t[1:] - origin, np.diff(raw_t) * 1000, label="Local receipt interval")
    axes[1, 0].set_title("Repeated stamps, reordering, and gaps")
    axes[1, 0].set_ylabel("Message interval (ms)")
    quat_norm = np.linalg.norm(data["mocap_stream_quat"], axis=1)
    axes[1, 1].plot(raw_t - origin, quat_norm, label="Raw quaternion norm")
    axes[1, 1].axhline(1, color="gray", ls=":")
    residual_t, residual = matched_sensor_residuals(data)
    if len(residual):
        other = axes[1, 1].twinx()
        other.plot(
            residual_t - origin,
            np.linalg.norm(residual, axis=1) * 100,
            color="tab:red",
            alpha=0.6,
            label="Receipt-aligned pose difference",
        )
        other.set_ylabel("Raw/estimated position difference (cm)")
        other.legend(loc="lower right", fontsize=8)
    axes[1, 1].set_title("Quaternion quality and raw/filtered position difference")
    for ax in axes.flat:
        ax.set_xlabel("Local receipt time relative to first command (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)


def plot_telemetry(path: Path, data: dict[str, np.ndarray], snapshots: list[np.ndarray]) -> None:
    """Plot the route, tracking reference, inputs, and timing."""
    t, time_label = get_time_axis(data)
    pos = data["pos"]
    vel = data["vel"]
    ref_pos = data["ref_pos"]
    cmd = data["command"]
    est_acc = data["estimated_acc"]
    dist = data["disturbance"]
    n_passed = data["n_gates_passed"]
    pass_times = t[np.flatnonzero(np.diff(n_passed) > 0) + 1]

    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    fig.suptitle(f"Flight Telemetry & Evaluation — {path.name}", fontsize=13, fontweight="bold")

    # 1. Top-down XY path + gates + obstacles
    ax1 = fig.add_subplot(2, 2, 1)
    if snapshots:
        ax1.plot(snapshots[-1][:, 0], snapshots[-1][:, 1], "g--", lw=1.5, label="Planned Route")
    sc = ax1.scatter(
        pos[:, 0], pos[:, 1], c=np.linalg.norm(vel, axis=1), cmap="plasma", s=14, label="Flown Path"
    )
    plt.colorbar(sc, ax=ax1, label="Speed (m/s)")
    gates = data["gates_pos"][-1]
    obstacles = data["obstacles_pos"][-1]
    ax1.scatter(
        gates[:, 0], gates[:, 1], c="cyan", edgecolors="black", s=90, marker="s", label="Gates"
    )
    for idx, g in enumerate(gates):
        ax1.annotate(f"G{idx}", (g[0] + 0.05, g[1] + 0.05), fontsize=9, fontweight="bold")
    if len(obstacles):
        ax1.scatter(obstacles[:, 0], obstacles[:, 1], c="red", s=60, marker="x", label="Obstacles")
    ax1.set_title("Top-Down Trajectory (X-Y)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    # 2. Position tracking vs reference
    ax2 = fig.add_subplot(2, 2, 2)
    for axis, name, color in zip(
        range(3), ("X", "Y", "Z"), ("tab:blue", "tab:orange", "tab:green")
    ):
        ax2.plot(t, pos[:, axis], color=color, label=f"{name} actual")
        ax2.plot(t, ref_pos[:, axis], color=color, ls="--", alpha=0.65, label=f"{name} ref")
    for pt in pass_times:
        ax2.axvline(pt, color="gray", ls=":", alpha=0.6)
    ax2.set_title("Position Tracking (Dotted Lines = Gate Passes)")
    ax2.set_xlabel(time_label)
    ax2.set_ylabel("Position (m)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=3, fontsize=8)

    # 3. Acceleration & learned disturbance
    ax3 = fig.add_subplot(2, 2, 3)
    for axis, name, color in zip(
        range(3), ("X", "Y", "Z"), ("tab:blue", "tab:orange", "tab:green")
    ):
        ax3.plot(t, cmd[:, axis], color=color, alpha=0.55, label=f"Cmd {name}")
        ax3.plot(t, dist[:, axis], color=color, lw=2.0, label=f"Disturbance {name}")
    ax3.plot(t, np.linalg.norm(est_acc, axis=1), "k--", lw=1.0, alpha=0.6, label="|Est Accel|")
    ax3.set_title("Commanded Acceleration & Learned Disturbance")
    ax3.set_xlabel(time_label)
    ax3.set_ylabel("Acceleration (m/s²)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(ncol=2, fontsize=8)

    # 4. Real-time loop and actual local sensor receipt ages
    ax4 = fig.add_subplot(2, 2, 4)
    budget_ms = float(data["meta_dt"]) * 1000.0
    ax4.plot(t, data["compute_time_s"] * 1000.0, label="Total compute_control (ms)")
    ax4.plot(t, data["mpc_solve_time_s"] * 1000.0, label="MPC solve (ms)")
    ax4.plot(t, data["obs_age"] * 1000.0, alpha=0.5, label="Observation read-to-log (ms)")
    for stream, label in (
        ("mocap", "Raw mocap"),
        ("estimator_pose", "Estimated pose"),
        ("estimator_twist", "Estimated twist"),
    ):
        age = data.get(f"{stream}_age_s", np.array([]))
        if np.any(np.isfinite(age)):
            ax4.plot(t, age * 1000.0, label=f"{label} receipt age (ms)")
    ax4.axhline(budget_ms, color="red", ls="--", label=f"Control period ({budget_ms:.0f} ms)")
    ax4.set_title("Real-Time Compute & Sensor Latency")
    ax4.set_xlabel(time_label)
    ax4.set_ylabel("Milliseconds")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    plot_sensor_telemetry(data)
    plt.show()


def replay_in_sim(
    config_path: str, data: dict[str, np.ndarray], snapshots: list[np.ndarray], speed: float = 1.0
) -> None:
    """Replay the recorded pose, perceived gates, green curve, and MPC horizon in Crazyflow."""
    config = load_config(Path(config_path))
    config.sim.render = True
    env = gymnasium.make(
        config.env.id,
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=config.env.seed,
    )
    env.reset()
    sim = env.unwrapped.sim
    t_axis, _ = get_time_axis(data)
    default_dt = float(data["meta_dt"])

    print(f"Replaying {len(t_axis)} frames in 3D viewer at {speed:.2f}x speed (Ctrl+C to stop)...")
    try:
        for i in range(len(t_axis)):
            frame_start = time.perf_counter()
            pos = data["pos"][i]
            quat = data["quat"][i]

            states = sim.data.states.replace(
                pos=sim.data.states.pos.at[0, 0].set(pos),
                quat=sim.data.states.quat.at[0, 0].set(quat),
            )
            if hasattr(sim.data, "core") and hasattr(sim.data.core, "mjx_synced"):
                core = sim.data.core.replace(mjx_synced=sim.data.core.mjx_synced.at[()].set(False))
                sim.data = sim.data.replace(states=states, core=core)
            else:
                sim.data = sim.data.replace(states=states)
            if hasattr(sim, "mjx_synced"):
                sim.mjx_synced = False

            if sim.viewer is not None:
                snap_idx = int(data["route_snapshot_idx"][i])
                if 0 <= snap_idx < len(snapshots) and len(snapshots[snap_idx]) > 1:
                    route = snapshots[snap_idx]
                    idx = np.linspace(0, len(route) - 1, min(len(route), 120), dtype=int)
                    draw_line(sim, route[idx], rgba=(0.0, 1.0, 0.0, 1.0))

                pred = data["predicted_positions"][i]
                if len(pred) > 1:
                    draw_line(sim, pred, rgba=(0.0, 0.5, 1.0, 1.0))
                draw_points(sim, data["ref_pos"][i][None, :], rgba=(1.0, 0.0, 0.0, 1.0), size=0.025)
                draw_points(sim, data["gates_pos"][i], rgba=(0.0, 0.9, 1.0, 0.8), size=0.02)

            sim.render()

            if i + 1 < len(t_axis):
                dt = max(1e-3, float(t_axis[i + 1] - t_axis[i]))
            else:
                dt = default_dt
            elapsed = time.perf_counter() - frame_start
            sleep_time = (dt / max(speed, 0.05)) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def main() -> None:
    """Evaluate an archive and optionally plot or replay the recorded flight."""
    parser = argparse.ArgumentParser(description="Evaluate and replay logged Crazyflie flights.")
    parser.add_argument(
        "log_file", nargs="?", type=Path, help="Path to .npz log (default: latest in flight_logs/)"
    )
    parser.add_argument("--config", default="config/level2.toml", help="Track config for 3D replay")
    parser.add_argument(
        "--sim", action="store_true", help="Open the 3D Crazyflow viewer and replay the flight"
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="3D replay speed multiplier (e.g. 0.5 for slow-mo)"
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib plots")
    args = parser.parse_args()

    log_path = args.log_file if args.log_file is not None else find_latest_log()
    data, snapshots = load_flight_log(log_path)

    print_evaluation(log_path, data)
    if args.sim:
        replay_in_sim(args.config, data, snapshots, speed=args.speed)
    if not args.no_plot:
        plot_telemetry(log_path, data, snapshots)


if __name__ == "__main__":
    main()
