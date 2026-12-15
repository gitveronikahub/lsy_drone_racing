# MPCC++: acceleration-based contouring control

The current `mpcc++.py` entry point loads
`acceleration_mpcc.MPCCController`, a subclass of the regular
`state_controller_main.StateController`. It retains the state controller's checked
spatial route and acceleration-response model, while optimizing progress along
that route inside the MPC.

The separate `mpcc.py` module implements the earlier experimental rigid-body and
rotor-level formulation. It is not imported by `mpcc++.py`. Its earlier
implementation notes and benchmarks are preserved in
[rigid-body MPCC history](mpcc_rigid_body_history.md).

## Run and compare

```sh
pixi run python scripts/sim.py --config level3.toml --controller 'mpcc++.py' --render false
pixi run python scripts/sim.py --config level3.toml --controller state_controller_main.py --render false
```

Acceleration-based MPCC++ requires the full-state interface
(`config.env.control_mode = "state"`) and `mpc_backend = "acados"`. It uses the
existing acados setup script. See the [pipeline comparison](state_controller.md)
and [regular tracking MPC reference](state_controller_mpc.md) for shared code,
estimation, dynamics and command conversion.

## Pipeline

1. **Observe and plan.** Inherit observed-map updates, ordered gate passes,
   checked visibility connections, `PointMassTrajectory` corner rounding,
   `GateCurveOptimizer` and optional joint planning from the state controller.
   The checked sampled route is used directly; this formulation does not add the
   older `ContouringPath` B-spline fit.
2. **Project measured progress.** The inherited reference builder projects the
   current measured state onto the route. Progress is nondecreasing within that
   route and capped at the current exit. This measured coordinate initializes
   the OCP's progress state on every update. The point-mass rollout supplies a
   cold-start guess and supports tracking recovery, rather than prescribing the
   optimized timing.
3. **Build spatial speed caps.** After a replan, construct limits from curvature,
   gate uncertainty, capture, sharp corners and stopping distance. These caps
   bound the virtual progress-speed input.
4. **Solve local contouring QPs.** Warm-start progress, evaluate route position and
   tangent, refresh gate/obstacle halfspaces, and solve a convex local QP. Repeat
   with the optimized progress; the default is two iterations. Acados uses exact
   discrete dynamics, linear least squares and SQP-RTI/partial-condensing HPIPM.
5. **Accept and shift.** Check native status, finite states/inputs, input bounds,
   input slew, progress bounds, dynamics defects and the QP inequalities, with
   tolerance `1e-4`. Keep the latest accepted solution if a later refinement
   fails. Shift its inputs to initialize the next update. A route replan clears
   the old contouring warm start because the progress coordinates have changed.
6. **Apply acceleration or recover.** Return the first effective acceleration to
   the inherited compensation/command path. If no contouring iteration is
   accepted, try a fresh regular tracking MPC solve; use bounded braking only if
   tracking also fails. With no available route, use the inherited tracking/hold
   behavior directly.

Map updates and route repairs remain synchronous. The simulator's fixed-step
race time does not establish a wall-clock deadline for this complete pipeline.

## Prediction model and optimization variables

The physical model is exactly the state controller's translational model:

```text
p_dot = v
v_dot = a
a_dot = (u - a) / tau

tau = [0.11, 0.11, 0.06] seconds
```

The equations are discretized exactly for a constant effective acceleration `u`
over each prediction interval. They approximate the response through the
quadrotor's inner controller; attitude, body rates and rotor forces are not
explicit prediction states. The acceleration-response lag belongs to the model,
including when its effects enter the tracking cost through predicted motion.

The contouring OCP augments the tracking solver with virtual arc progress `s`:

```text
x = [p(3), v(3), a(3), u_previous(3), s]  # 13 states
w = [u(3), nu, sigma]                    # 5 stage inputs
s_next = s + mpc_dt * nu
```

`nu >= 0` is virtual progress speed, in m/s. `sigma >= 0` is the stage constraint
slack, not a physical command. Actual velocity and virtual progress speed are
coupled by the objective and tunnel; they are not constrained to be identical.
Only the first three optimized inputs are sent through the quadrotor interface.

## Contouring objective

At each local QP, the route is linearized around the current progress guess
`s_bar`. With unit tangent `t` and two perpendicular unit vectors `n` and `b`:

```text
r_local(s_next) = r(s_bar) + t * (s_next - s_bar)
e = p_next - r_local(s_next)
e_lag = dot(t, e)
e_normal = dot(n, e)
e_binormal = dot(b, e)
```

Geometric **lag error** is displacement along the route relative to the virtual
reference point. It is distinct from the **acceleration-response lag** in the
prediction dynamics.

The stage cost is:

```text
q_lag * e_lag**2
+ q_contour * (e_normal**2 + e_binormal**2)
+ q_velocity * ||v_next - t*nu||**2
+ 0.08 * ||u||**2
+ 0.2 * ||u - u_previous||**2
+ q_progress * (nu - desired_progress_speed)**2
+ 10000*sigma**2 + 10*sigma
```

Defaults are `q_lag = q_contour = 300`, `q_velocity = 6`, `q_progress = 1`, and
`desired_progress_speed = 6.5 m/s`. Acados's one-half least-squares convention
explains the doubled weights in `ocp.cost.W`. The small shifted slack reference
produces the linear slack penalty plus an irrelevant constant.

This implementation encourages progress with a quadratic desired-speed term;
it does not directly minimize total race time or use the older formulation's
separate linear progress reward. There is no terminal centerline equality or
terminal cost. Stopping is encouraged through the spatial envelope at the actual
route end and hard progress-end bounds.

## Spatial speed caps and tunnel

Spatial caps are upper limits indexed by route arc length, not a prescribed time
schedule. `_replan` combines:

| Source | Current rule |
| --- | --- |
| General progress speed | At most `mpcc_progress_speed`, default 6.5 m/s. |
| Curvature | At most `sqrt(_turning_acceleration / curvature)`, with a 12 m/s² turning budget. |
| Unrounded sharp corner | Zero speed at the marked sample. |
| Known gate window | At most 4 m/s. |
| Unseen gate window | At most 2 m/s on both level 2 and level 3. |
| First gate window of each planned route | Additional cap of 2.2 m/s, regardless of current alignment error. |
| Actual route endpoint | Zero speed at the last sample. |

A backward pass applies `v_i <= sqrt(v_next**2 + 2*a_plan*distance_step)`.
`a_plan` is normally 13 m/s², or 6 m/s² for a route built below 0.30 m altitude.
Unlike the tracking reference's time law, this envelope does not apply the
forward acceleration pass from the previous route's initial speed. Its values
are sampled at stage midpoint progress using the current local iterate, then
refreshed between QPs.

A straight can therefore be speed-limited by a future curve or gate in the
prediction horizon even when its current local cap is 6.5 m/s. On level 3, exact
poses arrive within the configured 0.7 m sensor range; discovery triggers a route
repair and can reapply the first-gate capture cap.

The tunnel constrains the local lag and transverse errors using half-widths:

- Along-route lag: 0.20 m by default.
- Both transverse directions: 0.30 m by default.
- Both transverse directions within 0.10 m of a scheduled crossing's progress:
  0.07 m by default.

These tunnel, room, velocity and local geometry inequalities share one penalized
slack per stage. Input bounds, input slew, nonnegative bounded progress speed,
route-end progress bounds and the ±0.25 m progress trust region remain hard.
The current acceptance check verifies the softened QP inequalities, not separate
unsoftened collision clearance. There is no rotor-level RK4 collision rollout or
paper-style recursive-feasibility guarantee in this acceleration formulation.

## Configuration and inherited constants

Add settings to the existing `[controller]` table. All supported contouring
settings and their defaults are shown here:

```toml
[controller]
file = "mpcc++.py"
mpc_backend = "acados"
mpc_steps = 10
mpc_dt = 0.06
joint_planning = false

mpcc_contour_weight = 300.0
mpcc_lag_weight = 300.0
mpcc_velocity_weight = 6.0
mpcc_progress_weight = 1.0
mpcc_progress_speed = 6.5
mpcc_tunnel_width = 0.30
mpcc_gate_width = 0.07
mpcc_lag_limit = 0.20
mpcc_trust_region = 0.25
mpcc_iterations = 2
```

Each `ContouringSettings` value must be finite and positive. Iterations must be
an integer from 1 to 8, and gate half-width cannot exceed 0.08 m. The default
horizon is 10 × 60 ms = 0.6 s; commands are normally updated at 50 Hz.

Other limits are inherited internal attributes, including per-axis predicted
velocity 6.5 m/s, effective input 15.4 m/s², transmitted command 11 m/s² and the
known/unseen/capture gate limits. See the
[shared limit table](state_controller_mpc.md#shared-numeric-limits). The per-axis
velocity limit is softened, whereas the virtual progress-speed limit is hard.
Changing `mpcc_progress_speed` changes both its desired-speed cost target and the
general spatial cap; it does not change the inherited per-axis velocity limit.

Options from the older rotor-level implementation, such as
`mpcc_progress_reward`, `mpcc_terminal_speed`, `mpcc_turning_acceleration`,
`mpcc_unseen_gate_speed`, `mpcc_body_rate_limit` and `mpcc_thrust_rate_weight`, are
not read by this formulation. Unknown TOML fields are not rejected by
`ContouringSettings.from_config`; they can be silently unused. In particular,
gate and turning limits currently require a code change or a diagnostic subclass.
The benchmark rejects unsupported override names instead.

## Quadrotor commands, failures and counters

The inherited command conversion uses
`acc_command = (u - disturbance_estimate) / 1.4`, applies per-axis magnitude and
slew limits, then returns measured position/velocity, acceleration feedforward,
zero desired yaw and zero body-rate feedforward. Mellinger generates tilt,
collective thrust and motor commands. The controller does not invert optimized
rotor forces, estimate mass online or impose a separate vertical-only takeoff.
See [feedback estimation and command conversion](state_controller_mpc.md#feedback-estimation-and-quadrotor-command).

`predicted_positions` and `predicted_progress` expose the accepted contouring
prediction. `last_solver_status` records acceptance or recovery. Counter meanings
for the current formulation are:

| Counter | Meaning |
| --- | --- |
| `qp_failures` | Updates with an available route where no contouring iteration was accepted; includes exceptions or failed acceptance checks. |
| `tracking_recoveries` | Those updates recovered by a fresh successful tracking MPC solve. |
| `braking_commands` | Those updates where tracking recovery also failed and returned braking. |
| `solver_failures` | Inherited tracking failures plus counted tracking recoveries after a contouring failure; not a collision count. |

If an earlier local QP was accepted and a later refinement fails, the accepted
iterate is returned without counting a full contouring-update failure. Native
`mpc_solve_time_s` sums the contouring solves on the normal success path; tracking
recovery overwrites it with tracking solve time. It excludes planning and Python
preparation, so measure the complete call separately for execution deadlines.

## Level-3 straight-line speed diagnostic (2026-12-04)

Fixed seeds 0, 11 and 12 were tested with the configured randomized tracks,
dynamics and disturbances. Rendering was disabled; environment physics, sensor
range and room limits were retained. Of 711 updates with accepted contouring
predictions, 673 (94.7%) had at least one active predicted progress-speed cap,
while 10 (1.4%) had an active effective-acceleration bound somewhere in the
horizon. Curvature and unseen/capture gate caps dominated the active limits.
These are horizon-wide activity counts, not counts of the current measured speed
exceeding a cap or measurements of motor saturation.

On seed 0 at 2.50 s, measured speed was 4.15 m/s with a local cap of 6.5 m/s.
The horizon already contained a 2 m/s unseen-gate cap, and the first optimized
along-route effective acceleration was -0.72 m/s². The next gate was 2.43 m away.

![Level-3 seed-0 speed and acceleration against local and future caps](../img/mpcc_level3_speed_limits.png)

Temporary overrides gave the following comparisons. Time and peak speed refer
to seed 12, which completed every listed variant; completion counts cover all
three seeds. Internal-attribute changes were applied before solver construction.

| Change from defaults | Seed-12 time | Seed-12 peak speed | Completed seeds |
| --- | ---: | ---: | ---: |
| None | 6.04 s | 3.92 m/s | 2/3 |
| `mpcc_progress_weight`: 1 → 4 | 5.58 s | 4.59 m/s | 1/3 |
| `mpcc_progress_speed`: 6.5 → 9 | 5.60 s | 4.42 m/s | 1/3 |
| `_turning_acceleration`: 12 → 16 m/s² | 5.90 s | 3.98 m/s | 2/3 |
| `mpc_steps`: 10 → 15 | 6.42 s | 3.70 m/s | 1/3 |
| `_prediction_jerk`: 45 → 75 m/s³ | 6.04 s | 3.92 m/s | 2/3 |

Even a progress-weight increase to 1.5 introduced a failure on previously
successful seed 0. Every listed run reported zero contouring-update failures;
optimizer acceptance did not guarantee completion. These small-sample results
are diagnostic evidence, not a recommended global aggressive preset. Individual
outcomes and override definitions are in
[`mpcc_level3_validation.json`](mpcc_level3_validation.json).

Useful next changes to evaluate are conditional capture limits based on measured
alignment, stronger progress pressure only on clear straights with braking room,
and smoother/larger-radius checked curves. A higher turning budget produced a
small improvement in this sample. Increasing a planning braking budget only
changes the assumed stopping capability; a longer horizon or larger acceleration
bound is not automatically a speed improvement. Raising the progress target alone
also leaves gate/curvature limits and the inherited velocity bound in place.
These proposed adaptive changes are not implemented in the current controller.

## Tests and reproducible comparisons

The current unit tests exercise the filename entry point, equality with the
tracking dynamics and slew limits, progress response to the desired-speed target,
route-end progress bounds, finite-output checks, recovery before braking,
settings validation, reset/replan handling and combined translation/climb:

```sh
SCIPY_ARRAY_API=1 pixi run -e tests python -m pytest -q tests/unit/test_acceleration_mpcc.py
SCIPY_ARRAY_API=1 pixi run -e tests python -m pytest -q tests/integration/test_mpcc.py
```

`tests/unit/test_mpcc.py` exercises the separate rigid-body formulation.
Historical test counts and timing tables are not current acceleration-MPCC
validation results.

The comparison benchmark defaults to `--formulation acceleration`:

```sh
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --formulation acceleration --config level3.toml --seeds 0 11 12 --output /tmp/mpcc-level3.json
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --formulation state --config level3.toml --seeds 0 11 12 --output /tmp/state-level3.json
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --formulation acceleration --config level3.toml --seeds 0 11 12 --settings '{"progress_weight":1.5}' --output /tmp/mpcc-progress-1p5.json
```

The last command reproduces an experimental comparison, not a recommended
configuration. Both `progress_weight` and `mpcc_progress_weight` are accepted in
the benchmark's `--settings` JSON; horizon overrides are `mpc_steps` and `mpc_dt`.
Other contouring overrides must correspond to the listed `ContouringSettings`
fields. Internal `_...` limits cannot be changed through this benchmark option.

`--nominal` removes per-episode perturbations but retains full-track randomization
when configured. Ordinary simulation uses `seed = -1` from `level3.toml`, so use
fixed-seed benchmark runs for comparisons. Completion time is applied steps / Hz;
it is independent of host computation time, and one interval above the last-action
timestamp logged by `scripts/sim.py`.

## Flight logging and replay

The `mpcc-flight-logging` branch is based on `mpcc++`. It selectively ports the
telemetry and replay support from `logging` without merging that branch's newer
state-controller planning and feedback changes or its recorded hardware flights.
The state controller and acceleration MPCC share the buffered logger.

Logging is enabled by default. Each episode writes a compressed
`flight_logs/flight_sim_<timestamp>.npz` or `flight_real_<timestamp>.npz` on reset
or close. The simulator and deployment entry points flush on exceptions and
Ctrl+C; normal interpreter shutdown also attempts to save a still-live controller.
Telemetry stays in RAM during control. Forced process termination cannot flush it.
Generated archives are ignored by Git.

Optional settings under `[controller]`:

```toml
log_enabled = true
log_dir = "flight_logs"
```

The archive preserves the `logging` branch's observations, commands, effective
MPC acceleration, estimated dynamics, timing, route snapshots, and solver/planner
status fields. MPCC additionally records `predicted_progress`, `progress_speed`,
`mpcc_prediction_valid`, `qp_failures`, `tracking_recoveries`, and
`braking_commands`. Its `ref_pos` and `ref_vel` describe the first optimized path
reference and tangent velocity. During tracking recovery those fields describe
the recovery reference; MPCC progress is NaN and its validity flag is false.
`mpc_solve_time_s` includes both contouring and tracking solves during recovery.
Planner failure counts indicate attempts that produced no usable gate route.
Control samples contain observations from before the command; final gate count and
episode termination flags are recorded separately from the environment callback,
so a last-step gate crossing is included in the evaluation report.

Evaluate the newest log, plot it, or replay a specific flight using the same
archive format as the `logging` branch:

```bash
pixi run python scripts/replay_log.py --no-plot
pixi run python scripts/replay_log.py
pixi run python scripts/replay_log.py flight_logs/flight_sim_<timestamp>.npz --sim --config config/level3.toml
```

### Raw Vicon / mocap data

Hardware flights record raw drone poses from `/tf` and the estimator's
`/drones/<name>/estimate/pose` and `/estimate/twist` topics. A separate ROS callback
thread buffers received messages at their incoming rate, including messages
between controller ticks. The existing controller observation and filtering stay
the same. The logger drains these buffers during control, callbacks, and final
save, so a last message after the final command is retained. The capture starts
before radio connection/arming, providing pre-control data for stationary checks.

Each archive contains three independent event streams, which can have more
samples than the control loop:

| Prefix | Measurements |
| --- | --- |
| `mocap_stream_` | Raw `pos`, `quat` from Vicon's ROS TF stream |
| `estimator_pose_stream_` | Filtered `pos`, `quat` |
| `estimator_twist_stream_` | Filtered `vel`, `ang_vel` |

Every stream includes `stamp_s` (publisher ROS header), `receive_time` (local
`time.perf_counter`), `receive_unix_s`, local `sequence`, `valid`, `frame_id`, and
`child_frame_id`. Positions are metres and quaternions are stored as XYZW exactly
as received. Twist values are m/s and rad/s; retain their message frame when
interpreting them. Invalid/nonfinite samples and outliers remain in the archive.
The validity flag checks finite values and nonzero quaternion norm, without
clipping or removing measurement spikes. Sequence numbers count local callbacks,
not Vicon hardware frames.

At each control tick, `mocap_pos`, `mocap_quat`, and each stream's `_stamp_s`,
`_receive_time`, `_sequence`, `_valid`, and `_age_s` fields identify its latest
received sample. Receipt ages expose stale data even when a stationary pose does
not change. Missing sensor data is NaN, sequence -1, and valid false; simulation
does not substitute its true state for raw mocap data. Receiver errors are saved
as `meta_sensor_capture_error`.

`replay_log.py` now reports missing streams, invalid samples/stamps, repeated or
backwards timestamps, source/receipt gaps greater than three times the median
period, and receipt ages. Its additional figure shows raw/filtered positions,
unfiltered linear/angular speed, quaternion norms, timestamp jitter, and
receipt-aligned raw/filtered position differences. A difference includes real
motion and filter/timing delay; it is not a calibrated measurement-noise RMS.
Only matching coordinate frames and nearby local receipts are used for that
comparison. Sender clocks may differ, so source-to-receipt subtraction is not
reported as calibrated Vicon latency. The previous `obs_age` field remains for
compatibility and is labelled observation-read age, rather than Vicon age.

Capture is enabled by default for real flights. Set `log_mocap = false` under
`[deploy]` to disable the ROS diagnostic receiver. Best-effort ROS delivery can
lose messages; detected gaps are evidence to inspect, not an exact dropped-frame
count. These topics expose tracked object poses, not individual camera/marker
measurements or the estimator covariance. Live ROS/Vicon operation needs to be
checked in the lab; offline tests exercise message callbacks, archive persistence,
stream timing, and cleanup with simulated messages.
