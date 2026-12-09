# Regular state controller MPC

`lsy_drone_racing/control/state_controller_main.py` implements the regular
tracking MPC. Use the [controller overview](state_controller.md) to distinguish
it from the original spline tutorial and the default
[acceleration-based MPCC++](mpcc.md). This page describes the current code;
[earlier experiments and measurements](state_controller_history.md) are archived
separately.

## Run and configure

Select the controller explicitly because level 2 and level 3 currently default
to `mpcc++.py`:

```sh
pixi run python scripts/sim.py --config level2.toml --controller state_controller_main.py --render false
pixi run python scripts/sim.py --config level3.toml --controller state_controller_main.py --render false
```

To make this selection persistent, edit the existing `[controller]` table:

```toml
[controller]
file = "state_controller_main.py"
mpc_backend = "acados" # "osqp" selects the condensed tracking QP
mpc_steps = 10
mpc_dt = 0.06
joint_planning = false
```

Acados uses the installation supplied by `tools/setup_acados.sh` or `.bat`.
`mpc_steps` must be at least two; `mpc_dt` must be finite and positive. The default
horizon is 0.6 s. `config.env.freq` independently sets the command and nominal
estimator interval; level 2 and level 3 use 50 Hz.

## Route planning and references

1. `LocalTrackPlanner.update` copies observable gate/obstacle poses and discovery
   flags. Route building uses only these observations and the configured room.
2. `_replan` joins all reachable remaining ordered gate passes with checked
   connectors. Gate windows identify scheduled openings and exit clearance.
   Unscheduled openings remain closed during connector and curve checking.
3. `PointMassTrajectory` rounds corners, tries checked `GateCurveOptimizer` leg
   replacements, and optionally accepts a `JointGateOptimizer` proposal.
4. `_speed_envelope` combines curvature, gate and stopping limits, then propagates
   backward braking and forward acceleration. The initial forward speed is based
   on the measured velocity. Sharp corners that cannot be rounded retain a stop.
5. `_references` projects measured position onto the route and rolls out the
   point-mass speed profile to create fixed position/velocity targets for the MPC
   stages. Off-path tracking error scales down the rollout speed.
6. Measured progress is nondecreasing within a planned route and capped at the
   current gate exit. The horizon may preview a checked continuation. A map
   discovery rebuilds the remaining route and resets its progress coordinates;
   confirmed passage and exit clearance advance the cursor without necessarily
   rebuilding the route.

Timing is generated outside the tracking QP from measured progress, rather than
from a fixed episode clock. The QP optimizes acceleration to track the supplied
stage targets; it does not optimize their progress coordinates.

## Prediction model

The nine physical states are world-frame position, velocity and acceleration:

```text
x_physical = [p(3), v(3), a(3)]
p_dot = v
v_dot = a
a_dot = (u - a) / tau
```

`u` is effective acceleration and excludes gravity. The time constants are
`tau = [0.11, 0.11, 0.06]` seconds. These fixed nominal parameters approximate the
closed-loop response through the inner controller. They are not a full rigid-body
or motor model, and are not learned online.

`_build_prediction_matrices` integrates these equations exactly for a constant
input over each prediction stage. Per axis, with `h = mpc_dt`:

```text
d = exp(-h / tau)
beta = tau * (1 - d)
alpha = tau * h - tau**2 * (1 - d)

p_next = p + h*v + alpha*a + (0.5*h**2 - alpha)*u
v_next = v + beta*a + (h - beta)*u
a_next = d*a + (1 - d)*u
```

Acados adds the preceding effective input as three states to express command
slew limits: `x = [p, v, a, u_previous]`, 12 states total. Its stage input is
`[u(3), sigma]`, where `sigma >= 0` is a constraint slack. OSQP condenses the same
physical dynamics into acceleration and slack decisions over the horizon.

## Tracking objective and constraints

The stage cost, using the predicted next position/velocity, is:

```text
300*ep_x**2 + 300*ep_y**2 + 400*ep_z**2
+ 6*||v_next - v_reference||**2
+ 0.08*||u||**2
+ 0.2*||delta_u||**2
+ 10000*sigma**2 + 10*sigma
```

`ep = p_next - p_reference`. The first input-change cost is anchored to the
stored previous effective acceleration; subsequent stages use successive input
differences. There is no separate terminal cost or terminal centerline equality.
Acceleration lag affects the predicted position and velocity inside this cost;
it is not an additional lag-error penalty.

Effective input bounds intersect the nominal acceleration limit with the range
that can be transmitted after compensation. Input bounds and input slew are
hard. One nonnegative slack per stage softens velocity, room and local geometry
constraints. Acados uses linear least squares and exact discrete dynamics with
SQP-RTI and partially condensed HPIPM QPs; this tracking formulation is a convex
QP. OSQP solves its condensed form.

`_tracking_planes` opens only scheduled gate windows. `_stage_halfspaces` adds
room/obstacle/frame constraints, forward commitment and an interpolated crossing
corridor between coarse prediction nodes. The OSQP path expresses the crossing
corridor through `_gate_crossing_constraints`. Checked spatial planning and soft
QP constraints do not establish collision avoidance for the actual flight.

## Shared numeric limits

These are internal attributes in `StateController.__init__`, inherited by
acceleration-based MPCC++. They are not configurable TOML keys in the current
controller.

| Attribute | Default | Meaning |
| --- | ---: | --- |
| `_max_speed` | 6.5 m/s | Per-axis predicted velocity limit, softened by stage slack. Also a reference-planning speed limit. |
| `_max_acceleration` | 15.4 m/s² | Per-axis effective-input limit. |
| `_command_limit` | 11 m/s² | Per-axis transmitted acceleration-command limit. |
| `_max_jerk` | 120 m/s³ | Slew limit on transmitted commands at the environment interval. |
| `_prediction_jerk` | 45 m/s³ | Slew limit on future effective inputs at the prediction interval. |
| `_gate_speed` | 4 m/s | Known-gate planning cap. |
| `_unseen_gate_speed` | 2 m/s | Unseen-gate planning cap on both level 2 and level 3. |
| `_capture_speed` | 2.2 m/s | Additional cap on the first gate window of each planned route. |
| `_trajectory_acceleration` | 13 m/s² | Along-route acceleration/braking budget in speed planning. |
| `_turning_acceleration` | 12 m/s² | Curvature-based planning budget. |
| `_takeoff_acceleration` | 6 m/s² | Planning budget selected when a route is built below 0.30 m altitude. |

A planning budget is an assumption used to construct references or caps, not a
motor command limit. Increasing the braking budget permits later planned braking;
it does not increase the actual drone's braking capability. The takeoff budget
remains attached to that trajectory until another replan selects a new budget.

The planner uses observation-dependent pole buffers of 19 cm for observed poles
and 25 cm for unknown poles. Its box-corner recovery can permit the first edge
using exact 12 cm swept-sphere clearance; subsequent edges retain the usual
inflation. The current planner does not implement the outward pole-buffer escape
described in an archived implementation.

## Feedback estimation and quadrotor command

`compute_control` differentiates measured velocity using `1/config.env.freq`.
After the first tick, it filters acceleration with equal weights on the previous
estimate and new sample, clipping each axis to ±15 m/s². It integrates the
acceleration mismatch with gain 0.025 and clips the disturbance estimate `d_hat`
to ±3 m/s² per axis.

After solving for effective acceleration `u`, it converts to a feedforward
command with fixed nominal gain 1.4:

```text
acc_command = clip((u - d_hat) / 1.4, -11, 11)
```

A second clip enforces the transmitted slew limit. The previous effective input
is stored consistently as `1.4*acc_command + d_hat`. The returned action is:

```text
[measured_position(3), measured_velocity(3), acc_command(3),
 quaternion_xyzw=[0, 0, 0, 1], body_rates=[0, 0, 0]]
```

This lets the MPC supply the outer translational feedback through acceleration.
The simulator stages the action through `RaceCoreEnv.build_apply_action_fn` and
Crazyflow's Mellinger controller. Hardware uses
`RealRaceCoreEnv._step` and `Crazyflie.send_action_state` to send the same
full-state fields to firmware configured for Mellinger control. The inner
controller adds gravity compensation, converts desired force and yaw into tilt
and thrust, and drives the motors. The identity quaternion supplies zero desired
yaw; it does not prevent the controller from generating tilt for translation.

These full-state position/velocity values equal the measurement at command
construction; they are held between updates. The current controller does not
extrapolate them using observation timestamps or measured host delay.

## Failures, lifecycle and diagnostics

A rejected, nonfinite or unavailable tracking solve increments `solver_failures`,
clears its warm start and returns effective braking acceleration
`clip(-2*measured_velocity, -15.4, 15.4)`. Braking passes through the same command
compensation and clipping. The controller does not provide a certified emergency
stop policy.

`last_solver_status`, `predicted_positions` and `mpc_solve_time_s` expose solver
state. Native solve time excludes reference preparation and route fitting.
`reset`, `episode_callback` and `episode_reset` request reinitialization from the
next observation. `step_callback` advances the sample counter; the environment
owns race termination.

Planning is synchronous in the current code, including map-discovery repairs.
The `async_planning` option accepted by an older benchmark does not create
background workers in this controller. Nominal simulation time also does not
measure whether complete control calls meet the real 20 ms deadline.

## Reproducible checks

Use explicit seeds and controller selection. The shared benchmark supports both
current acceleration formulations:

```sh
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --formulation state --config level3.toml --seeds 0 11 12 --output /tmp/state-level3.json
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --formulation acceleration --config level3.toml --seeds 0 11 12 --output /tmp/mpcc-level3.json
```

`--nominal` disables per-episode perturbations but preserves the configured
full-track randomization. `level3.toml` uses `seed = -1` for ordinary simulation
calls, so separate calls can produce different layouts. Benchmark duration counts
applied steps divided by environment frequency; `scripts/sim.py` logs the timestamp
of the last action, which is one control interval lower for the same flight.

Focused tests are available in `tests/unit/control/test_state_controller.py`,
`tests/unit/control/test_state_controller_acados.py`,
`tests/unit/control/test_state_controller_trajectory.py`, and
`tests/integration/test_state_controller_turnarounds.py`. Historical async tests
refer to a separate earlier implementation and are not evidence of async support
in the current controller.
