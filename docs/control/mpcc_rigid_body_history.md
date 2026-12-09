# Rigid-body MPCC historical reference

This page preserves the earlier rotor-level implementation description and its
recorded benchmarks. **It does not describe the current `mpcc++.py` entry point.**
Use [MPCC++: acceleration-based contouring control](mpcc.md) for the active model,
settings, constraints and fallback behavior.

The separate experimental implementation remains in `mpcc.py`, `mpcc_model.py`,
`mpcc_path.py` and `mpcc_acados.py`. The comparison benchmark selects it explicitly
with `--formulation rigid-body`; its default formulation is now `acceleration`.
Commands and defaults in the archived body below describe the older snapshot and
must not be copied into the current acceleration-based MPCC configuration.
Historical test counts and timing results are not validation of the current code.

## Archived implementation notes

Run the controller with the existing simulation entry point:

```sh
pixi run python scripts/sim.py --config level2.toml --controller 'mpcc++.py' --render false
```

`mpcc.py` is the importable implementation and is also a valid controller filename.
`mpcc++.py` provides the filename-based entry point. The controller requires the
existing acados installation (`tools/setup_acados.sh` or `.bat`) and state control.
It does not change the race physics, gate order, observation range, or default
controller selection.

## Architecture

`MPCCController` extends the existing `StateController` architecture. It shares
`LocalTrackPlanner`, checked visibility connections, `PointMassTrajectory`,
`GateCurveOptimizer`, optional joint planning, measured path projection, observed
map updates, confirmed passage/exit clearance, rendering, and episode callbacks.
The base controller's `_update_route` method contains the shared passage logic.
Its `_gate_route` hook lets MPCC extend the final exit by up to one metre when
checked geometry and room bounds permit, leaving braking room beyond the gate.
Repeated infeasible solves and forward speed below 0.2 m/s for 0.3 s trigger a checked route repair
from the measured pose, preserving the confirmed gate sequence.

`ContouringPath` fits a differentiable cubic B-spline to the checked trajectory.
It checks the interpolated centerline against inflated geometry and checks that
gate anchors move by no more than 15 mm. If interpolation overshoots, a small
coefficient-projection QP using the existing CasADi OSQP plugin repairs clearance
while preserving gate anchors. Pole checks and repair include
`mpcc_pole_margin`, matching the MPC halfspaces. A local geometry copy leaves the
shared planner's route selection unchanged and avoids applying the margin twice.
The measured start and gate anchors remain pinned; a runout endpoint inside the
extra margin can move by the bounded spline correction instead of making repair
infeasible. A clear runout endpoint remains pinned. The repaired curve is densely checked
before use. Fixed-size spline coefficients and local
obstacle halfspaces are runtime acados parameters. A discovery changes parameters
and discards the old iterate; it does not rebuild the native solver. A transported
transverse frame remains defined on straight and vertical centerline segments.

The trajectory's time law supplies a preview for measured progress projection.
It does **not** prescribe optimized progress or gate crossing time. A confirmed
crossing releases the projection cap even while the tracking controller's exit
cursor is still clearing the preceding gate. Each measurement is projected within
the current confirmed gate leg; the measured coordinate can move backward after a
disturbance without undoing a confirmed passage. Halfspace faces are anchored to
the checked centerline at optimized progress;
crossing fractions are refreshed from the current nonlinear iterate. Confirmed
passages immediately close their virtual opening for subsequent predictions.

## Optimal control problem

The state and input are

```text
x = [position(3), velocity(3), quaternion_xyzw(4), body_rate(3), rotor_thrust(4), theta, commanded_thrust(4)]
model_parameters = [acceleration_bias(3), inverse_mass_scale]
u = [commanded_thrust_rate(4), progress_speed]
```

`QuadrotorModel` implements the paper's rigid-body equations (1)-(2), with the
selected drone's mass, inertia, rotor mixing matrix, arm length and calibrated
RPM-to-thrust/torque curves. Rotor numbering follows Crazyflow. Translational
states remain in world coordinates; angular velocity is in the body frame.
Actual rotor forces follow the calibrated asymmetric RPM motor response instead
of changing instantly with the command. Nominal body drag and rotor angular
momentum terms use the selected drone parameters. The command and motor force
states both respect physical rotor bounds. Four constant-over-horizon runtime
parameters hold the bounded acceleration bias and inverse mass scale. The native
OCP has 22 states; the physical rollout appends these four parameters for a
26-element vector. Joint recursive least squares fits measured acceleration to
`gravity + inverse_mass_scale * nominal_acceleration + acceleration_bias`, using
the previous motor rollout. Inverse mass scale is bounded to [0.75, 1.35] and bias
to ±3 m/s² per axis. Prediction and command conversion use the same estimates;
compensation is not subtracted from an already optimized command.
acados integrates the continuous model with four RK4 substeps per prediction
interval. The command rollout additionally normalizes the quaternion.

The stage cost is equation (6):

```text
Ql * lag² + Qc1 * contour_normal² + Qc2 * contour_binormal²
+ Qw_xy * (wx² + wy²) + Qw_z * wz²
+ Rdf * ||thrust_rate / thrust_range||²
+ Rv * progress_speed² - mu * progress_speed
```

The progress term is implemented exactly by completing its square. This permits
a nonlinear least-squares cost and a positive semidefinite Gauss-Newton Hessian.
SQP-RTI with partially condensed HPIPM QPs solves the problem; a configurable
number of damped RTI refinements is allowed before accepting a command.
Cold starts use damping; subsequent warm starts use full RTI steps. State scaling
keeps force, velocity and rate magnitudes comparable in HPIPM. Obstacle planes
remain fixed for short groups of refinements and are refreshed and revalidated
before returning a solution. Native nonlinear validation and RK4 collision checks
are batched across the horizon.
Validation kernels are compiled separately with CasADi's matching integer ABI;
they are not loaded directly from acados' generated C callbacks.

Elastic SQP subproblems use penalized slacks to recover from infeasible
linearizations, including future state bounds and nonlinear constraints. The
measured initial state and input limits remain fixed. Returned optimized plans must satisfy the unsoftened physical
bounds, geometry, configured tube and terminal constraints to the post-check
tolerance. In the installed HPIPM enum, status 3 is `NAN_SOL`; it is not the
iteration-limit status. Native failure diagnostics retain this distinction.

Hard constraints include room/velocity bounds, body rate, rotor thrust and slew,
nonnegative bounded progress speed, progress within the current route, local
obstacle/frame/unscheduled-opening halfspaces at midpoints and endpoints
(`mpcc_geometry_points = 4` additionally uses quarter points), bounded lag, and
the four prismatic tunnel faces in equation (7). Independent acceptance checks
always use four RK4 substeps and exact swept-sphere segment checks. The tunnel has a narrow section covering the inflated
depth of each scheduled gate and the allowed lag error, with tanh transitions to
wider free-space sections. Gate crossings between shooting nodes are constrained
using the current optimized crossing fraction. The measured initial state is fixed. Its tube is relaxed, and measured transverse
error/momentum can widen the following tube by at most 12 cm, decaying with a
0.2 s time constant. This enables capture after a map update; physical frame,
pole, gate-order and room checks remain in force. Unseen gates impose a braking
speed envelope until their measured poses arrive. The unseen-gate speed defaults
to 2 m/s on level2 and 1.5 m/s on fully randomized tracks such as level3, and is
overridden by an explicit `mpcc_unseen_gate_speed`.

Frame checks use exact swept-sphere/box distance with the same 12 cm radius as
the planner's recovery check. Supporting planes include the additional frame
margin. Rounded corners avoid treating safe Euclidean corner clearance as a
collision with a rectangular buffer. Pole radii retain the existing planner's
observation-dependent margins.

The terminal position remains on the centerline within a configurable numerical
band. A soft terminal target follows a moving flatness profile: velocity,
attitude, body rate, and rotor force depend on optimized progress. A backward
braking envelope brings this profile to hover at the actual end of the route;
every intermediate horizon can retain forward speed. Curvature and actuator
limits retime the profile. The terminal cost penalizes forward velocity error less
than transverse error, allowing progress through turns without repeatedly trying
to stop at the horizon. A stopping constraint also reserves room at the actual
route end: `2*a_brake*(route_length - theta) >= speed² + 2*a_brake*capture_time*speed`.
The assumed braking acceleration is capped by configured braking and available
thrust under the current mass/bias estimate. This is an envelope, not a certified
emergency-stop policy. This finite-race target replaces the paper's offline
periodic feasible terminal trajectory, equations (8)-(10). It does not provide
the paper's recursive feasibility guarantee. Numerical bands avoid coincident
inequalities with no interior in HPIPM.

The first optimized rotor slew is rolled forward for one environment control
interval. The result is converted to the existing 16-element full-state command.
Measured position/velocity avoid adding an unmodeled outer position loop; the
thrust vector supplies acceleration feedforward. The adapter converts the mean
optimized rotor torque to body-rate setpoints using Mellinger's installed
attitude, rate and derivative gains over one held command interval. It also undoes
Mellinger's nominal mass/PWM thrust scaling. This interface conversion is an
approximation; the optimized rotor forces are not applied directly. A bounded
acceleration mismatch estimate compares measurements with predicted motor response
and compensates persistent force bias after takeoff. A vertical takeoff phase
clears the floor before permitting racing attitudes.

## Configuration

Set entries under the existing `[controller]` table. These are the defaults:

```toml
file = "mpcc++.py"
mpc_backend = "acados"
mpc_steps = 12
mpc_dt = 0.05
mpcc_path_samples = 128
mpcc_geometry_points = 2

# Eight objective weights from the paper.
mpcc_lag_weight = 800.0
mpcc_contour_weight = 80.0
mpcc_vertical_contour_weight = 80.0
mpcc_rate_weight = 0.1
mpcc_yaw_rate_weight = 0.1
mpcc_progress_weight = 0.2
mpcc_thrust_rate_weight = 0.05
mpcc_progress_reward = 3.5

# SI units; widths are half-widths.
mpcc_tunnel_width = 0.35
mpcc_gate_width = 0.055
mpcc_gate_inner_length = 0.21
mpcc_gate_transition = 0.12
mpcc_lag_limit = 0.05
mpcc_body_rate_limit = 6.0
mpcc_thrust_rate_limit = 1.0
mpcc_speed_limit = 6.5
mpcc_pole_margin = 0.015
mpcc_frame_margin = 0.015
mpcc_terminal_speed = 4.0
mpcc_turning_acceleration = 8.0
mpcc_braking_acceleration = 4.0
mpcc_terminal_band = 0.001
mpcc_takeoff_height = 0.3

mpcc_terminal_velocity_weight = 1.0
mpcc_terminal_forward_weight = 0.3
mpcc_finish_distance = 1.0
mpcc_unseen_gate_speed = 2.0
mpcc_discovery_distance = 1.0
mpcc_capture_time = 0.2
mpcc_capture_width = 0.12
mpcc_condensing_steps = 20
mpcc_stalled_speed = 0.2
mpcc_stalled_time = 0.3
mpcc_backup_steps = 3
mpcc_motor_dynamics_tolerance = 0.0001

mpcc_iterations = 10
mpcc_initial_iterations = 30
mpcc_feasibility_tolerance = 0.002
```

The default horizon is 12 × 0.05 = 0.6 s, reduced from 1.0 s. The faster
reference uses a 4 m/s nominal target and 8 m/s² turning budget, a progress reward
of 3.5, and a thrust-rate penalty of 0.05. Rotor force bounds, 6 rad/s predicted
body-rate limits, command slew bounds, obstacle margins and gate constraints
remain enforced. `mpcc_terminal_speed` is a soft moving target, not an achieved
speed guarantee or a hard global speed cap.

`mpc_dt` is independent of the environment control interval. Weight and physical
settings must be finite and positive; the additional pole/frame margins may also
be zero. The existing observation-dependent pole radii still apply with zero extra
margin. Increasing `mpcc_path_samples` can retain
small route features more accurately. Solver structure, model, bounds, platform,
CasADi version and native library identity determine the compiled cache key.

## Aerodynamic residuals

`PolynomialResidual` implements the force/torque features from equation (11).
Coefficients default to zero, in addition to the nominal linear drag model:
no measured training data or paper-specific learned
parameters are bundled. `PolynomialResidual.fit(body_velocity, rpm_squared,
body_force_torque_residual)` performs scaled ordinary least squares. Inputs have
shapes `(samples, 3)`, `(samples,)`, `(samples, 6)`; forces are N and torques N m.
`rpm_squared` is mean squared rotor speed in **RPM²**, matching the installed
calibration curves. Use the same convention for fitting and runtime. Targets must
have nominal propeller forces/torques, drag and inertial terms removed.

Supply the six fitted vectors under `[controller.mpcc_residual]` with keys
`fx`, `fy`, `fz`, `tx`, `ty`, `tz` and lengths `4, 4, 7, 3, 3, 2`. The horizontal
speed feature uses a differentiable approximation at zero speed. Coefficients stay
fixed during a race, as in the paper. The paper's TuRBO experiment is an external
hyperparameter training procedure; an automatic Bayesian tuning experiment is
not run or included here.

## Acceptance and limitations

Each native solve is checked for finite values, physical/input bounds, nonlinear
tube/geometry/stopping constraints, dynamic defects, and the terminal position band.
Motor-force defects have a separate 0.1 mN tolerance; other defects use the
configured feasibility tolerance. A native
success status alone is insufficient. RK4 substeps are also checked against
inflated geometry and the ordered, signed gate passage sequence, including
crossings at shooting nodes. After a rejection, up to three commands may reuse a
previous plan only after resimulation from the current measurement and fresh
validation of physical bounds, stopping envelope, obstacle planes and ordered crossings. This
backup does not require the changed tracking tube or terminal target to hold. If
validation fails or the reuse budget expires, the controller brakes. Retiming
can invalidate a previous plan; no input sequence is replayed without checks.

`qp_failures` counts native QP failures. `solver_failures` also includes rejected
nonlinear plans, including those handled by a checked backup. `backup_commands`
and `braking_commands` separate those responses; braking counts exclude the final
post-race hold. `last_solver_status`, `mpc_solve_time_s`, and
`predicted_positions` expose the detailed runtime state. `estimated_mass` reports
the online mass estimate in kg.

This is a finite-race implementation of the contouring formulation, not a
reproduction of the paper's trained racing system or its reported lap times.
Recursive feasibility under the paper's assumptions does not establish safety
for map discoveries, state-estimation error, inner-loop mismatch, sampled
geometry, or braking after infeasibility. The current full-state interface does
not directly apply the optimized individual rotor thrusts. Flight validation and
weight/model tuning remain necessary before hardware use.

Source: Krinner et al., [MPCC++: Model Predictive Contouring Control for Time-Optimal
Flight with Safety Constraints](https://arxiv.org/abs/2403.17551), RSS 2024.
The acados [Python interface documentation](https://docs.acados.org/python_interface/)
describes the nonlinear least-squares, ERK and SQP-RTI interfaces used here.

## Tests

```sh
pixi run -e tests python -m pytest -q tests/unit/test_mpcc.py
```

Tests exercise calibrated hover/rotor torque, quaternion conventions and
integration, residual regression, settings validation, both filename entry points,
the native generated solve, hard tunnel and terminal constraints, failure braking,
midpoint collision constraints, inner-controller torque conversion, route repair,
online mass/bias estimation, end-of-route stopping room, and map updates without
recompilation. The full simulation check is:

```sh
pixi run -e tests python -m pytest -q tests/integration/test_mpcc.py
```

The final combined run of `tests/unit/test_mpcc.py`,
`tests/integration/test_mpcc.py` and
`tests/integration/test_state_controller_turnarounds.py` passed all 49 tests in
43.75 s. JAX emitted three overflow-in-cast warnings while initializing simulations;
the finite-value checks and race assertions passed. Ruff formatting and lint checks
also passed for the MPCC files and shared controller/planner changes.

## Local validation

The gate-4 slowdown was caused by a reference/constraint mismatch: the original
centerline cleared an observed pole by about 19.5 cm, but MPC required 20.5 cm.
Its 1 mm terminal position band trapped the horizon endpoint before that section.
Spline checking/repair now includes the full pole margin. The default 1.5 cm
extra pole margin is retained: simply removing it caused more rejected predictions
and worse gate-4 stopping on disturbed level2 seed 11. The benchmark now records
`minimum_speed_between_gates_m_s`, and the integration test asserts a minimum
approach speed above 0.35 m/s and gate 3-to-4 time below 2.4 s on nominal and
disturbed level2 seed 11.

The faster defaults were validated on 2026-11-21 through the actual simulation
full-state command interface. Nominal level2 seed 11 improved from 7.10 to 6.22 s
(12.4%); disturbed seeds 11 and 12 improved from 7.58/8.38 to 6.90/7.64 s.
The horizon is now 0.6 s. The 20-step faster candidate took 6.56 s nominally;
shortening the horizon alone took 7.14 s. The combination gave the best balance
of lap time, braking interventions and computation among the tested candidates.

| Track / dynamics | Seed | Completed | Time (s) | Peak speed (m/s) | Minimum before gate 4 (m/s) | QP failures | Braking / backup |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| level2 / nominal | 11 | yes | 6.22 | 2.78 | 1.137 | 0 | 1 / 3 |
| level2 / configured perturbations | 0 | yes | 6.08 | 2.71 | 0.775 | 0 | 3 / 2 |
| level2 / configured perturbations | 7 | yes | 7.02 | 2.98 | 0.942 | 0 | 8 / 1 |
| level2 / configured perturbations | 11 | yes | 6.90 | 2.77 | 0.555 | 0 | 7 / 1 |
| level2 / configured perturbations | 12 | yes | 7.64 | 2.75 | 1.018 | 0 | 44 / 2 |
| level2 / configured perturbations | 19 | no | 5.12 | 2.80 | 0.481 | 0 | 29 / 1 |
| level3 / randomized track and configured perturbations | 11 | yes | 8.82 | 4.15 | 0.231 | 0 | 58 / 9 |
| level3 / randomized track and configured perturbations | 12 | yes | 8.16 | 3.79 | 1.508 | 0 | 6 / 1 |
| level3 / randomized track and configured perturbations | 13 | yes | 7.94 | 3.89 | 1.053 | 0 | 12 / 4 |
| level3 / randomized track and configured perturbations | 14 | yes | 8.50 | 3.42 | 1.388 | 0 | 2 / 7 |

Nine of ten cases completed all five passes. All seven original benchmark cases
and additional level2 seeds 0 and 7 completed; additional seed 19 failed after
gate 3. That seed also failed with the previous default and the faster 20-step
candidate. It remains an unresolved planner/recovery case, not a qualified
hardware track. Zero QP failures does not mean zero rejected plans or failures.

The minimum-speed column covers the interval after the third and before the
fourth confirmed pass; for the unsuccessful row it covers only the observed
portion of that interval. Near-stop samples mean measured speed below 0.15 m/s
between the first and final confirmed pass, sampled at 50 Hz. The nominal and
disturbed level2 seed-11 regressions require zero such samples.

Across successful cases, peak estimated individual rotor force reached 94.0% of
the calibrated 0.2 N model limit, and peak measured body rate reached 5.24 rad/s
against the predicted 6 rad/s bound. These peaks describe simulation and the
internal force estimate; they do not establish the real drone's maximum safe
speed. A more aggressive candidate reached about 99% estimated rotor force and
8.50 rad/s measured body rate, then failed. That candidate is not the default.
Further increasing reward from 3.5 to 4 gained only 0.06 s nominally while
increasing braking commands from 1 to 8, so the lower reward was retained.

The selected nominal run averaged 8.6 ms in the native solver and
25.2 ms for the complete control call. Across successful cases, complete
call-time means ranged from 20.9 to 49.6 ms and p95 from 33.9 to 264.9 ms;
the largest observed call across all cases was 1421.9 ms. Benchmarks ran
sequentially with warm native caches; host load was not controlled and some
tests overlapped. Constructor and initial compilation are excluded. Calls that
skip the native solver now report zero native time instead of repeating the
previous solve time.

The simulator advances independently of control wall time. These results still
do not demonstrate real-time hardware flight at 50 Hz. Raw results, current and
previous settings/source hashes, ablations and validation details are in
the local historical artifact `docs/control/mpcc_validation.json`.

The broader `tests/integration/test_controllers.py -k test_state_controller_level2`
check has four failures in the unchanged tutorial `state_controller.py`, which
uses its own fixed trajectory and does not import the shared planner or main
controller changed here. Those failures are outside the MPCC test results.


## Reproducible performance checks

The benchmark defaults to level2. It reports simulated completion time, per-gate
speeds, minimum speeds between gates, near-stop samples, QP failures,
braking/backup commands, measured body rates, estimated/commanded rotor-force
peaks, and wall-clock
mean/p95/maximum control times and deadline misses. Initialization/code generation
is excluded from control-call timing.

```sh
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --nominal --seeds 11 --output /tmp/mpcc-nominal.json
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --seeds 11 12 --output /tmp/mpcc-level2.json
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --config level3.toml --seeds 11 12 13 14 --output /tmp/mpcc-level3.json
```

For reproducible parameter comparisons, use `--settings` with a JSON object.
Both short names such as `progress_reward` and full `mpcc_` names are accepted;
`mpc_steps` and `mpc_dt` control the horizon. Unknown keys are rejected. For example,
reproduce the previous default with:

```sh
SCIPY_ARRAY_API=1 pixi run python scripts/benchmark_mpcc.py --nominal --seeds 11 --settings '{"mpc_steps":20,"terminal_speed":2.5,"turning_acceleration":4.0,"progress_reward":2.5,"thrust_rate_weight":0.1}'
```

`--nominal` disables per-episode perturbations but retains the track configuration's
full-track randomization flag. Keep randomized runs separate from nominal runs.

The tested simulation results do not qualify the controller for hardware flight.
Some control calls exceed the 20 ms budget at 50 Hz, particularly during route
repair. A bounded real-time execution path, hardware model calibration and flight
validation remain required. Physics, sensor range, actuator bounds and room limits
are not relaxed for the benchmark.
