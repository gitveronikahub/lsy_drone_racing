AI generated summary of pervious versions from git history:

# State controller development history

These notes preserve earlier implementation descriptions and benchmark snapshots.
They are historical evidence, not the current configuration or runtime reference.
Some snapshots used `state_controller.py` for MPC; that filename now selects the
original spline tutorial. The asynchronous planning, timestamp compensation and
pole-escape features described in the archived overview are not implemented by
the current `state_controller_main.py`.

Use the [controller overview](state_controller.md) and
[current tracking MPC reference](state_controller_mpc.md) for the active pipeline.
Performance figures below apply only to their recorded snapshots and seed sets.

## Archived overview

See [State controller MPC](state_controller_mpc.md) for the planner, constraints, tuning, and evaluation.

The current MPC pipeline is implemented in `state_controller_main.py`, selected by
the level-2 and level-3 configurations. `state_controller.py` is the original spline example.

On real hardware, the MPC controller automatically enables background replanning when
the environment supplies `info["real_time"]`. Two isolated worker slots keep a slow
whole-route curve fit from delaying a new gate discovery. A prompt repair fits the
measured approach first; a separate job fits the remaining curves. Initialization
warms both slots before flight. The control loop only polls completed jobs and
continues tracking the existing route when its complete near-term preview remains
clear on the updated map. A replacement is projected from the latest measurement,
checked against current geometry and scheduled gate crossings, and rejected if its
position/tangent is inconsistent with the moving drone. An unsafe preview uses a
checked recovery target or hold while a replacement is pending. Worker maps, solvers
and caches are independent of the tracking MPC. Reset, termination and deployment
cleanup release the workers.

Simulation keeps synchronous planning by default so simulation steps remain
independent of host scheduling. Set `async_planning = true` in `[controller]` to
exercise background planning, pacing the simulator at its configured frequency.
Setting it to `false` explicitly selects synchronous planning on hardware as well.
Controllers that override the MPC route-building method retain their own pipeline.

Deployment supplies monotonic host observation timestamps. Acceleration estimation
and filtering use actual observation intervals; outgoing position/velocity commands
are extrapolated across the measured processing delay. This accounts for host-side
delay, not unmeasured mocap or radio latency. Custom real-time loops should supply
`info["observation_time"]` using `time.perf_counter()` immediately before capturing
the observation and call `controller.close()` during cleanup.

If tracking enters an observed pole's conservative buffer, the planner can now
prepend a short outward escape instead of rejecting every route. Every exceptional
segment must stay at least 15 cm from the pole centre, increase clearance throughout
the segment, and end outside the normal buffer. Gate frames, room bounds, unknown
poles and unscheduled openings remain checked. Later segments retain the existing
19/25 cm pole buffers. This is a limited recovery exception, not a global reduction
in obstacle clearance. Optional `tracking_reserve` adds clearance to curve fitting
(metres, default `0.0`); it does not change tracking or recovery limits. Speed caps
and acceleration limits retain their previous values.

Validation on 2026-11-24 passed 150 applicable unit/integration cases; six existing
failures were reproduced against the unchanged controller and excluded. Level-2
seeds 0, 7, 11 and 19 completed with synchronous recovery and with paced asynchronous
planning, with no MPC/planning solver failures. For seed 11, synchronous gate 3 →
gate 4 time decreased from 1.62 to 1.54 seconds and the four-step pole-buffer hold
disappeared. In the paced asynchronous batch, per-race control-call p99 was 6.0–7.6 ms
and the maximum was 32.0 ms. These host timings do not establish a hard deadline.
An additional paced seed-11 CLI run completed in 6.22 seconds with 12.6 ms control
p99, a 70.0 ms maximum and three deadline overruns, illustrating host timing variance.
The asynchronous batch did not improve overall simulated race duration; its
handover remains conservative, and real-flight speed gains require hardware logs.

To benchmark asynchronous planning with correctly paced simulation:

```bash
pixi run python scripts/benchmark_controller.py --controller state_controller_main.py --config level2.toml --async-planning --runs 1 --start-seed 11
```

## Earlier planner and solver experiments

## Joint gate crossing and timing: first implementation (2026-11-05)

The new local joint optimizer is implemented alongside the acados tracking MPC.
It optimizes crossing geometry and point-mass traversal time over a difficult turn.
**It is experimental and opt-in:** it saves time on shared finishes but currently
reduces completion rate. The 4 s target has not been reached. The configured flight
limits, gains, observation range, race physics, gate counters and evaluation code
were not changed for this experiment.

### Final paired validation

Both variants now enforce the same no-return routing rule. The final code was run
serially on level-2 seeds **12000–12029**, with identical resets and drone randomization:

| Metric | Legal baseline | Joint optimization |
|---|---:|---:|
| Completion | 25/30 | 21/30 |
| Mean successful duration | 5.568 s | 5.279 s |
| Median successful duration | 5.520 s | 5.240 s |
| Best successful duration | 4.680 s | 4.620 s |
| Finishes below 5 s | 2 | 4 |
| Mean tracking MPC update | 0.953 ms | 0.887 ms |
| Mean complete control call | 3.910 ms | 6.099 ms |
| Complete control p99 | 112.1 ms | 179.2 ms |
| Complete control maximum | 294.8 ms | 443.4 ms |
| Tracking MPC solver failures | 0 | 0 |

Durations above count applied steps / 50 Hz. `scripts/sim.py` prints the timestamp
of the last action, which is 0.02 s lower for the same episode. The simulator's
post-completion warp below ground is excluded from opening-intersection diagnostics;
it does not represent physical flight. The race clock and termination logic are unchanged.

All 21 joint finishes were also baseline finishes. On these **shared finishes**, the
mean saving was **0.237 s**: gate 3 → gate 4 improved from **1.266 s to 1.141 s**, and
gate 4 → final gate improved from **0.932 s to 0.832 s**. Comparing only each variant's
successful-flight mean would overstate the speed improvement because four additional
races failed with joint planning: seeds 12001, 12002, 12007 and 12021. The recorded
measured opening intersections contain no unscheduled returns in this batch. This
sample does not guarantee collision avoidance or completion on arbitrary layouts.

Earlier prototype results in this directory predate the fallback connector correction
and allowed unscheduled opening shortcuts. They are labeled as prototype evidence;
they are not the final legal-baseline comparison above.

A separate seed-11 diagnostic completed with both planners; gate 3 → gate 4 fell
from 1.62 s to 1.16 s. This single-seed profile illustrates the turn and is separate
from the 30-seed comparison above.

Historical plot artifact: `data/mpc/joint_gates_2026_11_05/gate3_to_gate4_seed11.png`.

### Steps implemented

1. Build the complete remaining route from the measured position. A discovery repairs
   that route; cached distant curves remain available. Explicit `GatePass` records
   identify scheduled gate IDs, signed directions, route coordinates and completed passes.
2. Close unscheduled finite openings in the visibility graph, including cached connector
   validation and corner rounding. Scheduled entry-to-exit segments open only their own
   gate. The tracking MPC uses matching stage-dependent permissions, including a future
   scheduled repeat. A completed current gate stays open until the clearance cursor advances.
3. Handle a measured state inside the conservative rectangular box-corner inflation:
   only the first recovery edge may use exact segment-to-box Euclidean clearance of at
   least 12 cm. Its destination and later edges retain rectangular inflation. This is
   a corner-specific change in the clearance model, not the same inflated set. Pole
   radii, room limits and closed-opening rules still apply. A regression checks the
   entire recovery segment, including collisions between otherwise clear endpoints.
4. Select the strongest local reversal from gate normals and displacement. The local
   window covers an approach, two internal crossings and an outgoing segment. Selection
   does not hard-code gate IDs. At least the first internal gate must be observed;
   unseen internal gates keep their nominal crossing geometry.
5. Fit three degree-seven Bezier pieces jointly. Shared position and first/second
   curve derivatives make the spatial tangent and curvature continuous at internal
   crossings, allowing nonzero curvature through a gate. Fixed boundary positions and
   tangents preserve handover; a window starting at the drone follows measured velocity.
6. Optimize 36 normalized variables: two aperture offsets plus three first and three
   second derivative components per internal crossing, two free 3-D control points per
   piece, and two boundary derivative magnitudes. Observed aperture offsets stay within
   ±4 cm; an inscribed octagonal cone bounds crossing angle to 20°. Unseen internal
   crossings remain centered, normal and zero-curvature.
7. Construct a convex corridor from poles, oriented frame/stand boxes, finite openings,
   room bounds and a ±35 cm tube around the existing reference. Fit QPs use sparse OSQP,
   bounded iterations and explicit numerical feasibility checks. Dense invalid segments
   add collocation samples for at most three fitting attempts.
8. Estimate traversal time using the same point-mass speed, longitudinal acceleration,
   curvature and gate caps as the trajectory timer. CasADi differentiates this objective;
   up to six projected QP steps with backtracking reduce it inside the corridor.
9. Densely validate physical segments and the exact scheduled opening sequence/direction,
   including boundary departure and plane contacts. Reject nonfinite or invalid results.
   Retime the full route and accept only an estimated improvement of at least 20 ms.
   The fallback arrays are untouched until acceptance.
10. Track the selected route with the existing lag-aware acados MPC from measured state.
    Input/slew limits stay hard; geometry constraints retain their existing shared slack.
    Measured trajectory projection cannot jump past the current gate's exit, while the
    prediction horizon can still preview a checked continuation around the frame.

Polynomial phase intervals scale shared derivatives; actual timing comes from point-mass
retiming. This is a local corridor-constrained search, not a globally minimum-time
quadrotor trajectory. Dense segment validation is not an exact continuous-polynomial
collision certificate. The model does not yet fully predict physical tracking failures.

### Use

Add this key to the **existing** `[controller]` section of your selected config to try
joint planning:

```toml
joint_planning = true
```

Then run the controller normally:

```bash
pixi run python scripts/sim.py --config=level2.toml --controller=state_controller.py
```

Omitting the key, or setting `joint_planning = false`, retains the legal baseline planner.
The no-return routing, MPC opening permissions and box-corner recovery remain active in
both modes. Acados is still the default tracking backend; `mpc_backend = "osqp"` selects
the existing solver for comparison. No simulator or evaluation script changes are needed.

### Validation and next step

Ruff and formatting checks pass. **83 applicable tests passed**, with 24 cases deselected
using the existing filters for obsolete gate-detour APIs and unrelated attitude/multi-drone
coverage. The unfiltered suite is not claimed to pass. New cases cover nominal timing
improvement, shared derivatives/nonzero curvature, timing-gradient finite differences,
rotated apertures, closed connectors, MPC permissions, recovery clearance, completed
passes, unchanged fallback arrays and invalid numerical results.

Tracking MPC remains around 0.9 ms, but synchronous joint replanning raises complete-call
p99 to 179 ms and maximum to 443 ms. Bounded iterations do not provide a 20 ms deadline
guarantee. This version is a simulator experiment, and planning must move outside the
control deadline before real-time hardware use.

The next step is to explain the four additional tracking failures and reject faster
point-mass proposals that exceed the drone's achievable response. That calls for a better
closed-loop prediction/feasibility check before further speed tuning. Alternative turn
corridors are useful where the current local corridor rejects all improvements. Faster
solver computation alone cannot deliver the remaining roughly 1.3 s average reduction.

Reproducible benchmark inputs, all episode outcomes, source/config hashes, source snapshots
and test logs are in `data/mpc/joint_gates_2026_11_05/`. Documentation, local tests and
benchmark artifacts remain covered by the requested ignore rules. Runtime changes require
`state_controller.py`, `state_controller_planner.py`, `state_controller_trajectory.py`,
and the new `state_controller_joint.py`; the existing untracked
`state_controller_acados.py` must also be included when pushing.

## Acados tracking MPC (2026-11-04)

`StateController` now uses **acados SQP-RTI with partial-condensing HPIPM** by default.
The controller continues to send full-state commands with measured position/velocity and
compensated acceleration. The trajectory planner, race configuration, physics, observation
range, gate counters and competition evaluation are unchanged. The spatial Bezier curve
fitter still uses its existing OSQP implementation.

**Faster computation has not established an average race time below 5 s.** The MPC change
solves the same tracking problem more quickly; the simulator still advances at 50 Hz.
Flight time depends on the physical trajectory and tracking response, not time spent solving
an otherwise equivalent QP. Finer grids were tested and rejected because they increased
collisions: 15 × 40 ms and 30 × 20 ms completed only 2/4 screening races each; 20 × 30 ms
completed 1/4. The retained grid is 10 × 60 ms.

A paired run over **30 new level-2 seeds (8000–8029)** with the final code gave:

| Metric | OSQP | acados |
|---|---:|---:|
| Completion | 23/30 | 23/30 |
| Mean successful flight time | 5.484 s | 5.477 s |
| Best successful flight time | 4.880 s | 4.880 s |
| Mean MPC update, including Python preparation/API | 2.216 ms | 0.876 ms |
| Median MPC update | 2.116 ms | 0.829 ms |
| Mean complete control call | 5.132 ms | 3.466 ms |
| Median complete control call | 2.297 ms | 1.004 ms |
| MPC solver failures | 0 | 0 |

The MPC update is about **2.5× faster**. Acados's native solver averaged
0.275 ms; the rest of its MPC time includes Python stage updates and warm-start handling.
The two backends shared 22 successful seeds; per-episode outcomes and shared-finish latency
comparisons are recorded in the report. Equal completion counts do not mean identical failed seeds.
Two acados races finished below 5 s, but the average remains **5.477 s**.

These measurements do **not** establish hard real-time execution. The complete acados control
call has a p99 of 109.3 ms, a maximum of 336.5 ms, and
206 calls above the 20 ms budget out of 8542. Expensive map/curve
replanning remains a latency bottleneck outside the tracking MPC. Compilation/initialization
is measured separately, not counted as flight time. These are local macOS ARM timings.


### Implementation

- The OCP has 12 states: position, velocity, acceleration, and the preceding effective input.
  Three controls select effective acceleration; a fourth is the shared, nonnegative stage slack.
- Dynamics use the exact discrete first-order acceleration-lag model, with the existing
  0.11 / 0.11 / 0.06 s response times. The preceding-input state makes input slew a local
  stage constraint, which HPIPM can exploit without constructing a dense horizon QP each tick.
- Linear least-squares weights and a unit cost scaling reproduce the condensed OSQP objective:
  position weights 300/300/400, velocity weight 6, acceleration weight 0.08, input-difference
  weight 0.2, and shared slack cost `10000*s**2 + 10*s`. The first difference-cost reference
  accounts for the disturbance update separately from the hard command-slew constraint.
- Every solve fixes the initial state to current measured position/velocity, estimated
  acceleration and the previous transmitted input expressed in current effective units.
  References and constraints are refreshed from the current map and gate cursor.
- Position/velocity bounds, inflated gate/pole halfspaces, forward-crossing commitment and
  the interpolated rotated gate corridor retain the previous shared-slack semantics.
  Input magnitude and slew are hard constraints. Disturbance-aware input bounds ensure
  the effective input survives conversion to the transmitted ±11 m/s² command.
- One SQP-RTI iteration solves a convex QP here because dynamics, output maps and constraints
  are linear. This does not add a nonlinear full-drone dynamics model or learned parameters.
- The warm start shifts the previous control solution and rolls states forward from the
  latest measurement. Failed status, nonfinite controls, and controls outside hard bounds or
  slew tolerance reset the native solver and trigger the existing bounded braking fallback.
- Generated libraries are cached under `c_generated_code/state_<signature>/`. The signature
  includes backend source, dynamics, grid, constraint count, platform, CasADi version and
  acados library path/build timestamp. A build lock protects concurrent processes. Repeated
  episodes reuse compiled code while allocating independent solver state. First use requires
  code generation/compilation during initialization, outside flight/control timing.

The implementation follows the [acados Python interface documentation](https://docs.acados.org/python_interface/index.html).
It is tested on this macOS ARM environment. The existing project setup also provides the
platform-specific acados build tools; no new package dependency was added.

### Running and comparison

Normal simulation uses acados automatically:

```bash
pixi run python scripts/sim.py --config=level2.toml --controller=state_controller.py
```

Optional controller settings, under the existing `[controller]` section:

```toml
mpc_backend = "acados" # default; "osqp" selects the previous backend for comparison
mpc_steps = 10
mpc_dt = 0.06
```

Use `pixi run` so the existing acados activation/setup runs. Missing or broken acados builds
raise an initialization error; there is no silent switch back to OSQP. Generated libraries
are local build artifacts and should not be committed.

Ruff passed, including the new backend and its local tests. **62 applicable tests passed**:
53 unit cases and 9 state-controller integration cases. Added coverage checks the entire
acados control/slack solution against a high-accuracy condensed QP, including rotated gates,
nonzero disturbances and input history; it also checks native solver failure, nonfinite
outputs, invalid finite outputs, compilation reuse and independent solver state. The 24
previously excluded old gate-detour API and unrelated attitude/multi-drone cases remain
excluded. This is not a claim that the unfiltered suite passes.

Reports, controller snapshots, source/config hashes, timings, individual race outcomes and
screening experiments are in `data/mpc/acados_2026_11_04/`. The benchmark and documentation
remain covered by the local ignore rules. Include the new runtime module
`lsy_drone_racing/control/state_controller_acados.py` when pushing the controller.

## Prior gate-to-gate curve planner (2026-11-04)

MPC is retained. The new planner reduces the near-stop in the gate 3 → gate 4 reversal by
fitting a complete gate-to-gate curve, instead of relying only on independent short corner
blends. **The requested average below 5.309 s has not been achieved.** The selected controller
is faster, but still has failures on randomized level-2 races.

A separate paired batch (seeds 7000–7029, unchanged `level2.toml`) gave:

| Metric | Previous reliability controller | Updated controller |
|---|---:|---:|
| Completion | 25/30 (83.3%) | 23/30 (76.7%) |
| Mean successful time | 6.569 s | 5.470 s |
| Median successful time | 6.640 s | 5.420 s |
| Best successful time | 5.700 s | 4.780 s |
| Finishes below 5.309 s | 0 | 10 |
| Mean gate 3 → gate 4 time, shared finishes | 1.473 s | 1.207 s |
| MPC solver failures | 0 | 0 |

All 23 updated finishes also finished with the previous controller. On those shared finishes,
the mean saving was **1.132 s**. The two additional failures were seeds 7010 and 7019; the
other failed seeds were shared. The validation batch was run after selecting the main curve
planner and settings. Later approach-cap checks on tuning seeds 0–19 did not improve the
speed/reliability tradeoff, so the validated settings were retained. These are simulator
results for this configured course, not a guarantee for the next competition sample.

For seed 0 specifically, total time fell from 6.740 s to 4.920 s and gate 3 → gate 4 fell from
1.900 s to 1.060 s. The improvement varies with newly measured gate/pole positions. Final
profiles for seeds 0, 7, 11 and 19 all completed. Some faster experimental settings averaged
below 5.309 s on tuning seeds but failed too often, including a fine-grid variant that
completed only 11/20 races. They were not retained.

### Steps taken

1. Build the full remaining visibility route as before, preserving the gate sequence and
   requested crossing directions. Insert gate centres as protected anchors.
2. Fit a degree-seven Bezier curve over an entire leg. Its endpoints match the anchors;
   endpoint tangents match the gate normals; endpoint curvature is zero. When repairing a
   measured approach, its initial tangent follows measured velocity. The first approach
   retains the original geometry until that gate pose has been observed.
3. Solve a small eight-variable QP that fits the visibility route and penalizes jerk, with
   separating planes for inflated poles, oriented gate/stand boxes, room bounds and finite
   gate openings. An intermediate return through an opening is rejected. The curve cache
   rechecks current geometry and openings on reuse.
4. Check every densely sampled curve segment against the physical planning geometry. If a
   curve cuts a box corner between QP collocation points, add samples there and retry, up to
   four fits. A failed solve or invalid curve retains the existing rounded route. Accept a
   valid replacement only when its estimated traversal time improves by at least 5 ms.
5. Compute the point-mass speed envelope from curvature, gate speed caps, acceleration and
   terminal braking. The first gate in a repaired route has a 2.2 m/s approach cap; unobserved
   gates retain their 2.0 m/s cap. This gives time to correct alignment after a pose update.
6. Allow the MPC horizon to preview a safe turn around the current frame without forcing a
   zero-speed reference at its short exit. Release the old infinite crossing-plane constraint
   only after the reference clears the finite frame. Measured passage still controls the
   gate cursor. If the continuation returns through the current opening, keep the exit stop.
7. Use actual reference displacement along the gate normal for crossing clearance; raw path
   arc length is not an axial distance on a curved trajectory. Add a soft gate-centred corridor
   at the interpolated crossing between prediction stages, including rotated gate coordinates.
8. Replan from measured position/velocity after map discoveries; track the spatial curve using
   the existing lag-aware MPC and bounded acceleration commands. Off-path speed scaling remains
   active, with a 0.25 m error scale. Command bounds and measured-state feedback remain active.

The spatial curve is checked against sampled segments; MPC tracking and its crossing corridor
are approximate and use soft constraints. These checks do not establish a collision-free
closed-loop guarantee. The remaining validation failures include a blocked/timeout case and
collisions around pose updates. A 76.7% completion rate is still below the previous controller's
83.3% on this batch, despite exceeding the evaluation's 50% minimum.

Current settings: 10 stages × 60 ms, 6.5 m/s cruise cap, 15.4 m/s² effective per-axis input
bound, 13 m/s² along-curve acceleration, 12 m/s² turning acceleration, 6 m/s² initial takeoff
acceleration, and 4.0 / 2.0 / 2.2 m/s known / unseen / current-approach gate caps. Transmitted
commands remain bounded by ±11 m/s² and 120 m/s³ slew; future prediction slew remains 45 m/s³.
The 4.0 m/s cap is an upper bound, not a promise to reach that speed at each gate.

Ruff passed repository-wide; formatting checks passed for the changed runtime and unit files.
**47 applicable unit tests and 9 state-controller integration cases passed.** This includes
curve endpoint/tangent/curvature checks, a new pole invalidating a cached curve, continuous
safe turn preview, and the conservative stop for an unsafe return. The 11 preexisting tests
for the previously discarded gate-detour API and 13 unrelated attitude/multi-drone cases were
excluded, as in the previous validation. This is not a claim that the full unfiltered suite passes.

Reports, individual race outcomes, source snapshots/hashes and profiles are in
`data/mpc/gate_curves_2026_11_04/`. Times count all applied 50 Hz steps; `scripts/sim.py` reports
one tick (20 ms) less for the same race. No evaluation/physics/configuration changes were made.
The existing local ignore rules still cover experiments, tests and this documentation. The
new **runtime** module `lsy_drone_racing/control/state_controller_curve.py` must accompany the
controller and trajectory files when pushing.

Run the updated controller normally:

```bash
pixi run python scripts/sim.py --config=level2.toml --controller=state_controller.py
```

## Prior reliability correction (2026-11-04)

The speed-focused setup was not reliable enough for evaluation. On an additional 100 level-2
races (seeds 5000–5099), the previous working-tree snapshot completed **41/100**; the current
controller completed **90/100**. Both versions used unchanged race randomizations, disturbances,
sensor range, bounds, and simulation/control frequencies. The candidate was selected before
running this seed batch. This is evidence for the configured level-2 course, not a guarantee
on every layout or seed.

| Metric | Previous | Current |
|---|---:|---:|
| Completion | 41/100 | **90/100** |
| Failure rate | 59% | **10%** |
| Mean successful time | 5.495 s | **6.728 s** |
| Solver failures | 0 | 0 |

Reliability takes precedence over the earlier 40 ms speed target. The controller keeps MPC,
point-mass trajectory timing, full-route planning, measured-state feedback, and disturbance-aware
command bounds. Current settings are:

| Setting | Value |
|---|---:|
| Prediction stages / spacing / horizon | 10 / 60 ms / 0.60 s |
| Cruise speed | 6.5 m/s |
| Effective acceleration bound per axis | 11 m/s² |
| Observed / unseen gate reference speed | 2.8 / 2.0 m/s |
| Trajectory acceleration / turning acceleration | 10 / 11 m/s² |
| Initial takeoff acceleration | 4.4 m/s² |
| Transmitted command bound / slew bound per axis | 11 m/s² / 120 m/s³ |

The reference sampler now reduces speed when measured motion drifts away from its current
curve: `scale = max(0.35, 1 / (1 + (cross_track_error / 0.15)**2))`. On-curve references retain
their nominal speed law. Off-curve references leave time to recover alignment before advancing
into the next turn. This keeps the control loop tied to measured state and preserves bounded
command changes.

Timeout diagnostics also exposed a blocked-route problem: holding a point just outside the
planning bounds can prevent every subsequent connector search. The fallback now requests a
point inside those bounds only when the intervening segment clears inflated gates and poles.
Only that recovery segment may start outside the flight bounds; route searches retain their
normal bound checks. Some blocked-route and collision cases remain unresolved, including ten
failures in the additional batch. The experimental wider pole margins, alternative connectors,
coupled speed envelopes, and missed-gate retry prototypes were not retained.

Validation passed **44 applicable unit cases and 9 state-controller integration cases**, including
level-2 seeds 0, 7, 11, and 19 and all four level-0 yaw variants. Ruff lint and formatting passed.
The ignored tests for the previously discarded gate-detour implementation and unrelated
attitude/multi-drone cases were excluded. The controller still has occasional computation
overruns, especially under concurrent local workloads; these runs do not establish hard
real-time behavior.

Reports, source hashes, per-episode outcomes, and the failed seed list are saved in
`data/mpc/reliability_2026_11_04/`. The prior snapshot matches all three controller-module hashes
in the preceding micro-optimization report. Benchmark, tests, and documentation remain local
under the existing ignore rules.

## Prior micro-optimization against `a2bf501` (2026-11-04)

The latest change keeps the pulled controller's six-stage MPC and point-mass planner. It raises
the along-curve acceleration/braking limit from 12.5 to 13.2 m/s² and makes the QP input bounds
consistent with command conversion. The **40 ms target has not been consistently demonstrated**.

Profiling identified turn transitions as the largest avoidable slowdown. On seed 0, gate 3 to
gate 4 took 1.56 s, with 0.48 s below 1 m/s and a minimum speed of 0.29 m/s. The updated controller
takes 1.36 s for that leg; total time changes from 5.44 to 5.16 s on that seed. These improvements
vary substantially with the seed. Peak speeds in the profiled races were below 3.8 m/s, well
below the 18.42 m/s cruise cap. Increasing that cap is therefore not the useful next adjustment.

The QP previously permitted effective acceleration up to 25.88 m/s² while transmitted commands
were clipped to ±11 m/s² after dividing by the nominal gain of 1.4 and compensating disturbance.
Planned inputs now intersect the original limits with
`disturbance ± command_gain * command_limit`. Thus predictions use inputs that survive output
clipping. This is consistency with the command interface; the response model remains approximate.
The modest reference-acceleration increase reduces the time spent rebuilding speed after turns.

All comparisons use unchanged level-2 randomizations and disturbances. Times count applied
simulation steps at 50 Hz; 40 ms is two ticks. The baseline modules were saved from commit
`a2bf501e51345c75ab34a716693ab796bba1c5f6` before testing.

| Seeds | Baseline finishes | Updated finishes | Shared finishes | Mean saving on shared finishes |
|---|---:|---:|---:|---:|
| 0–19 | 8/20 | 9/20 | 8 | 42.5 ms |
| 1000–1019 | 12/20 | 13/20 | 12 | 61.7 ms |
| 2000–2019 | 11/20 | 12/20 | 11 | 27.3 ms |
| 3000–3019 | 12/20 | 11/20 | 10 | 18.0 ms |
| 4000–4019, additional validation | 8/20 | 10/20 | 8 | 20.0 ms |
| Combined | 51/100 | 55/100 | 49 | **35.1 ms** |

The median paired saving is 20 ms. The mean over *all* successful races changes only from
5.5396 to 5.5305 s, a 9.1 ms difference: the versions complete different subsets of races.
Consequently this result does **not** establish a 40 ms improvement in the competition's
successful-race average. Completion improves overall but remains low, and some individual
previously successful seeds fail with the update. Both versions have zero solver failures.
The final twenty-seed batch was checked after choosing the change; it was not used for retuning.

Other measured options were rejected: wider corner blends saved 71.1 ms on shared finishes
but reduced completion from 43/80 to 40/80. Increasing along-curve acceleration to 13.5 m/s²
reduced completion to 38/80. More MPC preview and a longer final runout did not provide a
consistent gain. Squared-speed interpolation also reduced completion in the tested combination.
These are tuning comparisons, not performance guarantees on unseen layouts.

Further optimization should target connectors chosen for traversal time and turn radius,
instead of distance alone, and the tracking response through tight turns after map discoveries.
The MPC currently previews 0.36 s; increasing that horizon requires tuning the turn tracking
jointly. Warm controller computation was typically around 1.3–1.5 ms per step, so reducing
ordinary computation time alone does not shorten a race simulated at a fixed 50 Hz.

Validation passed 17 focused cases covering the point-mass envelope, prediction model, command
continuity, failed/nonfinite solves, reset, final stopping, and disturbance-aware command bounds.
Ruff lint and formatting passed. The ignored tests for the previously discarded gate-detour
implementation were not included. Evaluation scripts and race settings were unchanged.

Detailed per-episode results, source hashes, paired comparisons, experimental alternatives,
and traces are stored locally in `data/mpc/micro_optimization_2026_11_04/`. The JSON reports and
this document remain ignored by Git. Reproduce a current-controller batch with:

```sh
pixi run python scripts/benchmark_controller.py --start-seed 4000 --runs 20 --output /tmp/mpc_micro.json
```

## Archived design and benchmark notes

The sections below describe earlier controller versions. Some tuning values and the gate-detour
restriction were discarded before pulling `a2bf501`; the current measurements are above.

`state_controller.py` keeps the existing 16-value full-state interface. It now combines a
full-route point-mass trajectory planner with a translational model predictive controller.
`config/level2.toml` already selects this controller; no configuration change is required.

## Planning and control

The planner reads only observations. It uses `gate_sequence`, `gate_sequence_direction`,
and `n_gates_passed`, including repeated gates and reverse passes. A gate's full quaternion
defines its crossing normal. Discoveries and subsequent position or orientation updates
repair the remaining route from measured position. Acceleration commands and the disturbance
estimate survive these repairs, avoiding a reset of the control input.

The planner connects approaches and exits for **all remaining gate passes**, including revisits.
It uses currently observed poses; unobserved objects retain their nominal observation values.
If a later connection is blocked, only the checked prefix is used. Intermediate exits therefore
have an outgoing path instead of being stopping targets.
Visibility edges are checked over their entire length against inflated pole cylinders,
oriented gate-frame collision boxes, the supporting stands, and the configured flight bounds.
**Gate openings are closed during connector planning.** The only permitted opening crossing
is the explicit entry-to-exit segment of the scheduled gate pass, in its requested direction.
Thus an aligned next gate behind the drone requires a detour outside the previous frame;
the planner cannot shorten the route by flying backwards through its opening. A scheduled
repeat remains possible, but approaching the wrong side requires going around first.
Corner blending uses the same closed-opening checks, and cached connectors are rechecked.
The closed areas rotate with each gate and extend 0.48 m laterally/vertically from its centre,
matching the inflated frame footprint. Extra exit waypoints permit sideways escape beside poles.
Approach and exit lengths shrink when a nearby pole obstructs a long straight crossing.
If no checked connector exists, the controller holds/brakes and periodically retries; it
does not substitute an unchecked direct path. The previous gate remains the planning target
until the drone has actually crossed and reached its exit clearance.
Measured path progress is restricted to that current pass, so a nearby or repeated future
gate cannot attract the drone's progress to a later part of the route. A discovery after
crossing connects to the exit rather than sending the drone back to that gate's entry.

The trajectory architecture has four stages:

1. **Checked route:** `state_controller_planner.py` finds connectors through the ordered gates.
   A passed gate advances a cursor through the existing route; passage alone does not rebuild
   the trajectory or change the outgoing reference direction.
2. **Smooth geometry:** `state_controller_trajectory.py` inserts each gate centre as an anchor
   and replaces free corners with quintic Bezier blends. The blends have zero curvature at
   their endpoints. Each sampled blend is checked against inflated geometry and shrunk if it
   cuts a corner into an obstacle. A corner that cannot be rounded receives a stopping speed.
3. **Point-mass timing:** using `p_dot = v` and `v_dot = a`, the speed envelope enforces
   `speed² * curvature <= turning_acceleration`. Backward braking and forward acceleration
   passes apply `v_next² <= v² + 2 * acceleration * distance`. The final checked endpoint has
   zero speed. Horizon references follow measured curve progress, not an episode clock.
4. **Measured-state MPC:** the existing constrained QP tracks those position/velocity targets
   and accounts for inner-loop acceleration lag. Thus point-mass planning is augmented with
   an actuator-response model when computing the acceleration actually transmitted to the drone.

Connectors and rounded corners are cached across discoveries. Their geometry signatures include
the poles and oriented gate boxes overlapping each local area, including stands. An object moving
into that area, a rotation, or a pole-clearance change invalidates the affected cache entries.
Unchanged distant geometry can therefore be reused when repairing the full route. The speed
profile is recalculated for the current observations and initial velocity. Cached geometry is
discarded on an episode reset. Curve checks use samples roughly 15 mm apart; the MPC's soft
constraints and approximate dynamics still require empirical validation.

At each environment step, MPC predicts position, velocity, and acceleration over 12 intervals
of 60 ms. Its first-order acceleration response models the inner controller's lag, with nominal
time constants of 110 ms horizontally and 60 ms vertically. These are approximate simulation
response parameters, not universal drone constants. A filtered velocity difference estimates
the current acceleration, and a bounded disturbance estimate compensates persistent mismatch.
The command-to-acceleration gain is calibrated to 1.4 for the nominal cf21B inner controller.
MPC optimizes effective acceleration `u`; the transmitted command is `(u - disturbance) / gain`.
The previous input and the first command-rate constraint use that same conversion.

The objective tracks the timed curve's position and velocity while penalizing acceleration and
changes in acceleration. Gate speed limits apply at their locations along the curve. Corner
speed depends on the curve's actual curvature; collinear waypoints impose no extra slowdown.
The stopping profile applies at the end of the checked route, rather than at each gate exit.
Path progress follows measured motion, rather than advancing on an episode-wide clock.
The initial reference speed uses the component of measured velocity along the route. Sideways
motion and motion against a newly replanned route do not count as forward speed. Below 0.30 m
altitude, reference acceleration is reduced to leave more time for takeoff. Gates whose exact
pose has not been observed receive a lower crossing speed than observed gates.

A soft crossing-plane constraint keeps predictions beyond the current gate once the reference
has crossed it. For exits that immediately reverse direction, the preview stops at the rounded
exit until passage is measured, then releases the continuation. The gate cursor advances after
confirmed passage and axial clearance, measured progress through the planned curve exit, or
clearance beyond the frame's lateral/vertical extent. Keeping the same curve avoids replacing
its turnaround with a new connector while the drone is still following the exit.
MPC also receives obstacle halfspaces filling unscheduled openings. An opening is allowed only
within the reference window of its scheduled, not-yet-completed pass. Confirmed passage closes
that opening immediately, even while the controller is still clearing its exit; a later
scheduled revisit can reopen it in its own reference window. These tracking constraints retain
the existing geometry slacks, while the route search rejects forbidden crossings outright.
Tight turns and nearby obstacles still require physically necessary speed reductions.
If a discovery blocks the route, the last valid exit clearance is retained. After a measured
crossing, the planner connects directly toward an exit without first requiring a connector
back to the gate entry. Short exits retain their own clearance instead of requiring progress
beyond the end of the planned route. Blocked or exhausted routes are retried.

OSQP is accessed through CasADi, already provided by the installed Crazyflow dependency.
The controller does not generate or compile an acados solver. It warm-starts each quadratic
program and checks the solver status and finiteness of the result before using it.

## Limits and interface semantics

Current tuning values are near the start of `StateController.__init__`:

| Setting | Value |
|---|---:|
| Cruise reference speed / per-axis velocity bound | 6.5 m/s |
| Observed gate reference speed | 3.0 m/s |
| Unobserved gate reference speed | 2.2 m/s |
| Planned effective acceleration limit, each axis | 11 m/s² |
| Transmitted acceleration limit, each axis | 11 m/s² |
| Transmitted acceleration slew limit, each axis | 120 m/s³ |
| Future planned effective acceleration slew limit, each axis | 45 m/s³ |
| Point-mass longitudinal acceleration/braking | 10.5 m/s² |
| Point-mass turning acceleration | 12 m/s² |
| Initial trajectory acceleration below 0.30 m altitude | 4.4 m/s² |
| Nominal command-to-acceleration gain | 1.4 |
| Prediction horizon | 0.72 s |

Position tracking weights are `[300, 300, 400]`; the velocity tracking weight is 6.
OSQP uses absolute/relative tolerances of `1e-3` and at most 3000 iterations. Solver status
and finite-result checks remain mandatory; increasing the iteration budget does not authorize
using a failed solution.

Velocity, room-bound, and obstacle halfspaces use heavily penalized nonnegative slacks. This
allows recovery when a new measurement invalidates the previous prediction, instead of repeatedly
failing an infeasible optimization. Acceleration input bounds and input-rate bounds are hard
constraints; the compensated transmitted acceleration is additionally clipped and rate limited.
The model and soft geometry constraints do not constitute a collision-avoidance guarantee.

The returned command contains measured position and velocity, the MPC's compensated acceleration
(excluding gravity), a zero-yaw quaternion, and zero body rates. Setting position and velocity
references to their measured values lets MPC supply the outer feedback through acceleration
feedforward, while the existing state/attitude controller computes orientation and thrust. These
fields describe an instantaneous feedback command, not an independently scheduled spline.

A failed or nonfinite solve uses a bounded braking command. `solver_failures` and
`last_solver_status` expose diagnostics. Rendering shows the local route in green and predicted
positions in blue. Reset callbacks rebuild episode-specific state from the next observation.

## Reproducible evaluation

Run the supplied benchmark without modifying the competition evaluation script or race settings:

```sh
python scripts/benchmark_controller.py --runs 20 --output /tmp/state_mpc_seeds_0_19.json
python scripts/benchmark_controller.py --start-seed 100 --runs 20 --output /tmp/state_mpc_heldout.json
```

An absolute `--controller` path can evaluate a saved original controller on the same seeds.
Reports contain completion rate, mean time on successful runs, gate passage times, solver
failure counts, mean/p99/max controller latency, and 20 ms deadline misses at 50 Hz. Controller
construction is measured separately. Simulation time counts all applied actions, so values may
differ by one environment tick from `scripts/evaluate.py`.

Runtime controller code consists of `state_controller.py`, `state_controller_planner.py`, and
`state_controller_trajectory.py`, together with the normal package/environment dependencies.
Test files are not imported by the simulation.

Tests cover gate-frame rotations, forward/reverse crossings, pole clearance between endpoints,
orientation-only discovery, the prediction model, bounded commands across replans, solver-failure
braking, continuous velocity through intermediate exits, reversal commitment, gate-order
preservation, blocked continuation, final stopping, curvature and point-mass speed bounds,
local cache invalidation, trajectory reuse at passage, and reset behavior. Physical deployment
needs separate validation of response times,
clearance margins, and timing on the deployment computer.

## Validation of gate detours

Regression tests check that aligned return routes and their rounded curves have exactly the
scheduled opening crossings, including reverse directions, discoveries after passage, and
repeated gate passes. They also check rotated/tilted gates, blocked detours, tight exits beside
poles, and closure of a passed opening before the gate cursor advances.

Three simulation cases check actual opening crossings for aligned gates, a rotated reverse
race, and a repeated forward pass. Each completes with exactly its requested signed gate order;
the tests stop at the final passage, before the environment's post-finish teleport.
Validation passed 49 unit cases and 12 state-controller integration cases (61 total), together
with repository-wide Ruff lint and formatting checks.

An additional randomized level-2 batch on seeds 0–19 completed 15/20 races with a mean successful
time of 5.916 s, versus 16/20 and 5.923 s before this restriction. Failures remain; this change
enforces the route-crossing rule rather than establishing reliable race completion. The local
report is `data/mpc/no_gate_shortcuts_2026_11_04/seeds_0_19.json`.

## Point-mass trajectory results before the gate-detour restriction

The previous controller and planner are frozen from commit
`69155ff44154d518dfeec8799fc5218d1ce309a4`. Both versions use the unchanged `level2.toml`,
including randomized drone parameters and disturbances. Times count applied simulation steps
at 50 Hz. Successful-time means exclude failures, so completion counts must be considered
alongside speed.

| Seeds | Previous completion | Point-mass completion | Previous mean successful time | Point-mass mean successful time |
|---|---:|---:|---:|---:|
| 0–19 | 16/20 | 16/20 | 6.23 s | 5.92 s |
| 1000–1019 | 16/20 | 14/20 | 6.46 s | 6.05 s |
| 2000–2019 | 14/20 | 14/20 | 6.43 s | 5.97 s |
| Combined | 46/60 | 44/60 | 6.37 s | 5.98 s |

On the **40 seeds completed by both versions**, the mean saving is **0.386 s**, with a
median saving of **0.360 s**. The new median successful time is **5.96 s**, and the best is
**5.46 s**. **26 of 60 races** finished below six seconds, compared with 4 before.

The average successful time meets the six-second target, but **reliable sub-six-second racing
has not been achieved**. Completion declined from 76.7% to 73.3%. Smoother reference geometry
does not by itself establish more reliable flight at these speeds. These seed ranges were
inspected during development and validation; they are regression comparisons rather than an
independent estimate of performance on unseen tracks. Failed seeds and paired episode results
are recorded in `data/mpc/point_mass_2026_11_04/comparison.json`.

Both versions had zero solver failures. For the point-mass version, mean controller computation
was 3.45–4.24 ms per batch and p99 was 14.89–16.13 ms. There were 81 overruns of the 20 ms
control interval in 17,586 steps, with a maximum of 40.17 ms. Runs overlapped other local work;
these measurements do not establish a hard real-time guarantee.

Validation passed **38 unit cases and 9 state-controller integration cases**, including
randomized level-2 seeds 0, 7, 11, and 19 and the four level-0 yaw variants. Ruff lint and format
checks passed across the repository. Evaluation scripts and race configuration were unchanged.

The six per-batch reports and `comparison.json` are stored locally in
`data/mpc/point_mass_2026_11_04/`. JSON reports are ignored by Git. The comparison records the
baseline commit, source hashes, and checks that both saved baseline modules match that commit.
To run the current controller on the same seed ranges:

```sh
pixi run python scripts/benchmark_controller.py --start-seed 0 --runs 20 --output /tmp/point_mass_0.json
pixi run python scripts/benchmark_controller.py --start-seed 1000 --runs 20 --output /tmp/point_mass_1000.json
pixi run python scripts/benchmark_controller.py --start-seed 2000 --runs 20 --output /tmp/point_mass_2000.json
```

## Earlier speed tuning, before point-mass trajectories

The baseline is the controller in commit `39be30f`, before this speed adjustment. Both versions
were simulated with the unchanged `level2.toml`, including its randomizations and disturbances.
Times count applied simulation steps at 50 Hz and exclude controller initialization time.

| Seeds | Baseline completion | Tuned MPC completion | Baseline mean successful time | Tuned MPC mean successful time |
|---|---:|---:|---:|---:|
| 0–19 | 17/20 | 16/20 | 8.60 s | 6.23 s |
| 1000–1019 | 13/20 | 16/20 | 8.89 s | 6.46 s |
| Combined | 30/40 | 32/40 | 8.73 s | 6.35 s |

On the **25 seeds completed by both versions**, the mean improvement is **2.36 s** and the
median improvement is **2.00 s**. These paired results avoid comparing different subsets of
successful races. The improvement is not at least two seconds on every individual seed.
The best tuned race is **5.74 s**; only **2 of 40 races** finished below six seconds.
Consistent sub-six-second completion has therefore **not** been achieved. The tuned controller
still failed seeds 12, 13, 15, 17, 1001, 1009, 1018, and 1019. Both seed ranges were inspected
during development, so these are regression results rather than independent held-out results.

Across these 40 races, solver failures decreased from 2425 to zero. In the final benchmark,
mean control computation was 3.32–3.54 ms and p99 was 15.44–15.54 ms. There were 25 deadline
overruns in 12,924 control steps, with a maximum of 55.77 ms. These runs overlapped other local
validation, and timing depends on machine load; this is not a hard real-time guarantee.

The local reports are saved in `data/mpc/speedup_2026_11_04/`, including `comparison.json`
with paired seed results and four per-episode benchmark reports. JSON reports are ignored by
Git. Reproduce the comparison without changing the competition evaluator:

```sh
git show 39be30f:lsy_drone_racing/control/state_controller.py > /tmp/state_mpc_baseline.py
pixi run python scripts/benchmark_controller.py --controller /tmp/state_mpc_baseline.py --start-seed 0 --runs 20 --output /tmp/mpc_before_0.json
pixi run python scripts/benchmark_controller.py --controller /tmp/state_mpc_baseline.py --start-seed 1000 --runs 20 --output /tmp/mpc_before_1000.json
pixi run python scripts/benchmark_controller.py --start-seed 0 --runs 20 --output /tmp/mpc_after_0.json
pixi run python scripts/benchmark_controller.py --start-seed 1000 --runs 20 --output /tmp/mpc_after_1000.json
```

Validation passed 27 controller/planner unit cases and nine state-controller integration cases,
including randomized level-2 seeds 0, 7, 11, and 19 and all four level-0 yaw cases. Ruff check
and format checks passed across the repository. No evaluation script or race configuration
was changed.

## Earlier continuing-route validation

Compared with the preceding one-gate MPC, using the same level-2 configuration and the
same 3.5 m/s cruise, 1.8 m/s gate, and 6 m/s² acceleration settings for both controllers:

| Seeds | One-gate MPC completion | Continuing-route MPC completion | One-gate mean successful time | Continuing-route mean successful time |
|---|---:|---:|---:|---:|
| 0–19 | 17/20 | 20/20 | 10.38 s | 8.88 s |
| 100–119 | 19/20 | 19/20 | 11.62 s | 8.85 s |
| Combined | 36/40 | 39/40 | 11.04 s | 8.86 s |

Successful-time averages exclude failed runs, so they cover different subsets of seeds.
On the 35 seeds completed by both controllers, mean time decreased from 11.04 s to 8.79 s
(20.4%). The remaining failure was a collision on seed 112 after the first gate. Both seed
ranges informed tuning, so these results are regression comparisons, not independent
held-out estimates or a guarantee on every randomized track.

In the final runs, mean control computation was about 4.2 ms and p99 was 14.93–15.45 ms.
There were 64 deadline overruns in 17,379 steps, with a worst observed step of 33.39 ms.
Timing includes occasional geometry replans and varies with machine and load. This Python
implementation does not provide a hard 20 ms timing guarantee.

Validation also passed 22 unit cases and 9 integration cases, including the four existing
level-0 yaw variants and four randomized level-2 regression cases. Ruff checks passed.
