# State controller and MPCC++ pipelines

The regular tracking MPC and acceleration-based MPCC++ share a spatial route
planner, an acceleration-response model, feedback estimation and the Crazyflie
full-state command interface. They differ in how they choose progress along the
route during prediction.

## Select an implementation

| Controller filename | Implementation | Purpose |
| --- | --- | --- |
| `mpcc++.py` | `acceleration_mpcc.MPCCController` | Current acceleration-based contouring controller; selected by `config/level2.toml` and `config/level3.toml`. |
| `state_controller_main.py` | `state_controller_main.StateController` | Regular MPC tracking position/velocity references from the point-mass trajectory. |
| `state_controller.py` | `state_controller.StateController` | Original fixed-waypoint cubic-spline tutorial; it does not run the tracking MPC. |
| `mpcc.py` | `mpcc.MPCCController` | Separate experimental rigid-body/rotor-level MPCC; it is not the implementation loaded by `mpcc++.py`. |

A `--controller` argument to `scripts/sim.py` overrides the filename in the config:

```sh
pixi run python scripts/sim.py --config level3.toml --controller 'mpcc++.py' --render false
pixi run python scripts/sim.py --config level3.toml --controller state_controller_main.py --render false
```

Both current pipelines require `control_mode = "state"`. MPCC++ requires acados;
the regular tracking MPC also supports OSQP. The MPC prediction interval defaults
to 60 ms, independently of the 20 ms environment control interval at 50 Hz.

## Shared pipeline

```text
observations and ordered gate passes
  -> observed map and checked visibility route
  -> corner rounding and checked gate-to-gate curve fitting
  -> measured projection onto the route
  -> tracking MPC or contouring MPC
  -> compensated, limited acceleration in a full-state setpoint
  -> Mellinger attitude/thrust control and motors
```

`LocalTrackPlanner` uses observed geometry, gate ordering and signed directions.
It checks poles, oriented gate frames/supports and room bounds, and closes
unscheduled gate openings. `PointMassTrajectory` rounds the route and uses
`GateCurveOptimizer` for checked leg replacements. Optional
`joint_planning = true` enables `JointGateOptimizer` before final speed planning.
A map discovery repairs the remaining route from the measured state; a confirmed
passage plus exit clearance advances the route cursor.

Both controllers predict translation with first-order acceleration lag:

```text
p_dot = v
v_dot = a
a_dot = (u - a) / tau

tau = [0.11, 0.11, 0.06] seconds
```

Here `u` is effective world-frame acceleration, excluding gravity. The lag is part
of the prediction dynamics. It approximates the combined quadrotor/inner-loop
response; orientation, angular rates and rotor dynamics are not explicit states
in either current acceleration-based MPC. See the
[tracking MPC reference](state_controller_mpc.md) for discretization, estimation,
command conversion and inherited limits.

## What changes in MPCC++

| Aspect | Regular tracking MPC | Acceleration-based MPCC++ |
| --- | --- | --- |
| Reference timing | Point-mass rollout supplies fixed position/velocity targets for each stage. | The optimizer chooses virtual route progress and progress speed. |
| Position objective | Cartesian error to the supplied stage target. | Along-path lag error and two transverse contour errors. |
| Velocity objective | Error to the supplied velocity target. | Error to tangent times optimized progress speed. |
| Acados states | 9 physical states plus 3 previous-input states. | Same 12 states plus virtual arc progress: 13 total. |
| Stage inputs | 3 effective accelerations and a constraint slack. | Same, plus progress speed: 5 total. |
| Backend | Acados by default; OSQP optional. | Acados only. |
| Default horizon | 10 stages of 60 ms: 0.6 s. | Same. |
| Recovery | Tracking failure returns bounded braking. | Contouring failure tries tracking MPC before braking. |
| Quadrotor interface | Compensated acceleration through Mellinger. | Same. |

MPCC's geometric **lag error** means displacement along the path relative to the
virtual reference point. It is distinct from the **acceleration-response lag** in
the prediction model. The [MPCC++ reference](mpcc.md) explains the progress
objective, spatial speed caps, tunnel and local QP refinements.

## Execution and historical notes

The current `state_controller_main.py` replans synchronously and estimates
acceleration using the configured nominal environment interval. It does not
consume `async_planning`, `tracking_reserve` or observation timestamps, or
extrapolate setpoints across host processing delay. The earlier real-time and
asynchronous descriptions are retained in the
[state controller history](state_controller_history.md); they are not current
runtime instructions. Real-flight timing must be measured independently of the
simulator's fixed-step race time.

The earlier rotor-level MPCC description and benchmark snapshots are retained in
[rigid-body MPCC history](mpcc_rigid_body_history.md).

## Regular tracking controller API

::: lsy_drone_racing.control.state_controller_main.StateController
    options:
      inherited_members: true
