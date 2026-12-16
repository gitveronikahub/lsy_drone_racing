# Hardware controller evaluation and tuning

`tests/deploy/test_controllers_hardware.py` is an interactive flight test script. Pytest
collection does not connect to hardware. Start mocap and the estimator as described in
[Deployment](deployment.md), then run from the repository root:

```bash
pixi shell -e deploy
python tests/deploy/test_controllers_hardware.py --config level2.toml \
  --controllers mpcc++.py state_controller_main.py mpcc.py --trials 6
```

This prints the plan. Add `--fly` to enable hardware flights. Omitting `--controllers`
selects the controller from the configuration. The runner supports these five single-drone
controllers and selects their matching control interface:

| Controller | Interface | Tuned quantities |
| --- | --- | --- |
| `mpcc++.py` | State | Planner speed caps and MPCC progress speed |
| `mpcc.py` | State | Planner caps, MPCC speed limit, terminal speed and unseen gate speed |
| `state_controller_main.py` | State | Maximum, gate, unseen gate and capture speed |
| `state_controller.py` | State | Spline duration |
| `attitude_controller.py` | Attitude | Spline duration, including reference velocity |

The spline examples use fixed waypoints, so choose a matching physical track. This runner
does not adapt those waypoints to a new layout. Set `--timeout` long enough for a slower
reference: the example's duration is `22.5 / speed_scale` seconds.

## Manual resets

Before **every** flight, inspect the drone, props and battery, place it upright at the
configured start, clear the track, and type `READY`. The runner checks the measured 3D
start position, upright attitude and near-zero velocity for one second before reset arms
the drone. It checks again after reset. For `level3.toml`, the runner skips the nominal
start-position comparison in both its own checks and the environment reset, since the
configured origin is a placeholder. Bounds, attitude, stillness and track checks remain
enabled. Takeoff height is measured relative to the actual position returned by reset.
An invalid start keeps the radio disarmed and asks for manual readjustment. `q` exits.

Failed flights stop and disconnect without commanding an automatic return flight. After a
crash, manually retrieve and inspect the drone and reposition it at the start; the script
will wait indefinitely for your next confirmation. A successful flight uses the deployment
environment's normal return and landing. Once disconnected, answer whether the flight was
collision-free and the hardware behaved normally. Only `y` counts as a clean completion.
This covers collisions that the environment does not detect. Ctrl-C stops the current
flight and exits; completed trial records remain saved.

## If the drone does not take off

Lift-off must be observed in mocap: by default, the drone must rise more than 0.15 m
above its configured starting height within 8 seconds of the first control update.
Controller initialization is excluded from that timeout. `--takeoff-height` and
`--takeoff-timeout` adjust the detection threshold and waiting time; they do not increase
thrust or command a separate takeoff manoeuvre.

If lift-off is not confirmed, the runner stops and disconnects, saves diagnostics and
ends the entire session with an error before changing speed or trying another controller. A frozen
pose or another fault can stop the attempt before the takeoff timeout. Even if the
solver reports success, the flight is not accepted without observed lift-off. Diagnose
the startup problem before launching a new session.

The report includes the maximum measured height gain, whether/when takeoff was detected,
the failure stage (`setup`, `takeoff`, `race` or `cleanup`) and `takeoff_diagnostics` for
attempts with no confirmed lift-off. Diagnostics include the last transmitted action,
vertical position/velocity/acceleration command ranges (or collective thrust for attitude
control), and the last solver status. The `.npz` samples also record solver status per
transmitted action. These are commands and optimizer diagnostics; they do not verify
firmware arming or measure actual motor thrust.

Check battery, props, radio/arming state, mocap and the full-state command response.
MPCC++ sends measured position/velocity plus acceleration feedforward, so an unchanged
position setpoint alone does not establish that it requested no upward motion; inspect
the acceleration command too. The evaluator does not automatically boost thrust or
switch to a different takeoff controller after a failed attempt.

## Automatic adjustment

The search starts at 50% of nominal speed, within a default 25–100% range. Two consecutive
clean track completions validate that speed. The next candidate increases by 0.1. For
flights that achieved takeoff, a failure before any speed has been validated decreases
the candidate by 0.1; failure at the minimum ends evaluation for that controller. A failure
after a validated speed ends its search and retains the highest validated speed. A finite
`--trials` budget limits flights per controller.
Setup errors, controller exceptions and cleanup failures stop the whole session.
Attempts without confirmed takeoff also stop the session and never update the speed search.

Use `--initial-speed`, `--min-speed`, `--max-speed`, `--speed-step` and `--repeats` to change
the search. No candidate exceeds nominal speed. The search adjusts speed between flights;
controller gains, dynamics parameters and collision clearances remain fixed. A validated
setting means it passed the configured number of trials, not that it is optimal or proven
safe. Battery, track layout and other conditions affect comparisons between controllers.

The added `controller.speed_scale` setting defaults to `1.0`, preserving existing behavior.
For MPCC, the exported configuration also contains scaled MPCC limits because its internal
speed bounds are independent of the shared planner caps. Scaling uses the original config
each time, so candidate changes never compound previous adjustments.

## Reports and reuse

Each session creates a new directory under `data/hardware/` (UTC timestamp), or `--output`.
Existing output directories are rejected. It contains:

- `base.toml`: original configuration snapshot.
- `report.json`: checkpointed per-flight status, automatic and operator-confirmed success,
  gate progress/times, wall-clock flight time, controller initialization time, compute
  latency p99, deadline misses and available solver/fallback counters. Per-controller
  summaries include success rate, mean successful flight time, takeoff-failure count and
  validated speed. Trials record takeoff detection, height gain and startup diagnostics.
- `<controller>-<trial>.npz`: sampled elapsed times, positions, quaternions, velocities,
  actions, compute times and solver statuses. Load with `numpy.load(path)`.
- `<controller>-validated.toml`: full deployable config for the highest validated speed.
  No such file is produced if no candidate passed repeated clean flights.

For example, reuse an accepted configuration with the existing deployment script:

```bash
python scripts/deploy.py --config /absolute/path/to/mpcc++-validated.toml
```

Flight time excludes initialization, return and manual recovery. A deadline miss means
`compute_control` exceeded `1 / env.freq`; ROS, radio and callback overhead are not included.
Aggregate flight times mix candidate speeds; inspect per-flight `speed_scale` when comparing
controllers. An unconfirmed operator verdict never contributes a success or tuning acceptance.

## Stop conditions and limits

The runner stops trials on nonfinite state/actions, invalid quaternions, out-of-bounds state
or state position setpoints, excessive tilt, ground contact after takeoff, connection loss,
ROS shutdown, takeoff timeout, no gate progress, frozen pose, excessive compute time or the
overall flight timeout. Defaults are 70° tilt, 8 s for takeoff, 15 s without gate progress,
1 s with an exactly unchanged pose, 250 ms maximum compute time and 60 s per flight.

Crash detection is heuristic. The environment exposes no mocap message timestamp, so frozen
pose detection cannot guarantee data freshness; a completely stationary drone can also
trigger it. `Crazyflie.is_connected` reflects the wrapper's link state. Checks run in the
flight loop and cannot interrupt a blocked solver or radio call. Keep an operator and the
normal hardware emergency-stop procedure available throughout actual flight testing.

Run the hardware-free regression suite with:

```bash
python tests/unit/test_hardware_evaluation.py
```
