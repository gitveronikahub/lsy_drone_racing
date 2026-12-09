# lsy_drone_racing.control

The current state-interface controllers share a checked spatial route planner and
a translational acceleration-lag model:

- [Pipeline overview and comparison](state_controller.md): controller selection,
  shared planning and the quadrotor interface.
- [Regular tracking MPC](state_controller_mpc.md): `state_controller_main.py`
  tracks position/velocity references supplied by a point-mass rollout.
- [Acceleration-based MPCC++](mpcc.md): `mpcc++.py` also optimizes virtual route
  progress; it is selected by the level-2 and level-3 configurations.

`state_controller.py` remains the original fixed-spline tutorial. The separate
`mpcc.py` module contains the experimental rigid-body/rotor-level formulation.

::: lsy_drone_racing.control
    options:
      members: false
