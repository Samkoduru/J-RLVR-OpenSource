#!/usr/bin/env python
"""Authoring-time-only script: computes a real MuJoCo-simulated pendulum
period, to be pasted by hand into `examples/data/physics_problems.jsonl`'s
`pendulum_period_mujoco_check` problem's `test_code`.

NOT imported by the `j_rlvr` package, NOT run by `r_verify`/`sandbox.py`, and
NOT a runtime dependency of the project -- requires `pip install mujoco`
only to regenerate this one reference value. See ARCHITECTURE.md's physics
domain section for why the simulation happens once, offline, rather than
inside the sandboxed verifier.

Usage:
    pip install mujoco
    python scripts/compute_pendulum_reference.py
"""

from __future__ import annotations

import mujoco

PENDULUM_LENGTH_M = 1.0
GRAVITY = 9.8
INITIAL_ANGLE_RAD = 0.2  # small-angle release, ~11.5 degrees
TIMESTEP = 0.0005
SIM_DURATION_S = 5.0

MJCF = f"""
<mujoco>
  <option gravity="0 0 -{GRAVITY}" timestep="{TIMESTEP}"/>
  <worldbody>
    <body name="pole" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0" pos="0 0 0" damping="0"/>
      <!-- Visual/collision rod is given negligible mass; the explicit
           <inertial> below concentrates all mass at the tip, approximating a
           true "simple" (point-mass) pendulum, matching the small-angle
           formula T = 2*pi*sqrt(length/g) the physics_problems.jsonl problem
           asks for -- a uniform-mass rod (physical pendulum) would give a
           meaningfully different period. -->
      <geom type="capsule" fromto="0 0 0 0 0 -{PENDULUM_LENGTH_M}" size="0.01" mass="1e-6"/>
      <inertial pos="0 0 -{PENDULUM_LENGTH_M}" mass="0.1" diaginertia="1e-8 1e-8 1e-8"/>
    </body>
  </worldbody>
</mujoco>
"""


def measure_period() -> float:
    """Releases the pendulum from rest at `INITIAL_ANGLE_RAD` and measures the
    time between consecutive same-direction (positive-to-negative) zero
    crossings of the joint angle -- one full period.
    """
    model = mujoco.MjModel.from_xml_string(MJCF)
    data = mujoco.MjData(model)
    data.qpos[0] = INITIAL_ANGLE_RAD
    mujoco.mj_forward(model, data)

    n_steps = int(SIM_DURATION_S / TIMESTEP)
    angles = []
    times = []
    for step in range(n_steps):
        mujoco.mj_step(model, data)
        angles.append(data.qpos[0])
        times.append((step + 1) * TIMESTEP)

    crossings = []
    for i in range(1, len(angles)):
        if angles[i - 1] > 0 and angles[i] <= 0:
            # linear interpolation between samples for a sub-step-accurate crossing time
            frac = angles[i - 1] / (angles[i - 1] - angles[i])
            crossings.append(times[i - 1] + frac * TIMESTEP)

    if len(crossings) < 2:
        raise RuntimeError("Not enough zero crossings recorded; increase SIM_DURATION_S.")

    return crossings[1] - crossings[0]


if __name__ == "__main__":
    period = measure_period()
    print(f"Measured period: {period:.6f} s")
    print(
        f"Small-angle analytic approximation (2*pi*sqrt(L/g)): "
        f"{2 * 3.141592653589793 * (PENDULUM_LENGTH_M / GRAVITY) ** 0.5:.6f} s"
    )
