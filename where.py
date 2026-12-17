#!/usr/bin/env python3
"""Where are the fingertips? Checks the length and the direction of the gripper in config.yaml. Does not move the arm.

1. DROID stopped. In Franka Desk (programming mode), close the fingers and guide the arm by hand until they point down on
   the mark at the center of the table, a sheet of paper above it. Roughly vertical is enough, the angle is measured.
2. Desk back to execution mode with FCI, then: python where.py
   It starts the controller of DROID, which holds the arm. The fingers open and close once at the start, the arm does
   not move. Stop button in hand.
3. Again with the hand turned on the same mark, by any large angle: the errors must stay the same.

Another mark: python where.py x y, measured from the axis of the first joint, x forward, y left (m).
"""

import sys

import numpy as np
import yaml

from kinematics import GripperChange, flange
from robot import ROBOTS
from run_policy import HERE


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    change = GripperChange(config["gripper"])
    joints = ROBOTS["droid"](config).measure()
    T = flange(joints) @ change.ours
    tips, fingers, down = T[:3, 3], T[:3, 1], T[:3, 2]

    print(f"fingertips: x {tips[0]:.3f}  y {tips[1]:.3f}  z {tips[2]:.3f}")
    angle = np.degrees(np.arctan2(fingers[1], fingers[0])) % 180
    print(f"the fingers open along {angle:.0f} deg (0 = forward, 90 = left-right)")
    tilt = np.degrees(np.arccos(np.clip(-down[2], -1, 1)))
    print(f"the gripper is {tilt:.1f} deg from the vertical")

    xy = [float(v) for v in sys.argv[1:3]] or config["safety"]["table_center"]
    dx, dy, dz = 1000 * (tips - np.array([*xy, config["safety"]["table_z"]]))
    print(f"error from the mark {xy}: x {dx:+.0f} mm, y {dy:+.0f} mm, z {dz:+.0f} mm")
    length = config["gripper"]["ours"]["length"] + dz / 1000
    print(f"z comes from the length of the gripper: {length:.3f} would give 0")


if __name__ == "__main__":
    main()
