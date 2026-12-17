"""Shape of the arm, the hand and the wrist camera: distance to the table, and of the arm to itself.

Arm: the safety shapes of Franka (franka_description 2.9.0, robots/common/franka_arm.xacro and franka_hand.xacro), capsules
3 cm larger than the arm. The robot stops by itself when two of them touch.
"""

import numpy as np

from kinematics import flange, links, tool

MARGIN = 0.03  # m, already in the radius
# link, middle (m), axis, length (m), radius (m)
ARM = [
    (0, (-0.075, 0, 0.06), 0, 0.03, 0.09),
    (1, (0, 0, -0.1915), 2, 0.283, 0.09),
    (2, (0, 0, 0), 2, 0.12, 0.09),
    (3, (0, 0, -0.145), 2, 0.15, 0.09),
    (4, (0, 0, 0), 2, 0.12, 0.09),
    (5, (0, 0, -0.26), 2, 0.10, 0.09),
    (5, (0, 0.08, -0.13), 2, 0.14, 0.055),
    (6, (0, 0, -0.03), 2, 0.08, 0.08),
    (7, (0, 0, 0.01), 2, 0.14, 0.07),
    (7, (0.06, 0, 0.082), 0, 0.01, 0.06),
]
HAND = [((0, 0, 0.04), 1, 0.10, 0.07), ((0, 0, 0.10), 1, 0.10, 0.05)]  # in the frame of the hand
HAND_YAW = -45  # deg, hand on the flange


def points(middle, axis, length, n=7):
    p = np.tile(np.array(middle, dtype=float), (n, 1))
    p[:, axis] += np.linspace(-length / 2, length / 2, n)
    return p


def pose(x, y, z, roll, pitch, yaw):
    """4x4 from a position (m) and angles (rad)"""
    (cr, cp, cy), (sr, sp, sy) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rz @ Ry @ Rx, (x, y, z)
    return T


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


class Body:
    def __init__(self, config, table_z):
        """config: camera of config.yaml, pose of its color lens on the flange and size of the box around it, or None"""
        self.table_z = table_z
        self.arm = [(link, points(p, axis, n), r) for link, p, axis, n, r in ARM]
        self.hand = [(points(p, axis, n), r) for p, axis, n, r in HAND]
        self.box = np.zeros((0, 3))
        if config:
            size, middle = np.array(config["box"]), np.array(config["box_center"])
            grid = np.stack(np.meshgrid(*[np.linspace(-0.5, 0.5, n) for n in (7, 3, 3)]), -1)
            self.box = apply(pose(*config["pose"]), grid.reshape(-1, 3) * size + middle)

    def distances(self, joints):
        """(camera to the table, smallest of: shapes of the arm between them, camera to the arm), in m"""
        frames, end = links(joints), flange(joints)
        shapes = [(link, apply(frames[link], p), r) for link, p, r in self.arm]
        shapes += [(8, apply(end @ tool(0, HAND_YAW), p), r) for p, r in self.hand]

        itself = [
            np.linalg.norm(p[:, None] - q[None], axis=2).min() - r - s
            for link, p, r in shapes
            for other, q, s in shapes
            if link - other >= 3
        ]
        if not len(self.box):
            return np.inf, min(itself)
        box = apply(end, self.box)
        # the holder is next to the last link: only the others are checked, without the margin
        camera = [
            np.linalg.norm(box[:, None] - p[None], axis=2).min() - r + MARGIN
            for link, p, r in shapes
            if link <= 6
        ]
        return box[:, 2].min() - self.table_z, min(min(itself), min(camera))
