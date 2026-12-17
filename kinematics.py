"""Franka kinematics, and the correction between the gripper of the training and ours."""

import numpy as np

# (x, y, z, rotation around x) before each joint
FRAMES = [
    (0, 0, 0.333, 0),
    (0, 0, 0, -np.pi / 2),
    (0, -0.316, 0, np.pi / 2),
    (0.0825, 0, 0, np.pi / 2),
    (-0.0825, 0.384, 0, -np.pi / 2),
    (0, 0, 0, np.pi / 2),
    (0.088, 0, 0, np.pi / 2),
]
FLANGE = 0.107  # m, from joint 7 along its axis
OPEN = 0.04  # m, from the middle to each finger when the hand is open
FAR = 0.6  # rad, a solution further than this is another posture of the arm: refused


def tool(length, yaw_deg):
    """4x4 pose of the fingertips on the flange: z along the fingers, y from one finger to the other"""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, length], [0, 0, 0, 1]])


def links(joints):
    """4x4 poses of link0 to link7 in the robot base"""
    T = [np.eye(4)]
    for (x, y, z, roll), q in zip(FRAMES, joints):
        cr, sr, cq, sq = np.cos(roll), np.sin(roll), np.cos(q), np.sin(q)
        A = np.array([[1, 0, 0, x], [0, cr, -sr, y], [0, sr, cr, z], [0, 0, 0, 1]])
        B = np.array([[cq, -sq, 0, 0], [sq, cq, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        T.append(T[-1] @ A @ B)
    return T


def flange(joints):
    """4x4 pose of the flange (link8) in the robot base"""
    T = links(joints)[-1].copy()
    T[:3, 3] += FLANGE * T[:3, 2]
    return T


def pose_error(T, goal):
    """(position, small rotation) from T to goal"""
    R = goal[:3, :3] @ T[:3, :3].T
    turn = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.append(goal[:3, 3] - T[:3, 3], turn)


def solve(goal, joints):
    """joints that put the flange at the goal, close to the given ones. NaN when there are none"""
    start = np.array(joints, dtype=float)
    q = start.copy()
    for _ in range(30):
        T = flange(q)
        error = pose_error(T, goal)
        if np.abs(error).max() < 1e-5:
            return q if np.abs(q - start).max() < FAR else np.full(7, np.nan)
        moved = [flange(q + d) for d in 1e-5 * np.eye(7)]
        J = np.array([pose_error(T, M) for M in moved]).T / 1e-5
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), error)
        q = q + dq * min(1, 0.2 / np.abs(dq).max())
    return np.full(7, np.nan)


class GripperChange:
    """The policy believes it has the gripper of the training. Its joints are converted so that OUR fingertips are where
    the ones of the training gripper would be, in position and orientation (tip-pose retargeting, as in Cloak,
    arXiv 2606.22836)."""

    def __init__(self, config):
        ours, trained = config["ours"], config["trained"]
        self.ours = tool(ours["length"], ours["yaw_deg"])
        # flange of the robot of the policy, seen from our flange
        self.shift = self.ours @ np.linalg.inv(tool(trained["length"], trained["yaw_deg"]))
        self.turn = np.zeros(7)
        self.turn[6] = np.radians(trained["yaw_deg"] - ours["yaw_deg"])

    def to_policy(self, joints):
        return solve(flange(joints) @ self.shift, joints - self.turn)

    def to_robot(self, joints, start=None):
        """start: joints of our robot close to the solution. Among the postures with the same fingertips, the closest
        to it is chosen"""
        start = joints + self.turn if start is None else start
        return solve(flange(joints) @ np.linalg.inv(self.shift), start)

    def fingertips(self, joints):
        """position of our fingertips in the robot base (m)"""
        return (flange(joints) @ self.ours)[:3, 3]

    def lowest(self, joints):
        """height of the lowest finger, hand open (m)"""
        T = flange(joints) @ self.ours
        return T[2, 3] - OPEN * abs(T[2, 1])
