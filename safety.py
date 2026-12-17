"""Limits applied to every command before it is sent. They do not replace the stop button: the table, the arm itself and
the camera on the hand are known, not the objects nor the people around."""

import numpy as np

from body import Body
from kinematics import flange, solve

# limits of the controller of DROID for the FR3 (config/fr3/franka_hardware.yaml), with a margin of 0.1 rad
JOINT_LOW = np.array([-2.65, -1.68, -2.80, -2.95, -2.70, 0.45, -2.90]) + 0.1
JOINT_HIGH = np.array([2.65, 1.68, 2.80, -0.16, 2.70, 4.40, 2.90]) - 0.1


# Speed allowed by the FR3v2: lower close to the end of a joint (franka_description 2.9.0, robots/fr3v2/joint_limits.yaml)
END_LOW = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508])
END_HIGH = np.array([2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508])
OFFSET = np.array([0.652, 0.250, 0.201, 0.350, 0.566, 0.486, 0.460])  # rad/s
DECELERATION = np.array([6.0, 2.585, 3.5, 4.0, 17.0, 5.5, 17.0])  # rad/s2


def robot_speed(room):
    """rad/s, 10 % below the limit of the robot. room: what is left before the end of each joint (rad)"""
    return 0.9 * np.maximum(np.sqrt(2 * DECELERATION * np.maximum(room, 0)) - OFFSET, 0)


class Safety:
    def __init__(self, config, joints, gripper, rate=15):
        self.fingertips, self.height = gripper.fingertips, gripper.lowest
        self.max_jump, self.max_lead = config["max_jump"], config["max_lead"]
        self.max_speed, self.rate = config["max_speed"], rate
        self.lowest = config["table_z"] + config["table_gap"]
        self.max_lift = config["max_lift"]
        self.box = np.array([config[axis] for axis in "xyz"], dtype=float)
        self.body = Body(config["wrist_camera"], config["table_z"])
        self.camera_gap, self.arm_gap = config["camera_gap"], config["arm_gap"]
        self.last = np.array(joints, dtype=float)
        self.target = self.last.copy()
        if not self.inside(self.last):
            raise RuntimeError(f"fingertips outside the box: {self.fingertips(joints).round(3)}")

    def inside(self, joints):
        p = self.fingertips(joints)
        in_box = np.all(p >= self.box[:, 0] - 5e-4) and np.all(p <= self.box[:, 1])
        return bool(in_box and self.height(joints) >= self.lowest - 5e-4)

    def collision(self, joints):
        """what would be too close, or None. Going away from it is always allowed"""
        now, before = self.body.distances(joints), self.body.distances(self.last)
        for name, limit, d, d_before in zip(
            ("camera close to the table", "arm or camera close to the arm"),
            (self.camera_gap, self.arm_gap),
            now,
            before,
        ):
            if d < limit and d < d_before:
                return f"{name}: {100 * d:.0f} cm, limit {100 * limit:.0f}"
        return None

    def lift(self, joints):
        """Joints with the fingertips raised straight up to the lowest height allowed, same x, y and orientation:
        the arm slides along the table."""
        goal = flange(joints)
        goal[2, 3] += self.lowest - self.height(joints)
        return solve(goal, joints)

    def steps(self):
        """largest motion of each joint in one step, down and up (rad)"""
        down = np.minimum(self.max_speed, robot_speed(self.last - END_LOW))
        up = np.minimum(self.max_speed, robot_speed(END_HIGH - self.last))
        return down / self.rate, up / self.rate

    def limit(self, target, measured):
        """(command, refused, changed). refused: why the last command is kept instead, or None.
        changed: why the action was shortened, or None"""
        hold = self.last.copy()
        if not np.all(np.isfinite(target)):
            return hold, "invalid action, or fingertips that the arm cannot reach", None
        # smallest distance to what we sent, to the arm and to the previous action: the arm is always a little late, and
        # an action that was shortened stays far from what we sent
        known = np.array([self.last, measured, self.target])
        jump = np.abs(target - known).min(axis=0)
        if jump.max() > self.max_jump:
            text = "jump of {:.0f} deg on joint {}, limit {:.0f}"
            return hold, text.format(*self.worst(jump), np.degrees(self.max_jump)), None

        changed = None
        down, up = self.steps()
        command = np.clip(target, self.last - down, self.last + up)
        if not np.allclose(command, target):
            changed = "speed"
        for low, high, name in (
            (measured - self.max_lead, measured + self.max_lead, "the arm is late"),
            (JOINT_LOW, JOINT_HIGH, "end of a joint"),
        ):
            clipped = np.clip(command, low, high)
            if not np.allclose(clipped, command):
                command, changed = clipped, name

        if self.height(command) < self.lowest:
            lifted = self.lift(command)
            if not np.abs(lifted - command).max() <= self.max_lift:
                return hold, "too low, and the arm cannot be lifted above the table", None
            command = np.clip(lifted, self.last - down, self.last + up)
            command, changed = np.clip(command, JOINT_LOW, JOINT_HIGH), "lifted above the table"
        if not self.inside(command):
            x, y, z = 100 * self.fingertips(command)
            return hold, f"fingertips out of the box: x {x:.0f}, y {y:.0f}, z {z:.0f} cm", None
        close = self.collision(command)
        if close:
            return hold, close, None
        self.last, self.target = command, np.array(target)
        return command.copy(), None, changed

    @staticmethod
    def worst(angles):
        return np.degrees(angles.max()), int(angles.argmax()) + 1


class Follow:
    """Is the arm still following? After a contact the robot can stop by itself (reflex), and the DROID software then
    recovers without asking: without this check the arm would push again."""

    def __init__(self, steps=22, delay=10):
        # 1.5 s to judge, of which 0.7 s for the arm to answer: it starts again slowly after each pause for the policy
        self.steps, self.delay = steps, delay
        self.measured, self.commands = [], []

    def stopped(self, measured, command):
        """the arm was still, although the commands moved, or stayed far ahead of it"""
        self.measured = [*self.measured, measured][-self.steps :]
        self.commands = [*self.commands, command][-self.steps :]
        if len(self.commands) < self.steps or np.ptp(self.measured, axis=0).max() > 0.01:
            return False
        # only the commands that the arm had the time to follow
        moved = np.ptp(self.commands[: -self.delay], axis=0).max()
        ahead = np.abs(np.subtract(self.commands, self.measured)).max(axis=1).min()
        return moved > 0.05 or ahead > 0.1
