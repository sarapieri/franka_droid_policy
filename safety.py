"""Limits applied to every command before it is sent. They do not replace the stop button:
only the fingertips are checked, not the elbow, the camera on the hand or the objects around."""

import numpy as np

from kinematics import flange, solve

# limits of the DROID software for the FR3 (config/fr3/franka_panda.yaml), with a margin of 0.1 rad
JOINT_LOW = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159]) + 0.1
JOINT_HIGH = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159]) - 0.1


class Safety:
    def __init__(self, config, joints, gripper, rate=15):
        self.fingertips = gripper.fingertips
        self.max_jump, self.max_lead = config["max_jump"], config["max_lead"]
        self.max_step = config["max_speed"] / rate
        self.lowest = config["table_z"] + config["table_gap"]
        self.max_lift = config["max_lift"]
        self.box = np.array([config[axis] for axis in "xyz"], dtype=float)
        self.last = np.array(joints, dtype=float)
        if not self.inside(self.last):
            raise RuntimeError(f"fingertips outside the box: {self.fingertips(joints).round(3)}")

    def inside(self, joints):
        p = self.fingertips(joints)
        low = np.array([self.box[0, 0], self.box[1, 0], max(self.box[2, 0], self.lowest)])
        return bool(np.all(p >= low - 5e-4) and np.all(p <= self.box[:, 1]))

    def lift(self, joints):
        """Joints with the fingertips raised straight up to the lowest height allowed, same x, y and orientation:
        the arm slides along the table."""
        goal = flange(joints)
        goal[2, 3] += self.lowest - self.fingertips(joints)[2]
        return solve(goal, joints)

    def limit(self, target, measured):
        """(command, refused, changed). refused: why the last command is kept instead, or None.
        changed: why the action was shortened, or None"""
        hold = self.last.copy()
        if not np.all(np.isfinite(target)):
            return hold, "invalid action, or fingertips that the arm cannot reach", None
        jump = np.abs(target - self.last)
        if jump.max() > self.max_jump:
            text = "jump of {:.0f} deg on joint {}, limit {:.0f}"
            return hold, text.format(*self.worst(jump), np.degrees(self.max_jump)), None

        changed = None
        command = np.clip(target, self.last - self.max_step, self.last + self.max_step)
        if not np.allclose(command, target):
            changed = "speed"
        for low, high, name in (
            (measured - self.max_lead, measured + self.max_lead, "the arm is late"),
            (JOINT_LOW, JOINT_HIGH, "end of a joint"),
        ):
            clipped = np.clip(command, low, high)
            if not np.allclose(clipped, command):
                command, changed = clipped, name

        if self.fingertips(command)[2] < self.lowest:
            lifted = self.lift(command)
            if not np.abs(lifted - command).max() <= self.max_lift:
                return hold, "too low, and the arm cannot be lifted above the table", None
            command = np.clip(lifted, self.last - self.max_step, self.last + self.max_step)
            command, changed = np.clip(command, JOINT_LOW, JOINT_HIGH), "lifted above the table"
        if not self.inside(command):
            x, y, z = 100 * self.fingertips(command)
            return hold, f"fingertips out of the box: x {x:.0f}, y {y:.0f}, z {z:.0f} cm", None
        self.last = command
        return command.copy(), None, changed

    @staticmethod
    def worst(angles):
        return np.degrees(angles.max()), int(angles.argmax()) + 1


class Follow:
    """Is the arm still following? After a contact the robot can stop by itself (reflex), and the DROID software then
    recovers without asking: without this check the arm would push again."""

    def __init__(self, steps=10, asked=0.05, still=0.01):  # 0.7 s, rad, rad
        self.steps, self.asked, self.still = steps, asked, still
        self.measured, self.commands = [], []

    def stopped(self, measured, command):
        """the commands moved, or stayed ahead of the arm, and the arm did not move"""
        self.measured = [*self.measured, measured][-self.steps :]
        self.commands = [*self.commands, command][-self.steps :]
        if len(self.commands) < self.steps:
            return False
        ahead = np.abs(np.subtract(self.commands, self.measured)).max(axis=1).min()
        asked = max(np.ptp(self.commands, axis=0).max(), ahead)
        return asked > self.asked and np.ptp(self.measured, axis=0).max() < self.still
