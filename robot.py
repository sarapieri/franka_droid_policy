"""The robot: DROID software, or a fake one to test without the robot. Runs in the Python 3.7 environment of DROID."""

import numpy as np

CAMERAS = ("external", "wrist")

# start pose of DROID
START = np.array([0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0])


class DroidRobot:
    def __init__(self, config):
        from droid.robot_env import RobotEnv

        self.cameras = config["cameras"]
        # do_reset=False: creating the environment must not move the arm
        self.env = RobotEnv(
            action_space="joint_position",
            gripper_action_space="position",
            do_reset=False,
        )

    def read(self):
        """(images, joints, gripper), images: {camera: RGB}"""
        obs = self.env.get_observation()
        images = {c: self.find(obs["image"], self.cameras[c]) for c in CAMERAS}
        state = obs["robot_state"]
        return images, np.array(state["joint_positions"]), state["gripper_position"]

    def measure(self):
        """joints only, without waiting for the cameras"""
        return np.array(self.env.get_state()[0]["joint_positions"])

    def find(self, images, serial):
        # a ZED has two images, <serial>_left and <serial>_right
        names = sorted(name for name in images if serial in name)
        if not names:
            raise RuntimeError(f"no camera {serial}, DROID has {sorted(images)}")
        image = np.asarray(images[names[0]])[..., :3]
        return image[..., ::-1] if self.cameras["color_order"] == "bgr" else image

    def go_to(self, joints):
        """slow motion of DROID, returns when it is finished"""
        self.env._robot.update_joints(joints, velocity=False, blocking=True)

    def send(self, joints):
        self.env._robot.update_joints(joints, velocity=False, blocking=False)

    def send_gripper(self, closed):
        self.env._robot.update_gripper(float(closed), velocity=False, blocking=False)


class FakeRobot:
    """Follows the commands exactly, with random images."""

    def __init__(self, config):
        self.joints, self.gripper = START.copy(), 0.0
        self.sent = []

    def read(self):
        images = np.random.randint(0, 255, (2, 720, 1280, 3), dtype=np.uint8)
        return dict(zip(CAMERAS, images)), self.joints.copy(), self.gripper

    def measure(self):
        return self.joints.copy()

    def go_to(self, joints):
        self.send(joints)

    def send(self, joints):
        self.joints = np.array(joints, dtype=float)
        self.sent.append(self.joints)

    def send_gripper(self, closed):
        self.gripper = float(closed)


ROBOTS = {"droid": DroidRobot, "fake": FakeRobot}
