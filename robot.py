"""The robot: DROID software, or a fake one to test without the robot. Runs in the Python environment of DROID."""

import numpy as np

from cameras import Cameras

CAMERAS = ("external", "wrist")

# start pose of DROID
START = np.array([0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0])


class DroidRobot:
    def __init__(self, config):
        from droid import robot_env
        from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper

        self.cameras = config["cameras"]
        # cameras first: opening them when the robot is connected delays its commands, and it stops
        cameras = MultiCameraWrapper()
        for name in CAMERAS:
            if self.cameras[name] not in cameras.camera_dict:
                found = sorted(cameras.camera_dict)
                raise SystemExit(f"{name} camera {self.cameras[name]} not connected, found {found}")
        self.reuse_controller(robot_env)
        # do_reset=False: creating the environment must not move the arm
        self.env = robot_env.RobotEnv(
            action_space="joint_position",
            gripper_action_space="position",
            do_reset=False,
            camera_reader=cameras,
        )
        self.video = Cameras(lambda: self.env.read_cameras()[0]["image"])

    @staticmethod
    def reuse_controller(robot_env):
        """DROID starts its controller for every program. When it is already running, its server then crashes and takes one
        minute to come back: in this case, only connect to it."""
        interface = robot_env.ServerInterface
        try:
            interface(ip_address=robot_env.nuc_ip, launch=False).get_joint_positions()
        except Exception:
            return  # not running: DROID starts it
        robot_env.ServerInterface = lambda ip_address: interface(
            ip_address=ip_address, launch=False
        )

    def look(self):
        """{camera: RGB}, the next images of the cameras"""
        images = self.video.next()
        return {c: self.find(images, self.cameras[c]) for c in CAMERAS}

    def record(self, folder):
        """video of every camera of DROID, in this folder"""
        self.video.record(folder)

    def stop_recording(self):
        self.video.stop()

    def state(self):
        """(joints, gripper)"""
        state = self.env.get_state()[0]
        return np.array(state["joint_positions"]), state["gripper_position"]

    def measure(self):
        return self.state()[0]

    def find(self, images, serial):
        # a ZED has two images, <serial>_left and <serial>_right
        names = sorted(name for name in images if serial in name)
        if not names:
            raise RuntimeError(f"no camera {serial}, DROID has {sorted(images)}")
        image = np.asarray(images[names[0]])[..., :3]
        return image[..., ::-1] if self.cameras["color_order"] == "bgr" else image

    def send(self, joints):
        self.env._robot.update_joints(joints, velocity=False, blocking=False)

    def send_gripper(self, closed):
        self.env._robot.update_gripper(float(closed), velocity=False, blocking=False)


class FakeRobot:
    """Follows the commands exactly, with random images."""

    def __init__(self, config):
        self.joints, self.gripper = START.copy(), 0.0
        self.sent = []

    def record(self, folder):
        pass

    def stop_recording(self):
        pass

    def look(self):
        images = np.random.randint(0, 255, (2, 720, 1280, 3), dtype=np.uint8)
        return dict(zip(CAMERAS, images))

    def state(self):
        return self.joints.copy(), self.gripper

    def measure(self):
        return self.joints.copy()

    def send(self, joints):
        self.joints = np.array(joints, dtype=float)
        self.sent.append(self.joints)

    def send_gripper(self, closed):
        self.gripper = float(closed)


ROBOTS = {"droid": DroidRobot, "fake": FakeRobot}
