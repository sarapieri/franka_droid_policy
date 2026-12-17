"""Policies. Each one has query(images, joints, gripper, task) -> actions (N, 8).

images: external and wrist, RGB uint8 of image_size (None: not resized), joints in rad as in DROID,
gripper 0 = open, 1 = closed. Actions at 15 Hz, 7 joints and the gripper. The joints are:
- absolute positions (velocity = False)
- or the motion of one step, from where the arm is at that time (velocity = True)

To add a policy: a class here, a line in POLICIES and its settings in config.yaml.
"""

import socket

import numpy as np


class MolmoAct2:
    """MolmoAct2-DROID (allenai/molmoact2), served by its examples/droid/host_server_droid.py, unmodified.
    Same inputs as in the paper (arXiv 2605.02881): one external camera, then the wrist"""

    image_size = (320, 180)
    velocity = False

    def __init__(self, server):
        import json_numpy
        import requests

        self.json, self.http, self.server = json_numpy, requests, server
        try:
            self.http.get(server, timeout=5).raise_for_status()
        except requests.RequestException as e:
            raise SystemExit(f"no policy server at {server}: start it first (README, step 1)\n{e}")

    def query(self, images, joints, gripper, task):
        request = {
            "external_cam": images["external"],
            "wrist_cam": images["wrist"],
            "instruction": task,
            "state": np.append(joints, gripper).astype(np.float32),
        }
        reply = self.http.post(
            self.server,
            data=self.json.dumps(request),
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        reply.raise_for_status()
        return np.asarray(self.json.loads(reply.text)["actions"], dtype=float)


class OpenPi:
    """pi0.5, pi0 and pi0-FAST trained on DROID (Physical-Intelligence/openpi), served by its scripts/serve_policy.py.
    Same inputs and actions as its examples/droid/main.py"""

    image_size = None
    velocity = True
    max_delta = 0.2  # rad, motion of one step for an action of 1 (robot_ik_solver.py of DROID)

    def __init__(self, server):
        from openpi_client import image_tools, websocket_client_policy

        host, _, port = server.rpartition(":")
        try:
            # the client of openpi waits forever when there is no server
            socket.create_connection((host, int(port)), timeout=5).close()
        except OSError as e:
            raise SystemExit(f"no policy server at {server}: start it first (README, step 1)\n{e}")
        self.resize = image_tools.resize_with_pad
        self.client = websocket_client_policy.WebsocketClientPolicy(host, int(port))

    def query(self, images, joints, gripper, task):
        request = {
            "observation/exterior_image_1_left": self.resize(images["external"], 224, 224),
            "observation/wrist_image_left": self.resize(images["wrist"], 224, 224),
            "observation/joint_position": np.array(joints),
            "observation/gripper_position": np.array([gripper]),
            "prompt": task,
        }
        actions = np.array(self.client.infer(request)["actions"], dtype=float)
        actions[:, :7] = self.max_delta * np.clip(actions[:, :7], -1, 1)
        return actions


class SmallMotion:
    """No model: turns the base by 5 deg and back. First motion test of the robot, without any server."""

    image_size = (320, 180)
    velocity = False

    def __init__(self, server=None):
        self.start, self.t = None, 0

    def query(self, images, joints, gripper, task):
        if self.start is None:
            self.start = np.array(joints, dtype=float)
        steps = self.t + np.arange(1, 16)
        self.t += 15
        actions = np.tile(np.append(self.start, gripper), (15, 1))
        actions[:, 0] += np.radians(5) * np.sin(2 * np.pi * steps / 90)
        return actions


# the model of openpi is chosen when its server is started
POLICIES = {
    "molmoact2": MolmoAct2,
    "pi05_droid": OpenPi,
    "pi0_droid": OpenPi,
    "pi0_fast_droid": OpenPi,
    "small_motion": SmallMotion,
}
