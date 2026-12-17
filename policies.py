"""Policies. Each one has query(images, joints, gripper, task) -> actions (N, 8).

images: external and wrist, RGB uint8, joints in rad as in DROID, gripper 0 = open, 1 = closed.
Actions are absolute: 7 joints and the gripper, at 15 Hz.
"""

import numpy as np


class MolmoAct2:
    """MolmoAct2-DROID (allenai/molmoact2), served by its examples/droid/host_server_droid.py, unmodified.
    Same inputs as in the paper (arXiv 2605.02881): one external camera, then the wrist"""

    image_size = (320, 180)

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


class SmallMotion:
    """No model: turns the base by 5 deg and back. First motion test of the robot, without any server."""

    image_size = (320, 180)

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


POLICIES = {"molmoact2": MolmoAct2, "small_motion": SmallMotion}
