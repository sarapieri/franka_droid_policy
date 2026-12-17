"""Tests with the fake robot, without any model: pytest"""

import numpy as np
import pytest
import yaml

import run_policy
from kinematics import GripperChange, flange, solve, tool
from policies import POLICIES, SmallMotion
from robot import START, FakeRobot

CONFIG = yaml.safe_load((run_policy.HERE / "config.yaml").read_text())
CONFIG["actions_per_query"] = 15
OURS = CONFIG["gripper"]["ours"]
SAME = {"continuous": False, "ours": OURS, "trained": OURS}  # no correction


class Goal:
    """policy that moves towards fixed joints, and remembers what it received"""

    image_size = (320, 180)
    velocity = False

    def __init__(self, goal, gripper=0.0, step=0.05):
        self.goal, self.gripper, self.step, self.received = goal, gripper, step, []

    def query(self, images, joints, gripper, task):
        self.received.append((images, joints.copy()))
        path = [joints + np.clip(self.goal - joints, -k, k) for k in self.step * np.arange(1, 16)]
        return np.array([np.append(q, self.gripper) for q in path])


class NoLog:
    queries = 0

    def query(self, *args):
        pass

    def step(self, **values):
        pass


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(run_policy.time, "sleep", lambda s: None)


def run(policy, move=True, gripper=SAME, seconds=4):
    robot = FakeRobot(CONFIG)
    config = dict(CONFIG, max_seconds=seconds, gripper=gripper)
    return robot, run_policy.run(robot, policy, config, "task", move, NoLog())


def test_dry_run_sends_nothing_and_goes_to_the_end():
    robot, reason = run(Goal(START + 0.5), move=False)
    assert robot.sent == [] and reason == "time limit"


class Speed(Goal):
    """policy that gives the motion of each step, as the ones of openpi"""

    image_size = None
    velocity = True

    def query(self, images, joints, gripper, task):
        self.received.append((images, joints.copy()))
        step = np.clip((self.goal - joints) / 15, -0.1, 0.1)
        return np.tile(np.append(step, self.gripper), (15, 1))


def test_policy_with_velocities():
    goal = START + [0.3, 0.2, 0, 0.2, 0, 0, 0]
    policy = Speed(goal)
    for gripper in (SAME, CONFIG["gripper"]):
        robot = FakeRobot(CONFIG)
        change = GripperChange(gripper)
        robot.joints = change.to_robot(START)
        config = dict(CONFIG, gripper=gripper, max_seconds=4)
        run_policy.run(robot, policy, config, "task", True, NoLog())
        # the goal is for the robot of the training
        assert np.allclose(change.to_policy(robot.joints), goal, atol=0.01)
    assert policy.received[0][0]["external"].shape == (720, 1280, 3)


def test_stop_when_the_arm_does_not_follow_velocities(monkeypatch):
    monkeypatch.setattr(FakeRobot, "send", lambda self, q: self.sent.append(q))
    _, reason = run(Speed(START + [0.9, 0, 0, 0, 0, 0, 0]))
    assert reason.startswith("THE ARM DOES NOT FOLLOW")


def test_every_policy_has_its_settings():
    assert set(CONFIG["policies"]) == set(POLICIES)


def test_small_motion():
    robot, reason = run(SmallMotion())
    turn = np.degrees(np.ptp([q[0] for q in robot.sent]))
    assert reason == "time limit" and 4.9 < turn < 10.1


def test_the_arm_reaches_the_goal_and_closes():
    goal = START + [0.3, 0.2, 0, 0.2, 0, 0, 0]
    robot, _ = run(Goal(goal, gripper=0.9))
    assert np.allclose(robot.joints, goal, atol=1e-3) and robot.gripper == 1


def test_gripper_that_follows_the_opening():
    robot, _ = run(Goal(START, gripper=0.3), gripper=dict(SAME, continuous=True))
    assert robot.gripper == 0.3


def test_speed_and_table():
    robot, _ = run(Goal(START + [0, 0.9, 0, 0, 0, 0, 0], step=0.19))
    steps = np.abs(np.diff([START] + robot.sent, axis=0))
    assert steps.max() <= CONFIG["safety"]["max_speed"] / 15 + 1e-9
    tips = GripperChange(SAME).fingertips
    assert min(tips(q)[2] for q in robot.sent) > CONFIG["safety"]["table_z"]


@pytest.mark.parametrize("bad", [np.full(7, np.nan), np.full(7, 2.0)])
def test_refused_actions_do_not_move_the_arm_nor_the_gripper(bad):
    policy = Goal(START)
    policy.query = lambda *a: np.tile(np.append(bad, 0.9), (15, 1))
    robot, reason = run(policy)
    assert reason.startswith("5 actions held in a row")
    assert np.allclose(robot.sent, START) and robot.gripper == 0


def test_our_fingertips_replace_the_ones_of_the_training():
    change = GripperChange(CONFIG["gripper"])
    trained = tool(**{"length": CONFIG["gripper"]["trained"]["length"], "yaw_deg": 0})
    rng = np.random.default_rng(0)
    for q in START + rng.normal(size=(30, 7)) * 0.2:
        ours = change.to_robot(q)
        assert np.allclose(flange(ours) @ change.ours, flange(q) @ trained, atol=1e-4)
        assert np.allclose(change.to_policy(ours), q, atol=0.02)
    # fingers left-right at the start pose, as on DROID
    axis = (flange(change.to_robot(START)) @ change.ours)[:3, 1]
    assert np.allclose(np.abs(axis), [0, 1, 0], atol=1e-3)


def test_the_policy_sees_the_robot_of_the_training():
    change = GripperChange(CONFIG["gripper"])
    policy = Goal(START)
    robot = FakeRobot(CONFIG)
    robot.joints = change.to_robot(START)
    run_policy.run(robot, policy, dict(CONFIG, max_seconds=1), "task", True, NoLog())
    assert np.allclose(policy.received[0][1], START, atol=1e-3)


def test_no_jump_to_another_posture():
    goal = flange(START)
    goal[:3, 3] += [0.0, 0.8, 0.0]  # far away
    assert np.isnan(solve(goal, START)).all()


def test_images():
    policy = Goal(START)
    run(policy)
    images = policy.received[0][0]
    assert list(images) == ["external", "wrist"]
    assert all(i.shape == (180, 320, 3) for i in images.values())


def test_images_are_cropped_to_16_9():
    image = np.zeros((480, 640, 3), np.uint8)
    image[60:420] = 255
    assert run_policy.prepare(image, (320, 180)).min() == 255


def test_frozen_camera(monkeypatch):
    image = np.zeros((720, 1280, 3), np.uint8)
    frozen = {"external": image, "wrist": image}
    monkeypatch.setattr(FakeRobot, "read", lambda self: (frozen, self.joints.copy(), 0.0))
    assert run(Goal(START))[1] == "the camera external is frozen"


def test_stop_when_the_arm_does_not_follow(monkeypatch):
    """the robot stopped by itself after 6 commands"""
    send = FakeRobot.send
    monkeypatch.setattr(
        FakeRobot, "send", lambda self, q: send(self, q) if len(self.sent) < 6 else None
    )
    robot, reason = run(Goal(START + [0.8, 0, 0, 0, 0, 0, 0]))
    assert reason.startswith("THE ARM DOES NOT FOLLOW") and len(robot.sent) == 6


def test_the_reason_is_given(capsys):
    policy = Goal(START)
    policy.query = lambda *a: np.tile(np.append(START + [0, 0.5, 0, 0, 0, 0, 0], 0.0), (15, 1))
    run(policy)
    assert "HELD, jump of 29 deg on joint 2, limit 11" in capsys.readouterr().out
