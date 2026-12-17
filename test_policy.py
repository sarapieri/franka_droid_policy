"""Tests with the fake robot, without any model: pytest"""

from threading import Event

import cv2
import numpy as np
import pytest
import yaml

import run_policy
from body import Body
from kinematics import GripperChange, flange, solve, tool
from policies import POLICIES, SmallMotion
from robot import START, FakeRobot
from safety import Safety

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
        step = np.clip((self.goal - joints) / 15, -0.12, 0.12)
        return np.tile(np.append(step, self.gripper), (15, 1))


def test_policy_with_velocities():
    goal = START + [0.3, 0.2, 0, 0.2, 0, 0, 0]
    policy = Speed(goal)
    for gripper in (SAME, CONFIG["gripper"]):
        robot = FakeRobot(CONFIG)
        change = GripperChange(gripper)
        robot.joints = change.to_robot(START)
        config = dict(CONFIG, gripper=gripper, max_seconds=4, ask_ahead=0)
        run_policy.run(robot, policy, config, "task", True, NoLog())
        # the goal is for the robot of the training
        assert np.allclose(change.to_policy(robot.joints), goal, atol=0.01)
    assert policy.received[0][0]["external"].shape == (720, 1280, 3)


def test_the_arm_does_not_wait_for_the_policy(monkeypatch):
    """the commands go on while the policy computes, and the actions of the time that has passed are skipped"""
    sent_during = []
    numbers = iter(range(1000))  # small images, all different
    monkeypatch.setattr(
        FakeRobot,
        "look",
        lambda self: {"wrist": np.full((9, 16, 3), next(numbers) % 256, np.uint8)},
    )

    class Slow(Goal):
        def query(self, images, joints, gripper, task):
            before = len(robot.sent)
            Event().wait(0.05)
            sent_during.append(len(robot.sent) - before)
            return super().query(images, joints, gripper, task)

    robot = FakeRobot(CONFIG)
    config = dict(CONFIG, gripper=SAME, max_seconds=4, ask_ahead=6)
    run_policy.run(robot, Slow(START + [0.3, 0, 0, 0, 0, 0, 0]), config, "task", True, NoLog())
    assert sent_during[0] == 0 and np.median(sent_during[1:-1]) > 0


def test_stop_when_the_arm_does_not_follow_velocities(monkeypatch):
    monkeypatch.setattr(FakeRobot, "send", lambda self, q: self.sent.append(q))
    _, reason = run(Speed(START + [2, 0, 0, 0, 0, 0, 0]))
    assert reason.startswith("THE ARM DOES NOT FOLLOW")


class LateRobot(FakeRobot):
    """the arm does each command some steps later, as a real one"""

    delay = 3

    def __init__(self, config):
        super().__init__(config)
        self.todo = []

    def send(self, joints):
        self.todo.append(np.array(joints, dtype=float))
        if len(self.todo) > self.delay:
            super().send(self.todo.pop(0))


@pytest.mark.parametrize("delay", [1, 3, 5])
def test_late_arm_rest_then_fast_then_back(delay):
    """nothing is refused, and the rest is not taken for a stop of the robot"""
    robot = LateRobot(CONFIG)
    robot.delay = delay
    policy = Speed(START)
    turn = [0, 0, 0.08, -0.08, -0.08, 0.08, 0, 0]  # rad per step of joint 1, one value per query
    actions = [np.tile([v, 0, 0, 0, 0, 0, 0, 0.0], (8, 1)) for v in turn]
    policy.query = lambda *a: actions.pop(0) if actions else np.zeros((8, 8))
    log = Recorder()
    config = dict(CONFIG, gripper=SAME, max_seconds=5, actions_per_query=8)
    assert run_policy.run(robot, policy, config, "task", True, log) == "time limit"
    assert all(log.ok)


class Recorder(NoLog):
    def __init__(self):
        self.ok = []

    def step(self, **values):
        self.ok.append(values["ok"])


def test_no_drift_when_the_policy_does_not_move():
    change = GripperChange(CONFIG["gripper"])
    rng = np.random.default_rng(0)
    for q in START + rng.normal(size=(20, 7)) * 0.3:
        ours = change.to_robot(q)
        if np.isfinite(ours).all():
            assert np.allclose(change.to_robot(change.to_policy(ours), ours), ours, atol=1e-5)


def test_the_lowest_finger_counts():
    change = GripperChange(CONFIG["gripper"])
    q = change.to_robot(START)
    tilted = flange(q)
    c, s = np.cos(0.3), np.sin(0.3)
    tilted[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ tilted[:3, :3]
    joints = solve(tilted, q)
    assert 0.010 < change.fingertips(joints)[2] - change.lowest(joints) < 0.013


def test_speed_close_to_the_end_of_a_joint():
    """the FR3 allows 1.6 rad/s to fold the elbow from the start pose, and less further"""
    q = GripperChange(SAME).to_robot(START)
    for elbow, slowest, fastest in ((-2.513, 1.3, 1.5), (-2.8, 0.7, 1.1)):
        q[3] = elbow
        safety = Safety(CONFIG["safety"], q, GripperChange(SAME))
        down, up = safety.steps()
        assert slowest <= down[3] * 15 <= fastest
        assert np.isclose(up[3] * 15, CONFIG["safety"]["max_speed"])


def test_start_motion(monkeypatch):
    change = GripperChange(CONFIG["gripper"])
    start = change.to_robot(START)
    robot = FakeRobot(CONFIG)
    robot.joints = start + [0.5, 0.2, 0, 0.3, 0, 0, -3.1]  # hand turned by half a turn
    run_policy.go_to_start(robot, start, change, CONFIG)
    assert np.allclose(robot.joints, start)
    assert np.abs(np.diff(robot.sent, axis=0)).max() <= 0.3 / 15 + 1e-9
    # an arm that does not move
    robot.joints = start + [0.5, 0, 0, 0, 0, 0, 0]
    monkeypatch.setattr(FakeRobot, "send", lambda self, q: None)
    with pytest.raises(SystemExit, match="DOES NOT FOLLOW"):
        run_policy.go_to_start(robot, start, change, CONFIG)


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
    monkeypatch.setattr(FakeRobot, "look", lambda self: frozen)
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


def test_shapes_of_the_arm_and_the_camera():
    table_z = CONFIG["safety"]["table_z"]
    body = Body(CONFIG["safety"]["wrist_camera"], table_z)
    start = GripperChange(CONFIG["gripper"]).to_robot(START)
    table, itself = body.distances(start)
    assert table > 0.3 and itself > 0.02
    # posture where the robot stopped by itself during a calibration (self_collision_avoidance_violation)
    folded = np.radians([94.0, 43.2, -135.6, -163.5, -85.8, 242.2, 48.1])
    assert body.distances(folded)[1] < 0
    assert Body(None, table_z).distances(start)[0] == np.inf


def test_the_camera_stays_above_the_table():
    change = GripperChange(CONFIG["gripper"])
    q = change.to_robot(START)
    config = dict(CONFIG["safety"], camera_gap=0.40)  # reached before the limits of the fingers
    safety = Safety(config, q, change)
    step = np.array([0, 0.03, 0, 0, 0, 0, 0])
    reasons = [safety.limit(safety.last + step, safety.last)[1] or "" for _ in range(60)]
    assert "camera close to the table" in reasons[-1]
    assert safety.body.distances(safety.last)[0] >= 0.40
    # it can go away from there
    assert safety.limit(safety.last - step, safety.last)[1] is None


def test_field_of_view_of_the_training():
    image = np.zeros((240, 424, 3), np.uint8)
    cv2.circle(image, (212, 120), 60, (255, 255, 255), -1)
    out = run_policy.same_view(image, [909, 525])
    assert out.shape == image.shape
    assert np.isclose(
        (out[120, :, 0] > 127).sum(), 120 * 525 / 909, atol=2
    )  # objects smaller, still centered
    assert out[120, 212, 0] == 255
    assert run_policy.same_view(image, [525, 909]) is image
