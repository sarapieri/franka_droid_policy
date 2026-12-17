#!/usr/bin/env python3
"""Run a policy on the Franka.

    python run_policy.py "put the apple on the plate"           # dry run: nothing is sent to the robot
    python run_policy.py "put the apple on the plate" --move    # the robot moves. Ctrl+C stops it

Each run is saved in runs/<date>/: images of every query, states, actions, result.
"""

import argparse
import json
import os
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from body import Body
from kinematics import GripperChange
from policies import POLICIES
from robot import ROBOTS, START
from safety import Follow, Safety

RATE = 15  # Hz, control rate of DROID
HERE = Path(__file__).resolve().parent


def same_view(image, focal):
    """image with the field of view of the camera of the training, black around when ours is narrower.
    focal: [ours, training]"""
    h, w = image.shape[:2]
    ratio = focal[1] / focal[0]
    if ratio >= 1:
        return image
    small = cv2.resize(image, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
    top, left = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    bottom, right = h - small.shape[0] - top, w - small.shape[1] - left
    return cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_CONSTANT)


def prepare(image, size):
    """16:9 as the cameras of DROID (center crop if needed), then the size of the policy (None: kept)"""
    h, w = image.shape[:2]
    if w * 9 < h * 16:
        new = w * 9 // 16
        image = image[(h - new) // 2 :][:new]
    elif w * 9 > h * 16:
        new = h * 16 // 9
        image = image[:, (w - new) // 2 :][:, :new]
    image = np.ascontiguousarray(image)
    return image if size is None else cv2.resize(image, size, interpolation=cv2.INTER_AREA)


class Log:
    def __init__(self, info):
        self.dir = HERE / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True)
        self.info, self.queries = info, 0
        self.steps = open(str(self.dir / "steps.jsonl"), "w")

    def query(self, images, actions):
        views = np.hstack([cv2.resize(i, (640, 360)) for i in images.values()])[..., ::-1]
        cv2.imwrite(str(self.dir / f"query_{self.queries:03d}.jpg"), views)
        np.save(str(self.dir / f"query_{self.queries:03d}.npy"), actions)
        self.queries += 1

    def step(self, **values):
        values = {k: np.asarray(v).tolist() for k, v in values.items()}
        self.steps.write(json.dumps(values) + "\n")

    def close(self, **result):
        self.steps.close()
        text = yaml.safe_dump({**self.info, **result}, sort_keys=False)
        (self.dir / "run.yaml").write_text(text)
        print(f"saved in {self.dir}")


def describe(start, end, closed):
    """what the policy wants: motion of the fingertips"""
    move = 100 * (end - start)
    words = [("forward", "back"), ("left", "right"), ("up", "down")]
    parts = [f"{abs(d):.1f} cm {w[int(d < 0)]}" for d, w in zip(move, words)]
    return f"the policy wants {', '.join(parts)}, gripper {'closed' if closed else 'open'}"


class Stop(Exception):
    """the run must end, with its reason"""


class Queries:
    """Asks the policy in a thread: the arm goes on with the previous actions while the next ones are computed."""

    def __init__(self, robot, policy, change, task, log, focal):
        self.robot, self.policy, self.change, self.task, self.log = robot, policy, change, task, log
        self.thread, self.focal = ThreadPoolExecutor(1), focal
        self.pending, self.previous = None, None

    def ask(self):
        joints, gripper = self.robot.state()
        self.pending = self.thread.submit(self.query, joints, gripper)

    def query(self, joints, gripper):
        images = self.robot.look()
        for name, image in images.items():
            if self.previous is not None and np.array_equal(self.previous[name], image):
                raise Stop(f"the camera {name} is frozen")
        self.previous = images
        if self.focal:
            images = {
                name: same_view(np.ascontiguousarray(i), self.focal[name])
                for name, i in images.items()
            }
        images = {name: prepare(image, self.policy.image_size) for name, image in images.items()}
        state = self.change.to_policy(joints)
        if not np.all(np.isfinite(state)):
            raise Stop("this pose of the arm has no equivalent with the gripper of the training")
        actions = self.policy.query(images, state, gripper, self.task)
        if actions.ndim != 2 or actions.shape[1] != 8:
            raise Stop(f"unexpected actions {actions.shape}")
        actions = actions.copy()
        if self.policy.velocity:
            end = self.change.to_robot(state + actions[:8, :7].sum(axis=0))
        else:
            actions[:, :7] = [self.change.to_robot(q) for q in actions[:, :7]]
            end = actions[min(7, len(actions) - 1), :7]
        self.log.query(images, actions)
        tips = [self.change.fingertips(q) for q in (joints, end)]
        return actions, describe(*tips, actions[min(7, len(actions) - 1), 7] > 0.5)

    def answer(self):
        """waits for the actions when they are not there yet"""
        actions, text = self.pending.result()
        self.pending = None
        return actions, text


def run(robot, policy, config, task, move, log):
    """One try. Returns the reason of the stop."""
    try:
        return follow_policy(robot, policy, config, task, move, log)
    except Stop as e:
        return str(e)


def follow_policy(robot, policy, config, task, move, log):
    change = GripperChange(config["gripper"])
    joints, gripper = robot.state()
    safety, follow = Safety(config["safety"], joints, change), Follow()
    queries = Queries(robot, policy, change, task, log, config["cameras"]["focal"])
    closed, steps, blocked, shortened = gripper > 0.5, 0, 0, Counter()
    per_query = config["actions_per_query"]
    # steps before the end of the actions when the next ones are asked. 0: the arm waits for the policy, as the authors do
    ahead = config.get("ask_ahead", 0) if move else 0
    actions, i = [], 0  # actions being executed, and the next one
    since = 0  # steps since the last question

    while steps < config["max_seconds"] * RATE:
        start = time.time()
        finished = i >= len(actions)
        if finished and queries.pending is None:
            queries.ask()
            since = 0
        if queries.pending is not None and (finished or queries.pending.done()):
            for why, n in shortened.items():
                print(f"        {n} actions shortened: {why}")
            shortened.clear()
            actions, text = queries.answer()
            print(f"{steps / RATE:5.1f} s  {text}")
            # the first actions are for the time that has passed since the question
            i = min(since, len(actions) - 1)
            if not ahead:
                actions = actions[:per_query]
                if not move:
                    # nothing moves: each query starts from the measured position
                    safety = Safety(config["safety"], robot.measure(), change)
            start = time.time()
        if ahead and queries.pending is None and (since >= per_query or len(actions) - i <= ahead):
            queries.ask()
            since = 0

        # dry run: as if the arm had followed
        measured = robot.measure() if move else safety.last.copy()
        if move and follow.stopped(measured, safety.last.copy()):
            return (
                "THE ARM DOES NOT FOLLOW: contact, or stop of the robot. Look before starting again"
            )
        action = actions[i]
        target = action[:7]
        if policy.velocity:
            # as the DROID software: the motion starts from where the arm is now
            target = change.to_robot(change.to_policy(measured) + target, measured + target)
        command, refused, changed = safety.limit(target, measured)
        allowed = refused is None
        if changed:
            shortened[changed] += 1
        if move:
            robot.send(command)
            if allowed and config["gripper"]["continuous"]:
                robot.send_gripper(action[7])
            # the Franka Hand does not accept a stream of commands: only the changes
            elif allowed and (action[7] > 0.5) != closed:
                closed = not closed
                robot.send_gripper(closed)
        log.step(
            t=start,
            query=log.queries,
            measured=measured,
            action=[*target, action[7]],
            command=command,
            ok=allowed,
        )
        i, since, steps = i + 1, since + 1, steps + 1
        blocked = 0 if allowed else blocked + 1
        if not allowed:
            print(f"        HELD, {refused}")
            if blocked >= 5:
                return "5 actions held in a row, see the reasons above"
            if queries.pending is not None:
                queries.answer()  # asked before the refusal: not used
            actions = []  # ask the policy again from here
        time.sleep(max(0, 1 / RATE - (time.time() - start)))
    return "time limit"


def go_to_start(robot, start, change, config, speed=0.3):
    """Slow straight motion of the joints (speed in rad/s), that Ctrl+C stops. The table and the arm itself are checked."""
    begin = robot.measure()
    n = max(1, int(np.ceil(np.abs(start - begin).max() / speed * RATE)))
    path = begin + np.linspace(0, 1, n + 1)[1:, None] * (start - begin)
    table = config["safety"]["table_z"]
    body = Body(config["safety"]["wrist_camera"], table)
    room = [[change.lowest(q) - table, *body.distances(q)] for q in [begin, *path]]
    names = ("fingers to the table", "camera to the table", "arm to itself")
    limits = (0.05, 0.05, config["safety"]["arm_gap"])
    for name, limit, d, here in zip(names, limits, np.min(room, axis=0), room[0]):
        print(f"  smallest distance on the way, {name}: {100 * d:.0f} cm")
        if d < min(limit, here):
            raise SystemExit("too close: guide the arm by hand near its start pose first")
    # DROID loads its controller at the first command: not while the goal moves away
    robot.send(begin)
    time.sleep(2)
    follow = Follow()
    for command in path:
        if follow.stopped(robot.measure(), command):
            raise SystemExit("THE ARM DOES NOT FOLLOW: look at the robot")
        robot.send(command)
        time.sleep(1 / RATE)
    time.sleep(1)
    if np.abs(robot.measure() - start).max() > 0.1:
        raise SystemExit("the arm did not reach its start pose: look at the robot")


def main():
    parser = argparse.ArgumentParser(description="Run a policy on the Franka")
    parser.add_argument("task", help="instruction given to the policy")
    parser.add_argument("--move", action="store_true", help="really move the robot")
    parser.add_argument(
        "--start-only", action="store_true", help="with --move: only go to the start pose"
    )
    parser.add_argument("--policy", choices=sorted(POLICIES))
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="droid")
    args = parser.parse_args()

    config = yaml.safe_load((HERE / "config.yaml").read_text())
    name = args.policy or config["policy"]
    settings = config["policies"][name]
    config["actions_per_query"] = settings["actions_per_query"]
    policy = POLICIES[name](settings["server"])
    robot = ROBOTS[args.robot](config)

    if args.move:
        change = GripperChange(config["gripper"])
        start = change.to_robot(START)
        turn = np.degrees(start - robot.measure())
        print(f"Motion to the start pose, joints 1 to 7 (deg): {turn.round().astype(int).tolist()}")
        print("Is the way free, and the cable of the wrist camera long enough?")
        input(
            "Enter: the arm goes there slowly, opens the gripper, and the policy starts. Ctrl+C stops it\n"
        )
        robot.send_gripper(False)
        try:
            go_to_start(robot, start, change, config)
        except KeyboardInterrupt:
            robot.send(robot.measure())
            raise SystemExit("\nstopped on the way to the start pose")
        if args.start_only:
            print("at the start pose")
            return

    if not args.move:
        print("DRY RUN: nothing is sent to the robot. Add --move to move it.\n")
    log = Log({"task": args.task, "policy": name, "moved": args.move, "config": config})
    reason = "error"
    robot.record(log.dir)
    try:
        reason = run(robot, policy, config, args.task, args.move, log)
    except KeyboardInterrupt:
        reason = "stopped by hand (Ctrl+C)"
    except Exception as e:
        traceback.print_exc()
        reason = f"error, {e}"
    finally:
        success = None
        try:
            if args.move:
                robot.send(robot.measure())  # stay where the arm is
        except Exception as e:
            print(f"could not send the last command: {e}")
        print(f"\nEND: {reason}")
        robot.stop_recording()
        try:
            if args.move:
                print("The arm holds its position, the gripper too.")
                success = input("success? y/n ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            pass
        log.close(end=reason, success={"y": True, "n": False}.get(success))


if __name__ == "__main__":
    main()
    os._exit(0)  # the threads of DROID never end
