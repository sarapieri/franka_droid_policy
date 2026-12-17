#!/usr/bin/env python3
"""Run a policy on the Franka.

    python run_policy.py "put the apple on the plate"           # dry run: nothing is sent to the robot
    python run_policy.py "put the apple on the plate" --move    # the robot moves. Ctrl+C stops it

Each run is saved in runs/<date>/: images of every query, states, actions, result.
"""

import argparse
import json
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from kinematics import GripperChange
from policies import POLICIES
from robot import ROBOTS, START
from safety import Follow, Safety

RATE = 15  # Hz, control rate of DROID
HERE = Path(__file__).resolve().parent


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
        views = np.hstack(list(images.values()))[..., ::-1]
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


def run(robot, policy, config, task, move, log):
    """One try. Returns the reason of the stop."""
    change = GripperChange(config["gripper"])
    _, joints, gripper = robot.read()
    safety = Safety(config["safety"], joints, change)
    follow = Follow()
    closed, steps, blocked, previous = gripper > 0.5, 0, 0, None

    while steps < config["max_seconds"] * RATE:
        images, joints, gripper = robot.read()
        for name, image in images.items():
            if previous is not None and np.array_equal(previous[name], image):
                return f"the camera {name} is frozen"
        previous = images
        images = {name: prepare(image, policy.image_size) for name, image in images.items()}
        state = change.to_policy(joints)
        if not np.all(np.isfinite(state)):
            return "this pose of the arm has no equivalent with the gripper of the training"
        actions = policy.query(images, state, gripper, task)
        if actions.ndim != 2 or actions.shape[1] != 8:
            return f"unexpected actions {actions.shape}"
        actions = actions[: config["actions_per_query"]].copy()
        log.query(images, actions)
        if policy.velocity:
            end = change.to_robot(state + actions[:, :7].sum(axis=0))
        else:
            actions[:, :7] = [change.to_robot(q) for q in actions[:, :7]]
            end = actions[-1, :7]
        tips = [change.fingertips(q) for q in (joints, end)]
        print(f"{steps / RATE:5.1f} s  {describe(*tips, actions[-1, 7] > 0.5)}")

        shortened = Counter()
        for action in actions:
            start = time.time()
            # dry run: as if the arm had followed
            measured = robot.measure() if move else safety.last.copy()
            if move and follow.stopped(measured, safety.last.copy()):
                return "THE ARM DOES NOT FOLLOW: contact, or stop of the robot. Look before starting again"
            target = action[:7]
            if policy.velocity:
                # as the DROID software: the motion starts from where the arm is now
                target = change.to_robot(change.to_policy(measured) + target)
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
            steps += 1
            blocked = 0 if allowed else blocked + 1
            if not allowed:
                print(f"        HELD, {refused}")
                break  # ask the policy again from here
            time.sleep(max(0, 1 / RATE - (time.time() - start)))
        for why, n in shortened.items():
            print(f"        {n} of {len(actions)} actions shortened: {why}")
        if not move:
            # nothing moved: the next query starts from the measured position
            safety = Safety(config["safety"], robot.measure(), change)
        if blocked >= 5:
            return "5 actions held in a row, see the reasons above"
    return "time limit"


def main():
    parser = argparse.ArgumentParser(description="Run a policy on the Franka")
    parser.add_argument("task", help="instruction given to the policy")
    parser.add_argument("--move", action="store_true", help="really move the robot")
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
        input(
            "The arm goes to its start pose and opens the gripper. Stop button in hand, then Enter"
        )
        robot.send_gripper(False)
        robot.go_to(GripperChange(config["gripper"]).to_robot(START))
        input("Enter to start the policy, Ctrl+C to stop it")

    if not args.move:
        print("DRY RUN: nothing is sent to the robot. Add --move to move it.\n")
    log = Log({"task": args.task, "policy": name, "moved": args.move, "config": config})
    reason = "error"
    try:
        reason = run(robot, policy, config, args.task, args.move, log)
    except KeyboardInterrupt:
        reason = "stopped by hand (Ctrl+C)"
    except Exception as e:
        traceback.print_exc()
        reason = f"error, {e}"
    finally:
        if args.move:
            robot.send(robot.measure())  # stay where the arm is
        print(f"\nEND: {reason}")
        if args.move:
            print("The arm holds its position, the gripper too.")
        success = input("success? y/n ").strip().lower() if args.move else ""
        log.close(end=reason, success={"y": True, "n": False}.get(success))


if __name__ == "__main__":
    main()
