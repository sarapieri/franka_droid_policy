#!/usr/bin/env python3
"""Check a recorded run: frequency, actions of the policy, motion of the arm.

python check_run.py runs/<date>
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

RATE = 15  # Hz, rate of the DROID data


def load(folder):
    info = yaml.safe_load((folder / "run.yaml").read_text())
    steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    if len(steps) < 2:
        raise SystemExit("not enough steps in this run")
    data = {
        k: np.array([s[k] for s in steps])
        for k in ("t", "query", "measured", "action", "command", "ok")
    }
    return info, data


def check(name, ok, text):
    print(f"[{'OK' if ok else 'CHECK'}] {name}: {text}")
    return ok


def check_frequency(t, query):
    """steps inside the groups of actions, and pauses while the policy answers"""
    dt = np.diff(t)
    pause = np.diff(query) != 0
    inside = dt[~pause]
    rate = 1 / np.median(inside) if len(inside) else 0
    late = np.mean(inside > 1.2 / RATE) if len(inside) else 1
    ok = check(
        "frequency",
        abs(rate - RATE) < 1 and late < 0.05,
        f"{rate:.1f} Hz (DROID {RATE}), {100 * late:.0f} % of the steps late by more than 20 %",
    )
    if pause.any():
        print(f"     pause of the arm at each query: {np.median(dt[pause]):.2f} s")
    return ok


def check_actions(data):
    """absolute joint targets: the first action of a query must be close to the arm"""
    first = np.diff(data["query"], prepend=-1) != 0
    jump = np.abs(data["action"][first, :7] - data["measured"][first])
    worst = np.degrees(jump.max(axis=0)).round(1)
    ok = check(
        "start of the actions",
        np.median(jump.max(axis=1)) < 0.1,
        f"largest distance to the arm per joint (deg) {worst.tolist()}. Large: wrong units, order or offset",
    )
    grip = data["action"][:, 7]
    return ok & check(
        "gripper",
        grip.min() > -0.1 and grip.max() < 1.1,
        f"between {grip.min():.2f} and {grip.max():.2f} (0 open, 1 closed)",
    )


def check_limits(data):
    changed = np.abs(data["command"] - data["action"][:, :7]).max(axis=1) > 1e-3
    ok = check(
        "limits of safety.py",
        changed.mean() < 0.1,
        f"{100 * changed.mean():.0f} % of the actions changed, {np.sum(~data['ok'])} refused",
    )
    if not ok:
        print("     the robot does not execute what the policy asks: see max_speed in config.yaml")
    return ok


def check_motion(data):
    """on the joint that moves most: delay from the shift that fits best, then the size of the motion"""
    joint = np.ptp(data["command"], axis=0).argmax()
    command, measured = data["command"][:, joint], data["measured"][:, joint]
    if np.ptp(command) < np.radians(1):
        return check("motion", False, "the arm was not asked to move enough to tell")
    shifts = range(0, min(10, len(command) - 1))
    errors = [np.abs(measured[s:] - command[: len(command) - s]).mean() for s in shifts]
    best = int(np.argmin(errors))
    done = np.ptp(measured) / np.ptp(command)
    return check(
        "motion",
        best <= 5 and errors[best] < np.radians(2) and done > 0.8,
        f"joint {joint + 1} follows with {best / RATE:.2f} s of delay, did {100 * done:.0f} % of the motion, "
        f"mean error {np.degrees(errors[best]):.2f} deg",
    )


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    info, data = load(Path(sys.argv[1]))
    print(f"{info['task']!r}, {info['policy']}, {len(data['t'])} steps, moved: {info['moved']}")
    end = info.get("end", "unknown")
    normal = end == "time limit" or end.startswith("stopped by hand")
    results = [check("end of the run", normal, end)]
    results += [check_frequency(data["t"], data["query"]), check_actions(data), check_limits(data)]
    if info["moved"]:
        results.append(check_motion(data))
    print("all good" if all(results) else "see the lines marked CHECK")


if __name__ == "__main__":
    main()
