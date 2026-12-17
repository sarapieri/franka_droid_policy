#!/usr/bin/env bash
# Run a command of this repo on the computer of the robot and the cameras, with the DROID software:
#   docker/run.sh python run_policy.py "put the apple on the plate"
# The cores 0, 3, 5 (and 6, 9, 11) of the NUC10 are left to the robot: it stops when its commands arrive late.
DROID=${DROID:-$HOME/droid}
HERE=$(cd "$(dirname "$0")/.." && pwd)
docker run --rm -it --network host --cpuset-cpus "${CPUS:-1,2,4,7,8,10}" \
  --device-cgroup-rule "c 81:* rmw" --device-cgroup-rule "c 189:* rmw" -v /dev:/dev \
  -v "$DROID:/workspace:ro" -v "$HERE:/policy" -w /policy -e PYTHONPATH=/workspace -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 --entrypoint "" droid_policy "$@"
