# franka_droid_policy

Runs a policy trained on DROID on the Franka FR3v2, with the DROID software (no ROS).

| Name in `config.yaml` | Policy |
|---|---|
| `molmoact2` | [MolmoAct2-DROID](https://huggingface.co/allenai/MolmoAct2-DROID) |
| `pi05_droid`, `pi0_droid`, `pi0_fast_droid` | pi0.5, pi0 and pi0-FAST of [openpi](https://github.com/Physical-Intelligence/openpi/tree/main/examples/droid). Its authors recommend pi0.5 |

Status (17 December 2026): pi0.5-DROID ran 5 times on the robot, "put the apple on the plate", without a stop of the robot.
It goes to the apple wherever it is, but **never grasped it**: the gripper stays too high or closes in the air. The other
policies have not been tried on the robot.

## Run
**1. Computer with the GPU:** the server of the policy, unmodified
```bash
# MolmoAct2, in https://github.com/allenai/molmoact2
uv run python examples/droid/host_server_droid.py --port 8000 --dtype float32

# pi0.5, in https://github.com/Physical-Intelligence/openpi. For pi0_droid or pi0_fast_droid, change the name twice
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_droid \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_droid
```
MolmoAct2: `float32` is what the authors used, about 24 GB according to the model card (their README says more).
`--dtype bfloat16` needs less than 16 GB, on a recent GPU. openpi: more than 8 GB.

**2. Computer of the robot and the cameras**, with the DROID software
([version for the FR3v2, the Franka Hand and RealSense](https://github.com/inria-paris-robotics-lab/droid/tree/realsense-cameras),
its robot server running and its camera image built):
```bash
docker build -t droid_policy docker                                                # first time only

docker/run.sh python run_policy.py "put the apple on the plate"                    # dry run, prints what the policy wants
docker/run.sh python run_policy.py "test" --policy small_motion --move             # 5 deg of the base, no model
docker/run.sh python run_policy.py "put the apple on the plate" --move             # the robot moves, Ctrl+C stops it
docker/run.sh python run_policy.py "put the apple on the plate" --policy pi05_droid   # another policy, dry run
```
Without docker, in the Python environment of DROID, the packages to install are in `docker/Dockerfile`.

Cameras, address of the server and safety limits are in `config.yaml`. Every run is saved in `runs/`, with a video of each camera. After each one:
```bash
docker/run.sh python check_run.py runs/<date>      # real frequency, actions, limits, delay of the arm
```

A dry run does not move the arm, but it starts the controller of DROID: the fingers open and close once (an object in the
hand falls), and nobody else must be using the robot.

## Same as the authors, and what differs
Same: model and server unmodified, one external camera and the wrist, DROID software at 15 Hz. MolmoAct2: 15 joint
positions per query. openpi: the first 8 joint velocities of each query, 0.2 rad per step for an action of 1.

The authors stop the arm while the policy computes. With a server far away this makes a pause of half a second at each
query: with `ask_ahead` in `config.yaml`, the next actions are asked while the arm executes the last ones, and the first
ones, already in the past when they arrive, are skipped. `ask_ahead: 0` does as the authors.

Different: D435 instead of ZED 2 / ZED Mini, Franka Hand instead of the Robotiq, and our limits in `safety.py`, which can
slow down the motion.

**Change of gripper.** The policy believes that it has the Robotiq, about 5 cm longer than the Franka Hand and turned by
45 deg. `kinematics.py` converts the joints in both directions, so that our fingertips are where the ones of the Robotiq
would be. With this method a pi0.5 trained on DROID kept 69 % of task progress on another gripper, against 89 % with the
original (Cloak, arXiv 2606.22836). The difference in the wrist image is not corrected.

## Check in the lab, in this order
- [ ] **Franka Desk:** end effector "Franka Hand", wrist camera mounted, FCI active, no other program on the robot
- [ ] **Network:** the server of the policy is reached by another network port than the one of the robot
- [x] **Colors and views:** open `runs/<date>/query_000.jpg` after a dry run. External on the left, wrist on the right,
      natural colors (checked for the external ones). Otherwise change `cameras` in `config.yaml`
- [x] **Fingertips:** (4 and 8 mm from the mark by eye, height not checked) after the calibration of the cameras, `python where.py` with the closed fingers on the mark at the
      center of the table: errors below 5 mm, fingers left-right at the start pose. Otherwise correct `gripper` in
      `config.yaml`
- [ ] **Dry run:** the planned motion goes towards the object
- [ ] **Small motion**, then `check_run.py`: 15 Hz, the arm follows
- [ ] **First task**, with somebody at the stop button, then `check_run.py`

## Safety
`safety.py` checks every action before it is sent. The values are in `config.yaml`: starting points, to adapt to your setup.

| | Limit | What happens |
|---|---|---|
| Jump | 0.2 rad from the last command, the arm and the previous action | the action is ignored, the arm holds and the policy is asked again |
| Speed | 1.5 rad/s, less close to the end of a joint, as the FR3v2 | the action is shortened |
| Table | lowest finger 6 mm above | the action is lifted, the arm slides along the table |
| Lead | command 0.15 rad ahead of the arm | the action is shortened |
| Joints | limits of the DROID controller, minus 0.1 rad | the joint stops there |
| Camera, arm | camera 3 cm above the table, 1 cm between the safety shapes of the arm | the arm holds and the policy is asked again |
| Box | fingertips in x, y, z | the arm holds and the policy is asked again |
| Stop | 5 holds in a row, camera frozen, `max_seconds` | the run ends, the arm stays where it is |
| Arm that does not follow | 1.5 s of commands without moving | the run ends: contact, or stop of the robot |

**Our limits never put the robot in error**: they only change what is sent. The robot can still stop by itself, after a
contact for example. The DROID software then recovers on its own after about a second and accepts new commands: this is why
the run ends. Look at the robot before starting again.
With the openpi policies a slow motion that is blocked is not detected: each command starts again from where the arm is, so
the arm does not push harder, but the run goes on.

**Late commands stop the robot** (`communication_constraints_violation`). Seen when a camera was opened, or files copied
through the network port of the robot, while it was connected: do neither during a run.

**Start motion.** The arm goes to the start pose of DROID in a straight motion of the joints, at 0.3 rad/s, which can turn the
hand by half a turn: check the cable of the wrist camera. Only the table is checked on the way.

**Camera on the hand and arm.** `body.py` keeps the camera and its holder above the table, and the arm away from itself with
the safety shapes of Franka. The pose of the camera is in `config.yaml`.

**Not checked: objects and people around.** Somebody must be at the stop button, and nobody else close to the table.

**Speed.** For the first tries set `max_speed` to 0.75, then 1.5 once the arm behaves well. Not more: the controller of DROID
pushes back from 1.575 rad/s on the first four joints, and stops at 2.075. A policy that is slowed
down does not do what it planned: `check_run.py` gives the share of actions changed.

## Change of hardware
Planned: the ZED 2, ZED Mini and Robotiq 2F-85 of DROID. Everything specific to the hardware is in `config.yaml`:

| New part | To change |
|---|---|
| Camera | `cameras`: serial, `color_order` (bgr for a ZED). The left image of a ZED is used |
| Robotiq | `gripper`: for `ours` the values of `trained`, the conversion then does nothing. `continuous: true` with MolmoAct2, `false` with openpi, whose example only opens or closes |
| Other gripper | `gripper`: `length` and `yaw_deg` of the fingertips, checked with `where.py` |

With the ZEDs and the Robotiq, the setup is the one of the authors.

## Add a policy
1. In `policies.py`, a class with `query(images, joints, gripper, task)` that asks its server and returns the next actions:
   joint positions, or the motion of each step with `velocity = True`. `MolmoAct2` and `OpenPi` are the two examples.
2. Its name in `POLICIES`, at the end of the file.
3. A line in `policies` of `config.yaml`: server and actions per query.

The change of gripper, the limits, the dry run and the recording are the same for all.

## Files
| File | Role |
|---|---|
| `run_policy.py` | main loop, recording |
| `policies.py` | one class per family of policies |
| `robot.py` | DROID software, or a fake robot |
| `safety.py` | limits |
| `body.py` | shapes of the arm and of the camera on the hand |
| `cameras.py` | reads the cameras continuously, videos |
| `kinematics.py` | position of the fingertips, change of gripper |
| `where.py` | check of the fingertips on the robot |
| `check_run.py` | checks of a recorded run |
| `test_policy.py` | tests with the fake robot (`pytest`) |

## Based on
- [DROID](https://github.com/droid-dataset/droid): control of the robot, cameras, start pose
- [Eva](https://github.com/penn-pal-lab/eva_pal_share): image size and lead limit used with MolmoAct2
- [MolmoAct2](https://github.com/allenai/molmoact2): message format of the server
- [openpi](https://github.com/Physical-Intelligence/openpi): client, inputs and actions of `examples/droid/main.py`
