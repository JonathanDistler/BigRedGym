# Deploying a custom policy

For the step-by-step path from a trained policy to the robot (wired and
wireless), see [DEPLOY.md](DEPLOY.md). This file has the one-time setup and
reference details.

## Setup

### Install required packages

To deploy a policy on the robot from your computer, you need to install the additional libraries ```cyclonedds``` and ```unitree-sdk2py```. To do this, run the following in the terminal:

```bash
uv run --frozen scripts/fetch_unitree_sdk.py
```

Then run this:

```bash
mkdir -p "$HOME/.local/src"
git clone --depth 1 --branch 0.10.2 \
    https://github.com/eclipse-cyclonedds/cyclonedds.git \
    "$HOME/.local/src/cyclonedds-0.10.2"
export CYCLONEDDS_HOME="$HOME/.local/opt/cyclonedds-0.10.2"
cmake -S "$HOME/.local/src/cyclonedds-0.10.2" \
    -B "$HOME/.local/src/cyclonedds-0.10.2/build" \
    -DCMAKE_INSTALL_PREFIX="$CYCLONEDDS_HOME" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build "$HOME/.local/src/cyclonedds-0.10.2/build" \
    --config RelWithDebInfo --target install --parallel 4
```

Then run this:

```bash
uv sync --frozen --extra unitree_sdk
```

The output should be something along the lines of:

```
Built unitree-sdk2py @ <location>
Built cyclonedds==0.10.2
...
```

### Set up ethernet connection

Instructions are for Linux (Ubuntu)
- Connect an ethernet cable to the robot and to your device, and turn the robot on.
- Go to Settings -> Network -> click the settings icon under Wired -> IPv4
- Switch IPv4 Method to Manual
- Under Addresses, in the first row, type `192.168.123.99` under Addresses, and `255.255.255.0` under Netmask
- Click Apply
- Turn on the connection under Wired

## Configure deployment

Policy-specific settings live in the task's `CustomConfig` subclass in
`go2_deploy/custom_implementation/` (e.g. `go2trot_base.py`), found by its
`task_name`; see [DEPLOY.md](DEPLOY.md#2-describe-the-policy-in-a-customconfig):
- Observation vector, sizes of custom observations, and their scaling (`DeployScaling`)
- Default joint posture (`default_dof_pos`)
- Custom buffers and observations, e.g. the gait frequency (`phase_frequency`,
  in Hz) that drives the Go2Trot phase clock and its frequency observation

Deploy-only settings stay in `go2_deploy/deploy_config.py`:
- Control frequency
- kp (Stiffness constant)
- kd (Damping constant)
- Command limits (ex. pushing the joystick all the way to the right commands x m/s)

For current Go2Trot policies, joint-position observations are relative to the
static nominal posture `default_dof_pos` (hip 0, thigh 0.96, calf -1.36 radians).
Scaled policy actions are offsets from that posture. The gait reference is a
training reward only; deployment retains the sine/cosine phase observations and
observes the controller's active gait frequency, divided by its observation scale.
The previous-action observation contains the applied offset after optional EMA
smoothing. Neither that offset nor the resulting position target is clipped.
Deployment sends position targets and PD gains to Unitree; this path does not
compute or clamp torques locally.

Offline utility tests cover these mappings using synthetic messages. They do
not establish hardware behavior or compatibility with an older checkpoint's
controller semantics.

## Go2 handstand course testing

### Export a fresh PPO run

Train `go2handstand` using the [README training command](README.md#train-the-go2-handstand-from-scratch).
Then export the run with the standard Go2 exporter:

```bash
uv run --frozen python scripts/export_go2_policy.py --task go2handstand --name handstand_v1
```

This selects the latest run containing a checkpoint. Pass `--run_name` with
the exact folder name under `logs/go2handstand/` to select a specific run.
The export writes `logs/policies/handstand_v1/` and checks the saved run's
observation layout, scaling, gains, and nominal posture. The actor uses angular
velocity, projected gravity, joint position and velocity, and the previous
applied target. The curriculum stage is available to the critic during training.

For a supervised test, run the hold-only diagnostic described below first.
After staff have confirmed the robot's IMU frame, timing, motor limits, and
recovery, the PPO runner can be launched from a Linux machine with the Unitree
SDK and CycloneDDS setup above. Replace `eth0` with the robot-facing interface.

```bash
GO2_HANDSTAND_PPO_HARDWARE_CONFIRMED=1 \
  uv run --frozen --extra unitree_sdk python -m go2_deploy.deploy \
  eth0 --bundle logs/policies/handstand_v1
```

Press **A** once from a standing `RECOVERY` pose. The runner checks that
LowState is fresh and the robot is upright before taking control. It briefly
holds the measured stance, ramps to a shallow crouch, and starts the policy
after 250 ms of continuous stationary tracking. If the crouch cannot settle
within five seconds, it requests recovery. Preparation uses the 60/5 gains
from Unitree's public stand example, with a bounded bias to compensate for
load-induced tracking error. The first policy command returns to the training
gains, with target position subject to the same joint, slew, and model effort
limits. **X** requests an emergency stop
and **Y** requests shutdown.

The PPO command loop uses 100 Hz, matching the Go2 handstand training config
and the staff runner's default. Go2Trot has a separate 50 Hz simulation
config. For startup validation, MuJoCo can integrate at 500 Hz while applying
new PPO targets at 100 Hz. During the hardware test, LowState arrived near 500 Hz. Unitree's
[public Go2 low-level stand example](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/low_level/go2_stand_example.py)
also uses a 2 ms command interval. The public
[SportClient](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/go2/sport/sport_client.hpp)
exposes the built-in HandStand call, but its internal policy update rate is
undocumented there.

The runner reports the selected snapshot age, policy inference time, and
snapshot age before publication. An expired command is discarded, with one
retry from a fresh snapshot. A failed retry triggers recovery. The single-button
sequence has been exercised offline and requires hardware validation.

### Hybrid controller from PR #26

The policy-specific entry point is
[`go2handstand.py`](go2_deploy/custom_implementation/go2handstand.py).
`CustomDeployConfig` declares the observation order and sizes. The three
template hooks initialize per-controller buffers, consume timestamped telemetry
on each control cycle, and return the channels from a single observation
snapshot.

| Observation, in policy order | Length | Value |
| --- | ---: | --- |
| `projected_gravity` | 3 | Unit gravity vector in the body frame |
| `base_ang_vel` | 3 | Calibrated body-frame gyro |
| `dof_pos_obs` | 12 | Joint positions relative to the bundle's nominal pose |
| `dof_vel` | 12 | Joint velocities divided by the per-joint speed limits |
| `handstand_previous_target` | 12 | Last successfully published target relative to nominal, divided by 2 |
| `handstand_elapsed` | 1 | Elapsed policy steps times 0.02 seconds, divided by 8 seconds |
| `handstand_com` | 4 | Estimated center-of-mass height divided by 0.6 and three world-frame velocity components |

The hook returns all 47 channels with observation scales of 1.0. The policy
uses no joystick velocity inputs. It outputs 12 joint position offsets in
FL/FR/RL/RR order, with hip, thigh, and calf per leg. The runner multiplies
the offsets by 2 radians per unit, adds the checkpoint's nominal pose, and
applies joint and per-cycle slew limits before reordering for Unitree. The
policy runs at 50 Hz with EMA disabled and fixed Kp 60 and Kd 3. Successful
publication advances the phase and updates the previous-target observation.

Export the complete hybrid controller with the pinned release checkpoint and
matching trajectory:

```bash
uv run --frozen python go2_deploy/custom_implementation/go2handstand.py \
  --checkpoint /path/to/capture_checkpoint.pt \
  --reference /path/to/trajectory.npz \
  --export-bundle /path/to/new_handstand_bundle
```

On the Linux machine running deployment, follow Setup above for the Unitree SDK
and CycloneDDS. Replace `eth0` with the network interface connected to the robot.
Run the hold-only command diagnostic first. It uses encoder feedback and runs
without a policy bundle or IMU calibration.

```bash
uv run --frozen --extra unitree_sdk python -m go2_deploy.deploy eth0 --command-check
```

Use B to enter the intermediate hold and A to request activation. X requests
emergency stop and Y requests shutdown. End the diagnostic before starting
the handstand runner.

The generated calibration is for model preflight. Confirm IMU alignment and
timing, initial height, foot-force calibration, motor limits, and recovery on
the test robot before enabling the policy. Set `GO2_HANDSTAND_CALIBRATION` to the
staff-confirmed calibration on the machine running deployment.

```bash
GO2_HANDSTAND_CALIBRATION=/path/to/staff-confirmed-calibration.json \
  uv run --frozen --extra unitree_sdk python -m go2_deploy.deploy \
  eth0 --task go2handstand_hybrid --bundle /path/to/new_handstand_bundle
```

The runner supplies timestamped LowState samples, bounds outgoing targets, and
reports publication results back to the policy. Use B to establish a stationary
hold before requesting policy activation with A. Run logs are under `logs/deploy/`.

## Deployment

If anything goes wrong, the emergency stop on the wireless controller is X or the enter key in the terminal.

- Make sure your trained policy is in `logs/<task>/`, and that the observation vector, scaling and posture in your `CustomConfig` subclass match it.
- Turn on the Go2 and wait until it is in the standing position.
- In the terminal, run `uv run --extra unitree_sdk python -m go2_deploy.deploy eth0 --task go2trot`, but replace `eth0` with the actual network configuration. Keep `CYCLONEDDS_HOME` exported. If this is successful, there should be a terminal output every few seconds telling you about the keyboard controls, observation frequency, etc.
- There are 4 states the robot can be in:
    - `RECOVERY`: Initially when the script starts running, the robot is in this mode. You must enter this state from `EMERGENCY_STOP` otherwise. The default Unitree controller can be used to make the robot walk, do tricks, etc. The `F1` key on the remote control can be used to disable/enable the A, B, X, and Y buttons, so that the default Unitree button combinations can be used without accidentally turning on a different state.
    - `EMERGENCY_STOP`: The robot will immediately start damping, wait around 15 seconds, and then stand up again. The robot will automatically enter the `RECOVERY` state.
    - `INTERMEDIATE`: The robot will hold its current position. This is for testing to make sure the kp and kd values are good, etc.
    - `CUSTOM_CTRL`: The robot will use the policy you trained to move.
- To stop running the script, return to `RECOVERY`, lie the robot on the ground, and press `Ctrl+C` in the terminal.
- Logs of the robot data can be found in `logs/deploy/`.

## Onboard deployment (Go2 EDU, wireless)

The control loop runs on the Go2 EDU's Jetson, so DDS never leaves the
robot. The PC only talks to the Jetson over the ethernet cable, to send the
repo and bundle. Running untethered ("wireless") means installing the bundle
over the cable, unplugging, and starting it from the remote with `L1 + R1`
(see [below](#without-the-pc-start-and-stop-from-the-remote-l1--r1-l2--r2)).
The RC works the same either way (it reaches the code through `rt/lowstate`).

1. **Network.** Over the ethernet cable, the Jetson is at
   `ssh unitree@192.168.123.18` (PC on `192.168.123.99/24`, see Setup).
2. **One-time Jetson setup.** Install `uv` and `tmux`, `uv python install 3.11`
   (JetPack ships 3.8), build CycloneDDS 0.10.2 as in Setup above. The first
   deploy syncs the repo; `uv run` then installs the locked aarch64 wheels.
3. **Export a policy bundle on the PC:**
   `uv run --frozen python scripts/export_go2_policy.py --task go2trot --name trot_v1 [--run_name <run>]`
   writes `logs/policies/trot_v1/` with `policy.pt` and `deploy_meta.json`.
   The bundle carries the obs layout, every obs/action scale, the default
   posture, gains, command limits, provenance and the network's hash, so the
   scaling can't drift from the weights. Export right after training.
4. **Deploy:**
   `uv run --frozen python scripts/deploy_go2_remote.py --bundle logs/policies/trot_v1 --host unitree@192.168.123.18`
   rsyncs the repo and bundle and starts `go2_deploy.deploy eth0 --bundle ...`
   in a tmux session `go2_deploy` on the Jetson. Detach with `Ctrl+b d`;
   rerun the command to reattach. `--dry_run` prints the commands.
5. **Logs:** `... deploy_go2_remote.py --host unitree@192.168.123.18 --pull_logs`.
   Each run's `meta.json` includes the full bundle metadata. Each run directory
   also has `terminal.log` (everything the script printed, timestamped per
   line) and `exit.json` (why and when it ended: L2 + R2 or `tmux kill-session`,
   Ctrl+C, or a crash with its traceback, plus the state and uptime). No
   `exit.json` means it was SIGKILLed or lost power.
   `logs/deploy/launcher.log` lists every L1 + R1 / L2 + R2 press and launcher
   boot.

One policy per run: to change policy, return to `RECOVERY`, stop the run,
and deploy another bundle.

### Without the PC: start and stop from the remote (L1 + R1, L2 + R2)

1. Over the cable, install the bundle:
   `uv run --frozen python scripts/deploy_go2_remote.py --bundle logs/policies/trot_v1 --host unitree@192.168.123.18 --install`
   This syncs the repo and bundle, makes it `logs/policies/current` on the
   Jetson, and installs the `go2_launcher` systemd service. sudo asks for the
   Jetson's password. The launcher starts on every boot.
2. Unplug. With the robot lying down in a clear area, **hold L1 + R1 for 1 s**.
   The launcher (`go2_deploy/launcher.py`) only listens to the remote, and
   starts `go2_deploy.deploy` in the tmux session `go2_deploy`. About 20 s
   later the robot stands up: that's the sign it worked.
3. From there it's the normal RC flow: `A` runs the policy, `B` holds, `X` is
   the e-stop. L1 + R1 while it's already running does nothing.
4. **Hold L2 + R2 for 1 s to stop.** The launcher signals `go2_deploy`, which
   runs the same e-stop as `X` (damp, lie down, stand back up) and then exits,
   leaving the robot standing under Unitree's controller. In `RECOVERY` it
   just exits. `tmux kill-session -t go2_deploy` does the same. If the script
   is still running after 60 s, the launcher kills it and stands the robot up
   through sport mode. L1 + R1 starts a fresh run afterwards.
5. Back on the cable, `--pull_logs` as usual. To switch policy, stop with
   L2 + R2 and `--install` the new bundle.

Tuning mid-run over the cable: `ssh unitree@192.168.123.18`, then
`tmux attach -t go2_deploy` for the script's output and the keyboard controls
below. Detach with `Ctrl+b d`; the run keeps going. Debug the launcher with
`journalctl -u go2_launcher -f`.

## Known risks

- **Deploy process dies in `CUSTOM_CTRL`/`INTERMEDIATE`.** If the Python
  process exits outright (OOM, kill, Jetson crash), `LowCmd_` stops and the
  RC's X can no longer reach our code, because the e-stop is implemented in
  this process. Exceptions inside the control loop are caught by
  `RecurrentThread` and do not cause this. Current mitigations: run in tmux
  (an SSH drop does not kill it), and test hung or in a harness first.
  Candidate fixes: a supervisor that publishes damping `LowCmd_` when the
  process exits, or a separate minimal damping watchdog process that
  watches for `LowCmd_` going stale.

## Remote controls

- Switch modes
    - Enter `EMERGENCY_STOP`: `X`
    - Enter `INTERMEDIATE`: `B`
    - Enter `CUSTOM_CTRL`: `A`
- Start the script (hold 1 s): `L1 + R1` (needs `--install`)
- Stop the script: e-stop, stand back up, exit (hold 1 s): `L2 + R2` (needs `--install`)
- Disable/enable ABXY buttons: `F1`
- Increase kp by 10%: `Up` (below the left joystick)
- Decrease kp by 10%: `Down`
- Increase kd by 10%: `Right`
- Decrease kd by 10%: `Left`

## Keyboard controls
Type the following letters in the terminal:

- Switch modes
    - Enter `EMERGENCY_STOP`: `<enter key>`
    - Enter `INTERMEDIATE`: `q`
    - Enter `CUSTOM_CTRL`: `c`
- Increase kp by 10%: `i`
- Decrease kp by 10%: `k`
- Increase kd by 10%: `l`
- Decrease kd by 10%: `j`

## Something went wrong

- `deploy.py` is printing errors in the terminal
    - Make sure the robot is either lying down, or standing up while in sport mode, and exit the script in the terminal.
- The robot is shaking violently when running a custom policy
    - In your `CustomConfig` subclass, make sure `obs_vector` (including its order), `DeployScaling` and `default_dof_pos` match the run's saved config in `logs/<task>/<run>/files/gym/envs/`. Also make sure you are running the correct policy (check `provenance.run_dir` in the bundle's `deploy_meta.json`).
