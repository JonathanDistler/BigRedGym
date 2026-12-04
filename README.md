# Installation

Clone the repo:

```git clone https://github.com/LampLighterLab/BigRedGym.git```

Then, enter the BigRedGym folder.

Create the venv using uv:

```uv sync --frozen```

Note: you will need to use the ```--frozen``` flag every time you run a python script in this repo when the optional VSim wheel or Unitree SDK checkout is absent. example: ```uv run --frozen scripts/train.py --task=go2trot  --device=cuda:0 --headless --max_iterations=300```

## VS Code debugger

After `uv sync --frozen`, open the repository folder in VS Code with the Microsoft
Python and Python Debugger extensions installed. Select **Train Go2 (viewer)** in
Run and Debug, then press **F5**.

The shared [.vscode/launch.json](.vscode/launch.json) selects `.venv/bin/python`
on Linux, `.venv/Scripts/python.exe` on Windows, and `.venv/bin/mjpython` on macOS.
Edit the single `args` list to change the task, device, environment count, or
other CLI options. macOS users who encounter the library-loading error should
apply the workaround below first.

## macOS

The [MuJoCo passive viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)
requires `mjpython` on macOS. Start with fewer environments than the Go2 trot
default of 4096 when running on CPU:

```sh
.venv/bin/mjpython scripts/train.py --task=go2trot --device=cpu --num_envs=16
```

If `mjpython` fails with `Library not loaded: @executable_path/../lib/libpython3.11.dylib`,
it is looking for uv's Python library relative to `.venv`. For this error, link
the existing library into `.venv/lib`, then rerun the command above:

```sh
ln -s "$(.venv/bin/python -c 'import sys; print(sys.base_prefix)')/lib/libpython3.11.dylib" .venv/lib/libpython3.11.dylib
```

This workaround is local to the virtual environment; repeat it if you recreate
`.venv` and encounter the error again.

For training without a viewer, use regular Python with `--headless`:

```sh
uv run --frozen scripts/train.py --task=go2trot --device=cpu --num_envs=16 --headless
```

# Training

To train, run ```scripts/train.py```:

```
uv run --frozen scripts/train.py --task=go2trot
```

Mandatory arguments:
```
--task: the name of your environment (go2, go2trot, mini_cheetah, etc)
```

Optional arguments:
```
--device: cpu or cuda:0 (nvidia gpu)
--backend: mujoco or vsim (most likely you will only use mujoco)
--num_envs: how many environments to run in parallel in training
--max_iterations: how many training iterations to run (typically 300-500 is sufficient for the go2)
--headless: disable the viewer window during training
--save_interval: override checkpoint interval in learning iterations
--seed: random seed for rng
--batch_size: override batch size from cfg
--experiment_name: Experiment folder under logs/ (default: task config value)
--run_name: Run label appended to the timestamp in the log folder and W&B name
--resume: Resume optimizer and model state from an existing run
--load_run: Run directory under logs/<experiment_name>/ (default: latest).
--checkpoint: Checkpoint iteration to resume (default: latest).
--original_cfg: Load environment and runner configs saved with the selected run.
```

For example, `--task go2trot --run_name tracking_trial` saves to
`logs/go2trot/<timestamp>_tracking_trial/` and uses `<timestamp>_tracking_trial`
as the W&B display name. Use `--experiment_name` to change the parent folder.

## Train the Go2 handstand from scratch

`go2handstand` is registered with the standard trainer. Its
[environment and PPO configuration](gym/envs/go2/go2handstand_config.py)
defines the observation layout, rewards, and reset curriculum. Training starts
with randomized near-handstand resets and advances toward standing resets
based on sustained front-foot balance in completed episodes.

```bash
uv run --frozen scripts/train.py --task go2handstand --backend mujoco \
  --device cuda:0 --headless --seed 4110 --disable_wandb
```

For a one-iteration CPU smoke test, use `--device cpu --num_envs 16
--max_iterations 1 --save_interval 1`. Training initializes a fresh policy
and writes checkpoints and config snapshots under `logs/go2handstand/`.

To watch a run in the MuJoCo CPU viewer, use:

```bash
uv run --frozen scripts/play.py --task go2handstand --device cpu --num_envs 1
```

Playback starts from standing and resets after a fall or timeout. Add
`--handstand_reset curriculum` to preview the curriculum level saved in the
checkpoint, or `--load_run <run-folder>` to select a specific training run.

Export the trained actor with
`uv run --frozen python scripts/export_go2_policy.py --task go2handstand --name handstand_v1`.
See [Go2 handstand course testing](README_DEPLOY.md#go2-handstand-course-testing)
for run selection, bundle loading, and supervised deployment.

### Long PPO robustness curriculum

```bash
uv run --frozen scripts/train.py --task go2handstand --handstand-robustness \
  --backend mujoco --device cuda:0 --headless --disable_wandb \
  --seed 4110 --run_name robust_noise --save_interval 100 \
  --checkpoint-backup-dir /mnt/c/Users/jonat/Downloads/Go2Training
```

Each launch creates a timestamped folder under `logs/go2handstand/`. The
example saves a checkpoint every 100 iterations and at completion. Every 500
iterations it also copies the checkpoint and the run's source snapshot to a
matching folder under the requested backup path. Substitute a writable
destination on your own machine or omit `--checkpoint-backup-dir` to keep
checkpoints in the workspace only.

The opt-in run budgets up to 6,000 PPO iterations. It keeps the 100 Hz policy
rate and integrates MuJoCo at 500 Hz. It starts near a handstand with clean
sensors, then gradually moves the reset toward standing while increasing gyro,
gravity, encoder position, and joint-velocity noise. Each episode samples fixed
sensor bias and additional PD gain variation. Later levels also repeat the
previous sensor read occasionally. Standing resets approximate the measured
MuJoCo one-button handoff, including the preparation controller's last
published target. Crouch depth and joint velocities vary around this reset.
The simulation applies the deployment joint and target slew bounds so the
actor observes the bounded previous target. The actor's previous commanded target and
the critic observations remain clean. The baseline friction and link-mass
randomization still apply.

Promotion requires successive batches with at least 70% of eligible episodes
holding the configured balance criterion for five continuous seconds. The
training reward pays once for each new nose-down pitch record with loaded
front feet, adds powered front-knee extension under load, and increases the
penalty for front-foot slip. These thresholds are
simulation training criteria. Evaluate standing starts across separate seeds
before choosing a policy for deployment.

To resume, use the same command and add `--resume --load_run <run-folder>`.
The run folder is under `logs/go2handstand/`. Curriculum progress is restored
from the saved checkpoint. For a smoke test, add `--max_iterations 1` and select
CPU with a small `--num_envs` batch.

### Four-foot-only domain randomization

```bash
uv run --frozen --extra gpu python scripts/train.py --task go2handstand \
  --handstand-four-foot --backend mujoco --device cuda:0 --num_envs 512 \
  --headless --disable_wandb --seed 4110 --run_name four_foot_dr \
  --save_interval 100
```

Every episode starts from an upright, grounded four-foot stance with varied
crouch depth, fore-aft stance length, ground position, and yaw. Success-based
progression widens friction and PD variation while retaining four-foot starts.
Hold milestones start at 0.5 seconds and progress to five seconds. A rear-lift
reward requires both front feet to be loaded while both rear feet unload and
rise during forward pitch. At the hardest level, each episode samples friction
from 0.25–1.35 and independently samples
per-joint Kp and Kd scales from 0.75–1.25 and 0.60–1.40. Proprioceptive and
ground-reaction-force (GRF) noise apply to 10% of episodes at reduced amplitude. Up to 10% of later
episodes receive one small lateral velocity disturbance. GRF is critic-only
and the physical contact rewards always use true simulator forces. Start a
fresh run because this profile adds critic inputs. To resume a run from this
profile, pass the same profile flag and add `--resume --load_run <run-folder>`.

Unitree's [public Go2 velocity policy configuration](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py)
trains locomotion in Isaac Lab, randomizes friction at simulator startup, resets
base pose, corrupts proprioception, and applies periodic pushes. This handstand
profile samples friction and PD gains per episode in MuJoCo and uses occasional
noise. Unitree's published velocity task does not describe the built-in
HandStand controller's training.

### Compare and continue capture training

```bash
uv run --frozen --extra gpu python -m scripts.continue_handstand_capture \
  --baseline /path/to/baseline.pt --stabilization /path/to/stabilization.pt
```

The script scores both inputs on the same four seeds and three friction
values. It resumes the stronger checkpoint for 300 iterations with the
reward profile associated with that input. Checkpoints are saved every 100
iterations. Reports under `capture-comparisons/` record each checkpoint's
hold times and first observed loss near upright, using fixed diagnostic
thresholds. The starting checkpoint stays eligible for selection.

If the best checkpoint holds for half a second on at least three undisturbed
trials, it is also tested with successively larger lateral velocity changes.
The evaluator applies the change after a half-second hold and checks whether
another continuous hold follows. The sweep is a simulation evaluation and
does not change the training settings.

### Handstand transfer training and validation

Use this profile for a single long PPO run from scratch. It combines
four-foot starts, the near-upright capture reward, the existing target limits,
and the staged 0.5–5 s continuous hold goals. It keeps the 42-channel actor
and the 100 Hz deployment rate. The simulator steps at 500 Hz.

```bash
uv sync --frozen --extra gpu --no-dev
uv run --frozen --extra gpu python -m scripts.train \
  --task go2handstand --handstand-transfer --backend mujoco --device cuda:0 \
  --num_envs 512 --seed 4110 --headless --disable_wandb \
  --max_iterations 6000 --run_name transfer --save_interval 100
```

For a quiet-catch experiment, add `--handstand-quiet-catch` to the transfer
command. It adds a continuous reward for low angular rates, low front-foot
slip and even front-foot loading while the rear feet are clear. The first
120 ms of continuous quiet support earns an additional one-time bonus on a
standing-start episode. `--handstand-one-shot` can be combined with this
profile to penalize rear touchdowns and falls.

The trainer records a pair of states from each qualifying standing-start
episode, one step before and at first capture. It starts sampling them
after collecting 16 pairs. About 25% of subsequent resets replay a randomly
selected state with small velocity perturbations. The remaining resets keep
the standing-start distribution. Replay episodes are excluded from curriculum
promotion and do not populate the buffer. The buffer is in memory and refills
after a resume. Check `catch/catch_pairs_buffered` and
`catch/catch_replay_resets` in the trainer metrics to confirm replay is active.

Keep the timestamped `logs/go2handstand/` run folder and its `files/` snapshot.
To continue a compatible four-foot run, append `--resume --load_run <run-folder>
--checkpoint <iteration>`. In a resume, `--max_iterations` adds to the loaded
iteration. The profile uses the same actor and critic shapes as the
four-foot capture profile.

The fresh run starts at level 0. Promotion requires two consecutive batches
with at least 70% success on the current hold target, with at least 128
eligible completed episodes per batch. Six levels increase the hold target,
ground variation, and starting roll/pitch together. The angle caps apply
independently to roll and pitch while yaw spans a full turn.

| Level | Continuous hold | Friction | Kp scale | Kd scale | Roll/pitch cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5 s | 0.45–1.11 | 0.85–1.15 | 0.76–1.24 | 0° |
| 1 | 1 s | 0.41–1.16 | 0.83–1.17 | 0.73–1.27 | 1° |
| 2 | 2 s | 0.37–1.21 | 0.81–1.19 | 0.70–1.30 | 2° |
| 3 | 3 s | 0.33–1.25 | 0.79–1.21 | 0.66–1.34 | 3° |
| 4 | 4 s | 0.29–1.30 | 0.77–1.23 | 0.63–1.37 | 4° |
| 5 | 5 s | 0.25–1.35 | 0.75–1.25 | 0.60–1.40 | 6° |

Reset leg geometry compensates for body tilt so the four feet start at a
common floor height. If the sampled pose exceeds joint limits or leg reach,
the reset uses the corresponding level-body stance. The profile samples
both shared and independent PD gain changes across episodes. About 10% of
episodes receive sensor corruption. Later levels schedule pushes in up to
10% of episodes. A push waits for 0.5 seconds of continuous hold.

Use the printed curriculum level and hold-success rate to track progress.
If training stalls, inspect takeoff, capture and sustained hold separately
before widening the ranges. Reload the full run checkpoint to continue the
curriculum state.

Generate a fixed evaluation manifest and reuse it for all candidates. Each
entry specifies a seeded four-foot stance, friction, correlated Kp/Kd scales,
sensor-noise assignment, and an optional lateral velocity disturbance.
Reports record the actual start pose and use separate counts for trials that
reach the push gate and those that recover. Use a separate manifest seed for
final evaluation if the first set is used for selecting a checkpoint.

```bash
uv run --frozen python -m scripts.handstand_domains \
  --manifest output/transfer/domains.json --seed 420042 --trials 24 \
  --checkpoint logs/go2handstand/<run-folder>/model_6000.pt \
  --report output/transfer/model_6000.json

# Independently score roll/pitch robustness with a fresh manifest path.
uv run --frozen python -m scripts.handstand_domains \
  --manifest output/transfer/tilted_domains.json --seed 420043 --trials 24 \
  --tilted-starts --checkpoint logs/go2handstand/<run-folder>/model_6000.pt \
  --report output/transfer/model_6000_tilted.json

uv run --frozen python -m scripts.export_go2_policy --task go2handstand \
  --run_name <run-folder> --checkpoint 6000 --name handstand_transfer
```

Choose a checkpoint using hold duration and recovery across domains rather
than iteration number alone. Domain evaluation starts on four feet directly.
Use the one-button startup for a separate deployment-equivalent simulation
check. See [PPO deployment](README_DEPLOY.md#export-a-fresh-ppo-run) for the
bundle and hardware bring-up. A 3.12 s hold was observed with model 4200 in
one one-button MuJoCo rollout. Neither this runbook nor simulation performance
establishes hardware transfer for a new checkpoint.

# Testing

To test your policy in simulation, run ```scripts/play.py```:

```
uv run --frozen scripts/play.py --task=go2trot
```

Mandatory arguments:
```
--task: the name of your environment (go2, go2trot, mini_cheetah, etc)
```

Optional arguments:
```
--device: cpu or cuda:0 (nvidia gpu)
--backend: mujoco or vsim (most likely you will only use mujoco)
--experiment_name: Override experiment_name (log dir is logs/<experiment_name>/...)
--load_run: Run directory under logs/<experiment_name>/ (default: latest).
--checkpoint: Checkpoint iteration to resume (default: latest).
--original_cfg: Load environment and runner configs saved with the selected run.
```

Go2Trot policies observe sine/cosine gait phase and phase frequency. To resume or
play an older checkpoint trained without these inputs, add `--original_cfg` to
use the configuration saved with that run.

The automated regression suite runs with `uv run --frozen python -m pytest -q`.
See [limitations and validation scope](genAI_skills/README_MUJOCO.md#limitations-and-validation-scope)
for what the retained tests cover.

# Note on AI-generated files
Some of the code has been worked on by an AI agent, in the case where code segments have been heavily edited by AI, the AI-generated files in [genAI_skills](genAI_skills/) may be of some value in understanding the code, especially [README_MUJOCO.md](genAI_skills/README_MUJOCO.md).
