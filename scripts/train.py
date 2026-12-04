"""Train a task using a supported Q2 physics backend.

Usage:
    uv run scripts/train.py --task pendulum [--device cpu] [--num_envs 256]
                            [--max_iterations 200] [--headless]

The selected backend is MuJoCo CPU/Warp or optional VSim.
"""

import argparse
from pathlib import Path

from gym.utils.task_registry import task_registry
from gym.utils.helpers import randomize_episode_counters, set_seed
from gym.utils.logging_and_saving import local_code_save_helper
from gym.utils.logging_and_saving import wandb_singleton


def make_train_parser():
    parser = argparse.ArgumentParser(description="Train a Q2 task")
    parser.add_argument(
        "--task", type=str, required=True, help="Task name (e.g. pendulum)"
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Torch device (cpu, cuda:0)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="mujoco",
        choices=["mujoco", "vsim"],
        help="Physics backend (vsim is CUDA-only; start via "
        "`uv run --env-file .env.vsim ...`)",
    )
    parser.add_argument(
        "--num_envs", type=int, default=None, help="Override num_envs from cfg"
    )
    parser.add_argument(
        "--max_iterations", type=int, default=None, help="Override max_iterations"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=None,
        help="Override checkpoint interval in learning iterations",
    )
    parser.add_argument(
        "--checkpoint-backup-dir",
        type=Path,
        help="Mirror PPO checkpoints and run source here every 500 iterations.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--batch_size", type=int, default=None, help="Override batch_size from cfg"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment folder under logs/ (default: task config value)",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Run label appended to the timestamp in the log folder and W&B name",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume optimizer and model state from an existing run.",
    )
    parser.add_argument(
        "--load_run",
        type=str,
        default=None,
        help="Run directory under logs/<experiment_name>/ (default: latest).",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=None,
        help="Checkpoint iteration to resume (default: latest).",
    )
    parser.add_argument(
        "--original_cfg",
        action="store_true",
        help="Load environment and runner configs saved with the selected run.",
    )
    parser.add_argument(
        "--handstand-robustness",
        action="store_true",
        help="Enable staged sensor and actuator perturbations for go2handstand",
    )
    parser.add_argument(
        "--handstand-four-foot",
        action="store_true",
        help="Train standing-only handstands with friction and PD randomization.",
    )
    parser.add_argument(
        "--handstand-capture-reward",
        action="store_true",
        help="Reward near-upright stabilization in four-foot PPO training.",
    )
    parser.add_argument(
        "--handstand-transfer",
        action="store_true",
        help="Train four-foot capture with progressive simulated transfer conditions.",
    )
    parser.add_argument(
        "--handstand-one-shot",
        action="store_true",
        help="Penalize rear-foot touchdowns and falls in four-foot handstand training.",
    )
    parser.add_argument(
        "--handstand-quiet-catch",
        action="store_true",
        help="Reward stable catches and replay recorded capture states during transfer.",
    )
    parser.add_argument("--headless", action="store_true", default=False)
    # wandb
    parser.add_argument("--disable_wandb", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    return parser


def get_train_args(argv=None):
    return make_train_parser().parse_args(argv)


def setup(args=None, env_cfg=None, train_cfg=None):
    if args is None:
        args = get_train_args()
    if (env_cfg is None) != (train_cfg is None):
        raise ValueError("env_cfg and train_cfg must be supplied together")

    # Register tasks (imports the task classes)
    import gym.envs  # noqa: F401 — triggers task registration

    if env_cfg is None:
        env_cfg, train_cfg = task_registry.get_cfgs(
            args.task,
            original_cfg=args.original_cfg,
            experiment_name=args.experiment_name,
            load_run=args.load_run,
        )
    elif args.original_cfg:
        raise ValueError("original_cfg cannot be combined with supplied configs")

    transfer = getattr(args, "handstand_transfer", False)
    four_foot = getattr(args, "handstand_four_foot", False) or transfer
    if getattr(args, "handstand_robustness", False) or four_foot:
        if args.task != "go2handstand":
            raise ValueError("Handstand profiles require --task go2handstand")
        env_cfg.robustness.enabled = True
        env_cfg.control.desired_sim_frequency = 500
        env_cfg.env.episode_length_s = 12
        env_cfg.handstand_curriculum.hold_seconds = 5
        env_cfg.handstand_curriculum.standing_fraction = 0.20
        train_cfg.critic.reward.weights.handstand_takeoff_progress = 2.0
        train_cfg.critic.reward.weights.handstand_front_push = 0.15
        train_cfg.critic.reward.weights.handstand_slip = 0.35
        train_cfg.runner.max_iterations = 6000

    if four_foot:
        env_cfg.robustness.four_foot_only = True
        env_cfg.handstand_curriculum.pitch_degrees = [0.0] * 6
        env_cfg.handstand_curriculum.replay_fraction = 0.0
        env_cfg.handstand_curriculum.standing_fraction = 0.0
        env_cfg.handstand_curriculum.ground_clearance = -0.0005
        env_cfg.domain_randomization.startup.contact_friction_range = (
            env_cfg.robustness.friction_range
        )
        train_cfg.critic.obs = list(train_cfg.critic.obs) + ["handstand_grf_obs"]
        train_cfg.critic.reward.weights.handstand_rear_lift = 3.0
        train_cfg.critic.reward.weights.handstand_lean = 0.35

    if transfer:
        env_cfg.robustness.transfer_enabled = True

    if getattr(args, "handstand_capture_reward", False) or transfer:
        if not four_foot:
            raise ValueError(
                "--handstand-capture-reward requires --handstand-four-foot"
            )
        train_cfg.critic.reward.weights.handstand_capture = 3.0

    one_shot = getattr(args, "handstand_one_shot", False)
    if one_shot:
        if not four_foot:
            raise ValueError("--handstand-one-shot requires four-foot or transfer training")
        env_cfg.robustness.one_shot = True
        train_cfg.critic.reward.weights.handstand_rear_touchdown = 1.0

    quiet_catch = getattr(args, "handstand_quiet_catch", False)
    if quiet_catch:
        if not transfer:
            raise ValueError("--handstand-quiet-catch requires --handstand-transfer")
        env_cfg.robustness.quiet_catch = True
        train_cfg.critic.reward.weights.handstand_quiet_catch = 1.0

    # Apply CLI overrides
    if args.num_envs is not None:
        env_cfg.env.num_envs = args.num_envs
    if args.max_iterations is not None:
        train_cfg.runner.max_iterations = args.max_iterations
    backup_dir = getattr(args, "checkpoint_backup_dir", None)
    if backup_dir is not None:
        if train_cfg.runner_class_name != "OnPolicyRunner":
            raise ValueError("Checkpoint backups require the PPO on-policy runner")
        if args.save_interval is None:
            train_cfg.runner.save_interval = 100
    if args.save_interval is not None:
        if args.save_interval <= 0:
            raise ValueError("--save_interval must be positive")
        train_cfg.runner.save_interval = args.save_interval
    if args.batch_size is not None:
        train_cfg.algorithm.batch_size = args.batch_size
    if args.seed is not None:
        train_cfg.seed = args.seed
        env_cfg.seed = args.seed
    else:
        import random

        env_cfg.seed = random.randint(0, 10000)
        train_cfg.seed = env_cfg.seed

    if args.experiment_name is not None:
        train_cfg.runner.experiment_name = args.experiment_name
    if args.run_name is not None:
        train_cfg.runner.run_name = args.run_name
    if args.resume:
        train_cfg.runner.resume = True
    if args.load_run is not None:
        train_cfg.runner.load_run = args.load_run
    if args.checkpoint is not None:
        train_cfg.runner.checkpoint = args.checkpoint

    train_cfg.runner.device = args.device

    # Compute sim_dt, decimation, discount rates
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    if one_shot:
        # The PPO runner multiplies even terminal rewards by the control timestep.
        train_cfg.critic.reward.termination_weight.termination = 8.0 / env_cfg.control.ctrl_dt
    task_registry.set_log_dir_name(train_cfg)
    if one_shot or quiet_catch:
        print(f"Checkpoints will be saved in: {train_cfg.log_dir}", flush=True)

    set_seed(env_cfg.seed)

    # wandb
    wandb_helper = wandb_singleton.WandbSingleton()
    wandb_helper.setup_wandb(env_cfg=env_cfg, train_cfg=train_cfg, args=args)

    # Build the environment using the selected backend.
    env = task_registry.make_env(
        args.task,
        env_cfg,
        device=args.device,
        headless=args.headless,
        backend=args.backend,
    )

    if not getattr(env, "four_foot_randomization", False):
        randomize_episode_counters(env)

    policy_runner = task_registry.make_alg_runner(env, train_cfg)

    local_code_save_helper.save_local_files_to_logs(
        train_cfg.log_dir,
        original_cfg_source_dir=(
            train_cfg._original_cfg_source_dir if args.original_cfg else None
        ),
    )

    if backup_dir is not None:
        path = Path(train_cfg.log_dir)
        policy_runner.checkpoint_backup_dir = (
            backup_dir.expanduser() / path.parent.name / path.name
        )

    return train_cfg, policy_runner


def train(train_cfg, policy_runner):
    wandb_helper = wandb_singleton.WandbSingleton()
    policy_runner.learn()
    wandb_helper.close_wandb()


if __name__ == "__main__":
    train_cfg, policy_runner = setup()
    train(train_cfg=train_cfg, policy_runner=policy_runner)
