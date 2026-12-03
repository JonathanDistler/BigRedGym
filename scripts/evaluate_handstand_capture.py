"""Score matched standing-start handstand checkpoints in MuJoCo CPU."""

import argparse
import json
from collections import Counter
from statistics import median
from pathlib import Path

import torch

import gym.envs  # noqa: F401
from gym.utils.task_registry import task_registry
from learning.modules.actor import Actor


@torch.no_grad()
def evaluate(actor, seed, friction, push_speed, domain=None):
    cfg, train = task_registry.get_cfgs("go2handstand")
    cfg.env.num_envs = 1
    cfg.seed = seed
    cfg.env.episode_length_s = 12
    cfg.control.desired_sim_frequency = 500
    cfg.robustness.enabled = True
    cfg.robustness.four_foot_only = True
    cfg.handstand_curriculum.pitch_degrees = [0.0] * 6
    cfg.handstand_curriculum.replay_fraction = 0.0
    cfg.handstand_curriculum.standing_fraction = 0.0
    cfg.handstand_curriculum.ground_clearance = -0.0005
    if domain is not None:
        cfg.handstand_curriculum.initial_level = 5
        cfg.robustness.transfer_enabled = domain.get("tilted_start", False)
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env(
        "go2handstand", cfg, device="cpu", headless=True, backend="mujoco"
    )
    peak = 0.0
    pushed = False
    captured = False
    first_capture_loss = None
    post_push_hold = 0.0
    try:
        env._backend.set_contact_friction(torch.tensor([0]), torch.tensor([friction]))
        if domain is not None:
            mask = torch.ones(1, dtype=torch.bool)
            for name, key in (("p_gains", "kp_scale"), ("d_gains", "kd_scale")):
                scale = env.domain_randomizer.episode_scale(name)
                env.domain_randomizer.set_episode_scale(
                    name, mask, torch.full_like(scale, domain[key])
                )
            strength = (
                cfg.robustness.four_foot_sensor_scale if domain["sensor_noise"] else 0
            )
            env._sensor_noise_level.fill_(strength)
            env._sensor_bias.normal_().mul_(strength)
            env._sensor_previous_valid.zero_()
        initial_joints = env.dof_pos[0].tolist()
        initial_base_pose = env.root_states[0, :7].tolist()
        # The measured simulation disturbance is scheduled by the experiment.
        env._push_step.fill_(-1)
        for _ in range(round(cfg.env.episode_length_s / env.dt)):
            if push_speed and not pushed and env._hold_time[0].item() + 1e-5 >= 0.5:
                env._hold_time.zero_()
                # Push laterally in the base frame, then convert to the world frame.
                from gym.utils.torch_quat import quat_apply

                local_delta = env.root_states.new_tensor([[0, push_speed, 0]])
                env.root_states[:, 7:10] += quat_apply(env.base_quat, local_delta)
                env._backend.set_all_root_states()
                pushed = True
            obs = env.get_states(train.actor.obs)
            if domain is not None and domain["sensor_noise"]:
                obs = env.corrupt_actor_observation(train.actor.obs, obs)
            env.set_states(train.actor.actions, actor.act_inference(obs))
            env.step()
            pitch = torch.rad2deg(torch.asin(env.projected_gravity[0, 0].clamp(-1, 1)))
            peak = max(peak, pitch.item())
            if pushed:
                post_push_hold = max(post_push_hold, env._hold_time[0].item())
            loads = env._handstand_loads()[0]
            clearance = env._rear_clearance()[0].min().item()
            front_loaded = loads[:2].min().item() >= 0.05
            rear_clear = clearance >= 0.1 and loads[2:].max().item() < 0.05
            if captured and first_capture_loss is None:
                if env.terminated[0]:
                    first_capture_loss = "body_contact"
                elif not front_loaded:
                    first_capture_loss = "front_support_lost"
                elif not rear_clear:
                    first_capture_loss = "rear_recontact_or_low_clearance"
                else:
                    slip = env._rigid_body_lin_vel[0, env.feet_indices[:2], :2]
                    if slip.norm(dim=1).max().item() > 0.10:
                        first_capture_loss = "front_slip"
                    elif abs(env.base_ang_vel[0, 0].item()) > 0.6:
                        first_capture_loss = "high_roll_rate"
                    elif pitch.item() < 65:
                        first_capture_loss = "lost_upright_orientation"
            captured |= pitch.item() >= 70 and front_loaded and rear_clear
            if env.terminated[0] or env.timed_out[0]:
                break
        return {
            "seed": seed,
            "initial_joints_rad": initial_joints,
            "initial_base_pose": initial_base_pose,
            "friction": friction,
            "peak_pitch_deg": peak,
            "longest_hold_s": float(env._best_hold[0]),
            "push_speed_m_s": push_speed,
            "push_applied": pushed,
            "post_push_hold_s": post_push_hold,
            "recovered_half_second": pushed and post_push_hold + 1e-5 >= 0.5,
            "near_upright_capture": captured,
            "first_capture_loss": first_capture_loss,
            "terminated": bool(env.terminated[0]),
        }
    finally:
        env._backend.close()


def load_actor(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    _, train = task_registry.get_cfgs("go2handstand")
    actor = Actor(
        42,
        12,
        train.actor.hidden_dims,
        activation=train.actor.activation,
        normalize_obs=train.actor.normalize_obs,
    ).eval()
    actor.load_state_dict(checkpoint["actor_state_dict"])
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[4110, 4111, 4112, 4113]
    )
    parser.add_argument("--friction", type=float, nargs="+", default=[0.4, 0.75, 1.1])
    parser.add_argument("--push-speed", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = load_actor(args.checkpoint)
    rows = [
        evaluate(actor, seed, friction, args.push_speed)
        for seed in args.seeds
        for friction in args.friction
    ]
    holds = [r["longest_hold_s"] for r in rows]
    summary = {
        "checkpoint": str(args.checkpoint),
        "trials": len(rows),
        "mean_hold_s": sum(holds) / len(holds),
        "best_hold_s": max(holds),
        "median_hold_s": median(holds),
        "pushes_applied": sum(row["push_applied"] for row in rows),
        "post_push_recoveries": sum(row["recovered_half_second"] for row in rows),
        "capture_loss_counts": dict(
            Counter(
                row["first_capture_loss"]
                or ("no_loss_detected" if row["near_upright_capture"] else "no_capture")
                for row in rows
            )
        ),
        "holds_at_least_half_second": sum(t + 1e-5 >= 0.5 for t in holds),
        "holds_at_least_five_seconds": sum(t + 1e-5 >= 5 for t in holds),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "trials": rows}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
