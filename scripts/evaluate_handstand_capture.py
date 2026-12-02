"""Score matched standing-start handstand checkpoints in MuJoCo CPU."""

import argparse
import json
from pathlib import Path

import torch

import gym.envs  # noqa: F401
from gym.utils.task_registry import task_registry
from learning.modules.actor import Actor


@torch.no_grad()
def evaluate(actor, seed, friction, push_speed):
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
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env(
        "go2handstand", cfg, device="cpu", headless=True, backend="mujoco"
    )
    peak = 0.0
    pushed = False
    try:
        env._backend.set_contact_friction(torch.tensor([0]), torch.tensor([friction]))
        # The measured simulation disturbance is scheduled by the experiment.
        env._push_step.fill_(-1)
        for _ in range(round(cfg.env.episode_length_s / env.dt)):
            gravity = env.projected_gravity[0, 0].item()
            front_load = env._handstand_loads()[0, :2].min().item()
            if push_speed and not pushed and gravity > 0.94 and front_load > 0.1:
                # Push laterally in the base frame, then convert to the world frame.
                from gym.utils.torch_quat import quat_apply

                local_delta = env.root_states.new_tensor([[0, push_speed, 0]])
                env.root_states[:, 7:10] += quat_apply(env.base_quat, local_delta)
                env._backend.set_all_root_states()
                pushed = True
            env.set_states(
                train.actor.actions,
                actor.act_inference(env.get_states(train.actor.obs)),
            )
            env.step()
            pitch = torch.rad2deg(torch.asin(env.projected_gravity[0, 0].clamp(-1, 1)))
            peak = max(peak, pitch.item())
            if env.terminated[0] or env.timed_out[0]:
                break
        return {
            "seed": seed,
            "friction": friction,
            "peak_pitch_deg": peak,
            "longest_hold_s": float(env._best_hold[0]),
            "push_speed_m_s": push_speed,
            "push_applied": pushed,
            "terminated": bool(env.terminated[0]),
        }
    finally:
        env._backend.close()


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
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    _, train = task_registry.get_cfgs("go2handstand")
    actor = Actor(
        42,
        12,
        train.actor.hidden_dims,
        activation=train.actor.activation,
        normalize_obs=train.actor.normalize_obs,
    ).eval()
    actor.load_state_dict(checkpoint["actor_state_dict"])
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
