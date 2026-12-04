"""Handstand rewards distinguish support and held sequences from exploits."""

from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2handstand import Go2Handstand
from gym.envs.go2.go2handstand_config import Go2HandstandCfg, Go2HandstandRunnerCfg


def task():
    env = Go2Handstand.__new__(Go2Handstand)
    env.cfg = Go2HandstandCfg()
    env.dt = 0.01
    env.handstand_stage = torch.zeros(1)
    env._lean_time = torch.zeros(1)
    env._kick_time = torch.zeros(1)
    env.feet_indices = torch.arange(4)
    env.actuated_dof_indices = torch.arange(12)
    env._backend = SimpleNamespace(link_mass=torch.tensor([[10.0]]))
    env.contact_forces = torch.zeros(1, 4, 3)
    env.contact_forces[:, :2, 2] = 49.05
    env.projected_gravity = torch.tensor([[1.0, 0.0, 0.0]])
    env.dof_pos = torch.zeros(1, 12)
    env.dof_pos[:, [8, 11]] = -0.95
    env._rigid_body_pos = torch.zeros(1, 4, 3)
    env._rigid_body_pos[:, 2:, 2] = 0.6
    env._rigid_body_lin_vel = torch.zeros(1, 4, 3)
    env.base_lin_vel = torch.zeros(1, 3)
    env.base_ang_vel = torch.zeros(1, 3)
    return env


def test_lean_prefers_front_load_and_requires_real_support():
    env = task()
    assert env._reward_handstand_lean().item() == pytest.approx(1.0)
    env.contact_forces[:, :, 2] = 24.525
    assert env._reward_handstand_lean().item() < 0.1
    for forces in ([0, 0, 0, 0], [98.1, 0, 0, 0], [490.5, 490.5, 0, 0]):
        env.contact_forces[:, :, 2] = torch.tensor(forces)
        assert env._reward_handstand_lean().item() < 1e-4


def test_sequence_requires_continuous_lean_and_then_kick():
    env = task()
    for _ in range(5):
        env._advance_handstand_stage()
    env.projected_gravity[:] = torch.tensor([0.0, 0.0, -1.0])
    env._advance_handstand_stage()
    assert env._lean_time.item() == 0
    assert env._reward_handstand_kick().item() == 0
    assert env._reward_handstand_balance().item() == 0
    env.projected_gravity[:] = torch.tensor([1.0, 0.0, 0.0])
    for _ in range(11):
        env._advance_handstand_stage()
    assert env.handstand_stage.item() == 1
    for _ in range(5):
        env._advance_handstand_stage()
    assert env.handstand_stage.item() == 2
    assert env._reward_handstand_balance().item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "failure",
    [
        "one_front",
        "rear_contact",
        "level",
        "inverted",
        "crouched",
        "low_rear",
        "spinning",
        "falling",
    ],
)
def test_balance_rejects_bad_poses(failure):
    env = task()
    env.handstand_stage[:] = 2
    if failure == "one_front":
        env.contact_forces[:, :2, 2] = torch.tensor([98.1, 0])
    elif failure == "rear_contact":
        env.contact_forces[:, 2:, 2] = 49.05
    elif failure == "level":
        env.projected_gravity[:] = torch.tensor([0.0, 0.0, -1.0])
    elif failure == "inverted":
        env.projected_gravity[:] = torch.tensor([-1.0, 0.0, 0.0])
    elif failure == "crouched":
        env.dof_pos[:, [8, 11]] = -2.0
    elif failure == "low_rear":
        env._rigid_body_pos.zero_()
    elif failure == "spinning":
        env.base_ang_vel[:] = 4
    elif failure == "falling":
        env.base_lin_vel[:] = 1
    assert env._reward_handstand_balance().item() < 0.01


def test_kick_accepts_either_leg_but_requires_lift_and_extension():
    env = task()
    env.handstand_stage[:] = 1
    env._rigid_body_pos[:, 2, 2] = 0
    assert env._reward_handstand_kick().item() == pytest.approx(1.0)
    env.dof_pos[:, 11] = -2
    assert env._reward_handstand_kick().item() < 0.01
    env.dof_pos[:, 11] = -0.95
    env._rigid_body_pos.zero_()
    assert env._reward_handstand_kick().item() == 0


def test_mujoco_task_steps_observes_rewards_and_resets_selected_stage():
    from gym.envs.base.mujoco_cpu_backend import MuJocoCPUBackend
    from gym.utils.helpers import class_to_dict

    cfg = Go2HandstandCfg()
    cfg.env.num_envs = 2
    cfg.seed = 7
    from gym.utils.task_registry import task_registry

    task_registry.convert_frequencies_to_params(cfg, Go2HandstandRunnerCfg())
    backend = MuJocoCPUBackend()
    try:
        env = Go2Handstand(cfg, "cpu", True, backend)
        runner = Go2HandstandRunnerCfg()
        for _ in range(5):
            env.step()
        assert torch.isfinite(env.get_states(runner.actor.obs)).all()
        for name in class_to_dict(runner.critic.reward.weights):
            reward = getattr(env, "_reward_" + name)()
            assert reward.shape == (2,)
            assert torch.isfinite(reward).all()
        env.handstand_stage[:] = 2
        env._lean_time[:] = 1
        env._kick_time[:] = 1
        env._reset_idx(torch.tensor([True, False]))
        assert env.handstand_stage.tolist() == [2, 2]
        assert env._lean_time.tolist() == [0, 1]
        assert env._kick_time.tolist() == [0, 1]
    finally:
        backend.close()


def test_four_foot_profile_rewards_supported_direct_lift_after_takeoff():
    env = task()
    env.four_foot_randomization = True
    env.contact_forces[:, 2, 2] = 24.525
    assert env._reward_handstand_rear_lift().item() == 0
    env.contact_forces[:, 2, 2] = 0
    env.contact_forces[:, 1, 2] = 0
    assert env._reward_handstand_rear_lift().item() == 0
    env.contact_forces[:, 1, 2] = 49.05
    assert env._reward_handstand_rear_lift().item() == pytest.approx(1)
    for _ in range(5):
        env._advance_handstand_stage()
    assert env.handstand_stage.item() == 2


def test_capture_reward_prefers_calm_bilateral_support_near_upright():
    env = task()
    steady = env._reward_handstand_capture().item()
    assert steady == pytest.approx(1.0)
    env.base_ang_vel[0, 0] = 1.0
    assert env._reward_handstand_capture().item() < 0.1
    env.base_ang_vel.zero_()
    env.contact_forces[:, 1, 2] = 0
    assert env._reward_handstand_capture().item() == 0
    env.contact_forces[:, 1, 2] = 49.05
    env.contact_forces[:, 2, 2] = 10
    assert env._reward_handstand_capture().item() == 0


def quiet_catch_task():
    env = task()
    env.num_envs = 1
    env.num_dof = 12
    env.device = "cpu"
    env.cfg.robustness.quiet_catch = True
    env.root_states = torch.zeros(1, 13)
    env.env_origins = torch.tensor([[2.0, 3.0, 0.0]])
    env.dof_vel = torch.zeros(1, 12)
    env.dof_pos_target = torch.zeros(1, 12)
    env._applied_target = torch.zeros_like(env.dof_pos_target)
    env._hold_time = torch.zeros(1)
    env._primary_reset = torch.ones(1, dtype=torch.bool)
    env._reset_stage = torch.zeros(1)
    env.episode_length_buf = torch.tensor([10])
    env.terminated = torch.zeros(1, dtype=torch.bool)
    env.timed_out = torch.zeros(1, dtype=torch.bool)
    env._init_quiet_catch()
    return env


def test_quiet_catch_rewards_bilateral_support_and_pays_bonus_once():
    env = quiet_catch_task()
    rewards = []
    for _ in range(12):
        env._score_quiet_catch()
        rewards.append(env._reward_handstand_quiet_catch().item())
    assert rewards[:11] == pytest.approx([1.0] * 11)
    assert rewards[-1] == pytest.approx(101.0)
    assert env.catch_pairs_buffered == 1

    env.contact_forces[:, 2:, 2] = 10.0
    env._score_quiet_catch()
    assert env._reward_handstand_quiet_catch().item() == 0
    assert env._catch_time.item() == 0
    env.contact_forces[:, 2:, 2] = 0.0
    for _ in range(12):
        env._score_quiet_catch()
        assert env._reward_handstand_quiet_catch().item() == pytest.approx(1.0)
    assert env.catch_pairs_buffered == 1


def test_catch_replay_preserves_geometry_and_cannot_promote(monkeypatch):
    env = quiet_catch_task()
    env.root_states[0, :3] = torch.tensor([2.2, 3.1, 0.7])
    env.root_states[0, 6] = 1.0
    env.root_states[0, 7:10] = 0.5
    env.dof_vel.fill_(0.8)
    env._applied_target.fill_(0.2)
    expected = env._catch_state()
    env._previous_catch_state.copy_(expected)
    for _ in range(16):
        env._store_catch_pairs(torch.tensor([0]))
    env.root_states.zero_()
    env.dof_pos.zero_()
    env.dof_vel.zero_()
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.zeros(1))
    env._mix_catch_resets(torch.tensor([True]))
    assert env.catch_replay_resets == 1
    assert env._catch_replay.item() and not env._primary_reset.item()
    torch.testing.assert_close(env.root_states[:, :7], expected[:, :7])
    torch.testing.assert_close(env.dof_pos, expected[:, 13:25])
    torch.testing.assert_close(env._catch_reset_target, expected[:, -12:])
    assert (env.dof_vel - 0.8).abs().max().item() <= 0.101
    env._catch_recorded.zero_()
    env._score_quiet_catch()
    assert env.catch_pairs_buffered == 16
