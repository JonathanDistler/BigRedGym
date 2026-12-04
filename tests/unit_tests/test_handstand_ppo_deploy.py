"""Check the registered PPO task's deployment interface without a robot."""

from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility.deploy_utility import (
    ObservationDeadlineExceeded,
    QGYM_TO_UNITREE_JOINT_IDX,
    lowstate_to_obs,
)
from go2_deploy.utility.import_custom_impl import load_custom_impl
from gym.envs.go2.go2handstand_config import Go2HandstandRunnerCfg


@pytest.fixture
def runner(monkeypatch):
    impl = load_custom_impl("go2handstand")
    cfg = DeployConfig(impl)
    clock = [1.0]
    controller = SimpleNamespace(
        cfg=cfg,
        obs_vec_size=cfg.obs_dim(),
        last_action=torch.zeros((2, 12)),
        last_action_lock=Lock(),
        lowstate_clock=lambda: clock[0],
        **impl.get_custom_buffers_dict(),
    )
    monkeypatch.delenv("GO2_HANDSTAND_PPO_HARDWARE_CONFIRMED", raising=False)
    impl.initialize_controller(controller)

    def observe(t, position=cfg.default_dof_pos, speed=0):
        clock[0] = t
        controller.last_lowstate_received_time = t
        msg = SimpleNamespace(
            tick=round(t * 1000),
            motor_state=[
                SimpleNamespace(q=float(q), dq=float(speed))
                for q in position[QGYM_TO_UNITREE_JOINT_IDX]
            ],
            imu_state=SimpleNamespace(
                quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=[0.0] * 3
            ),
        )
        return lowstate_to_obs(controller, msg)

    def publish(offset):
        target = impl.bound_command(controller, offset)
        cmd = SimpleNamespace(
            motor_cmd=[
                SimpleNamespace(q=float(q)) for q in target[QGYM_TO_UNITREE_JOINT_IDX]
            ]
        )
        impl.validate_publication(controller)
        impl.on_command_sent(controller, cmd, True, clock[0])
        return target

    return impl, controller, clock, observe, publish


def test_one_press_sequence_waits_for_crouch_and_an_acknowledged_launch(runner):
    impl, c, _, observe, publish = runner
    cfg = c.cfg
    assert impl.one_press_start
    assert cfg.obs_vector == Go2HandstandRunnerCfg.actor.obs
    assert cfg.ctrl_freq == 100 and not cfg.exp_moving_avg
    obs = observe(1.0)
    expected = torch.zeros(42)
    expected[5] = -1
    torch.testing.assert_close(obs, expected)
    hold = publish(impl.prepare_action(c))
    assert c.ppo_handstand_phase == "settling"
    assert impl.command_gains(c) == (60.0, 5.0)
    torch.testing.assert_close(hold, cfg.default_dof_pos)
    target = hold
    for tick in range(101, 201):
        observe(tick / 100, target)
        target = publish(impl.prepare_action(c))
    assert c.ppo_handstand_phase == "stabilizing crouch"
    crouch = cfg.default_dof_pos + torch.tensor([0, 0.06, -0.12] * 4)
    torch.testing.assert_close(target, crouch)

    observe(2.2, crouch, speed=0.3)
    assert impl.prepare_action(c) is not None
    observe(2.3, crouch)
    assert impl.prepare_action(c) is not None
    observe(2.56, crouch)
    assert impl.prepare_action(c) is None
    assert c.ppo_handstand_phase == "launch"
    assert impl.command_gains(c) == (cfg.kp, cfg.kd)
    assert not c.ppo_handstand_active
    target = publish(torch.ones(12))
    assert c.ppo_handstand_active
    assert c.ppo_handstand_phase == "policy"
    assert torch.all((target - crouch).abs() <= c.ppo_handstand_slew + 1e-6)
    impl.reset_maneuver(c)
    assert not c.ppo_handstand_active and c.ppo_handstand_previous_target is None


def test_stale_or_unsettled_maneuver_cannot_launch(runner):
    impl, c, clock, observe, publish = runner
    observe(1.0)
    publish(impl.prepare_action(c))
    with pytest.raises(ValueError, match="advancing"):
        observe(1.0)
    clock[0] = 1.016
    with pytest.raises(ObservationDeadlineExceeded, match="before publication"):
        impl.validate_publication(c)
    observe(6.01, speed=0.4)
    with pytest.raises(ValueError, match="stationary crouch"):
        impl.prepare_action(c)
