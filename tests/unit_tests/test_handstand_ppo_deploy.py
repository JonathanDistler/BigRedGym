"""Check the registered PPO task's deployment interface without a robot."""

from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.state import State
from go2_deploy.utility.deploy_utility import QGYM_TO_UNITREE_JOINT_IDX, lowstate_to_obs
from go2_deploy.utility.import_custom_impl import load_custom_impl
from gym.envs.go2.go2handstand_config import Go2HandstandRunnerCfg


def test_ppo_handstand_observes_sensor_state_and_limits_the_first_applied_action(
    monkeypatch,
):
    impl = load_custom_impl("go2handstand")
    cfg = DeployConfig(impl)
    assert cfg.obs_vector == Go2HandstandRunnerCfg.actor.obs
    assert cfg.ctrl_freq == 100 and not cfg.exp_moving_avg
    assert cfg.obs_dim() == 42
    controller = SimpleNamespace(
        cfg=cfg,
        obs_vec_size=cfg.obs_dim(),
        last_action=torch.zeros((2, 12)),
        last_action_lock=Lock(),
        last_lowstate_received_time=1.0,
        lowstate_clock=lambda: 1.0,
        _state=State.INTERMEDIATE,
        **impl.get_custom_buffers_dict(),
    )
    monkeypatch.setenv("GO2_HANDSTAND_PPO_HARDWARE_CONFIRMED", "1")
    impl.initialize_controller(controller)

    nominal_wire = cfg.default_dof_pos[QGYM_TO_UNITREE_JOINT_IDX]
    msg = SimpleNamespace(
        tick=100,
        motor_state=[SimpleNamespace(q=float(q), dq=0.0) for q in nominal_wire],
        imu_state=SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=[0.0] * 3),
    )
    obs = lowstate_to_obs(controller, msg)
    expected = torch.zeros_like(obs)
    expected[5] = -1
    torch.testing.assert_close(obs, expected)
    with pytest.raises(ValueError, match="advancing"):
        lowstate_to_obs(controller, msg)

    controller._state = State.CUSTOM_CTRL
    with pytest.raises(ValueError, match="intermediate hold"):
        impl.bound_command(controller, torch.ones(12))
    hold = SimpleNamespace(
        motor_cmd=[SimpleNamespace(q=float(q)) for q in nominal_wire]
    )
    impl.on_command_sent(controller, hold, True, 1.0)
    target = impl.bound_command(controller, torch.ones(12))
    assert torch.all(target >= cfg.default_dof_pos)
    assert torch.all(
        (target - cfg.default_dof_pos).abs() <= controller.ppo_handstand_slew + 1e-6
    )
    with pytest.raises(ValueError, match="publication failed"):
        impl.on_command_sent(controller, hold, False, 1.0)
