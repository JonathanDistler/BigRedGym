"""Deploy the actor produced by the registered Go2 handstand PPO task."""

import math
import os

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.custom_implementation.go2handstand import JOINTS, SPEED, build_fk_model
from go2_deploy.state import State
from go2_deploy.utility import deploy_utility
from gym.envs.go2.go2handstand_config import Go2HandstandCfg, Go2HandstandRunnerCfg


class PPOHandstandDeployConfig(CustomConfig):
    task_name = "go2handstand"
    require_intermediate = fixed_gains = True
    obs_vector = list(Go2HandstandRunnerCfg.actor.obs)
    custom_obs_sizes = {}
    default_dof_pos = [
        Go2HandstandCfg.init_state.default_joint_angles[joint]
        for joint in ("hip", "thigh", "calf")
    ] * 4

    class DeployScaling(Go2HandstandCfg.scaling):
        pass

    def configure_deploy(self, cfg):
        cfg.kp = Go2HandstandCfg.control.stiffness["hip"]
        cfg.kd = Go2HandstandCfg.control.damping["hip"]
        cfg.ctrl_freq = Go2HandstandCfg.control.ctrl_frequency
        cfg.exp_moving_avg = False
        cfg.command_limits = dict.fromkeys(cfg.command_limits, 0.0)

    def validate_training_config(self, cfg, env, train_cfg):
        if list(train_cfg.actor.obs) != cfg.obs_vector or list(
            train_cfg.actor.actions
        ) != ["dof_pos_target"]:
            raise ValueError("Run observation or action layout differs from deployment")
        if not torch.equal(env.default_dof_pos[0], cfg.default_dof_pos):
            raise ValueError("Run nominal joint posture differs from deployment")
        for name in cfg.obs_vector:
            expected = torch.as_tensor(getattr(cfg.DeployScaling, name, 1.0))
            if not torch.equal(torch.as_tensor(env.scales.get(name, 1.0)), expected):
                raise ValueError(f"Run observation scale differs for {name}")
        scale = torch.as_tensor(cfg.DeployScaling.dof_pos_target)
        if not torch.equal(torch.as_tensor(env.scales["dof_pos_target"]), scale):
            raise ValueError("Run action scale differs from deployment")
        control = env.cfg.control
        if control.ctrl_frequency != cfg.ctrl_freq or any(
            control.stiffness[joint] != cfg.kp or control.damping[joint] != cfg.kd
            for joint in ("hip", "thigh", "calf")
        ):
            raise ValueError("Run control frequency or gains differ from deployment")

    def get_custom_buffers_dict(self):
        return {
            "ppo_handstand_previous_target": None,
            "ppo_handstand_sample_time": None,
            "ppo_handstand_last_tick": None,
            "ppo_handstand_measured_position": None,
            "ppo_handstand_measured_velocity": None,
            "ppo_handstand_active": False,
        }

    def initialize_controller(self, controller):
        if os.environ.get("GO2_HANDSTAND_PPO_HARDWARE_CONFIRMED") != "1":
            raise ValueError(
                "Staff hardware validation is required before PPO deployment"
            )
        model = build_fk_model()
        controller.ppo_handstand_bounds = torch.tensor(
            model.jnt_range[[model.joint(name).id for name in JOINTS]]
        )
        controller.ppo_handstand_slew = torch.tensor(
            0.7 * SPEED / controller.cfg.ctrl_freq
        )

    def update_custom_buffers(self, controller, t):
        pass

    def get_custom_obs_pieces(self):
        return {"base_ang_vel": self._validate_snapshot_and_get_gyro}

    def _validate_snapshot_and_get_gyro(self, controller, msg):
        now = controller.lowstate_clock()
        sample_time = controller.last_lowstate_received_time
        if msg is None or sample_time is None or not 0 <= now - sample_time <= 0.015:
            raise ValueError("PPO handstand requires fresh LowState")
        tick = int(msg.tick)
        last_tick = controller.ppo_handstand_last_tick
        if not 0 <= tick < 2**32 or (
            last_tick is not None and not 0 < (tick - last_tick) % 2**32 < 2**31
        ):
            raise ValueError("PPO handstand requires advancing LowState ticks")
        gyro = deploy_utility._get_obs_base_ang_vel(controller, msg)
        quat = torch.tensor(msg.imu_state.quaternion)
        if not torch.isfinite(gyro).all() or not math.isclose(
            quat.norm().item(), 1.0, abs_tol=0.01
        ):
            raise ValueError("PPO handstand requires valid IMU observations")
        position = (
            deploy_utility._get_obs_dof_pos_obs(controller, msg)
            + controller.cfg.default_dof_pos
        )
        velocity = deploy_utility._get_obs_dof_vel(controller, msg)
        if not torch.isfinite(position).all() or not torch.isfinite(velocity).all():
            raise ValueError("PPO handstand requires finite joint telemetry")
        controller.ppo_handstand_measured_position = position
        controller.ppo_handstand_measured_velocity = velocity
        controller.ppo_handstand_sample_time = sample_time
        controller.ppo_handstand_last_tick = tick
        return gyro

    def bound_command(self, controller, offset, kp_mult=1.0, kd_mult=1.0):
        now = controller.lowstate_clock()
        sample_time = controller.ppo_handstand_sample_time
        if sample_time is None or not 0 <= now - sample_time <= 0.015:
            raise ValueError("PPO handstand observation expired before publication")
        if kp_mult != 1.0 or kd_mult != 1.0:
            raise ValueError("PPO handstand requires the training gains")
        target = offset + controller.cfg.default_dof_pos
        if not torch.isfinite(target).all():
            raise ValueError("PPO handstand produced a nonfinite target")
        low, high = controller.ppo_handstand_bounds.T
        active = controller._state == State.CUSTOM_CTRL
        previous = controller.ppo_handstand_previous_target
        if active:
            if previous is None:
                raise ValueError("PPO handstand requires a published intermediate hold")
            if not controller.ppo_handstand_active and (
                (controller.ppo_handstand_measured_position - previous).abs().max()
                > 0.15
                or controller.ppo_handstand_measured_velocity.abs().max() > 0.2
            ):
                raise ValueError("PPO handstand activation requires stationary hold")
            slew = controller.ppo_handstand_slew
            low = torch.maximum(low, previous - slew)
            high = torch.minimum(high, previous + slew)
        elif torch.any((target < low) | (target > high)):
            raise ValueError("PPO handstand hold is outside the model joint limits")
        controller.ppo_handstand_active = active
        return target.clamp(low, high).float()

    def on_command_sent(self, controller, command, accepted, t):
        if accepted is not True:
            raise ValueError("PPO handstand command publication failed")
        target = torch.tensor([motor.q for motor in command.motor_cmd[:12]])
        target = target[deploy_utility.UNITREE_TO_QGYM_JOINT_IDX]
        controller.ppo_handstand_previous_target = target
        with controller.last_action_lock:
            controller.last_action[0] = target - controller.cfg.default_dof_pos
