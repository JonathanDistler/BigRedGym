"""Deploy the actor produced by the registered Go2 handstand PPO task."""

import math
import os

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.custom_implementation.go2handstand import JOINTS, SPEED, build_fk_model
from go2_deploy.utility import deploy_utility
from gym import GYM_ROOT_DIR
from gym.envs.base.urdf_limits import parse_urdf_limits
from gym.envs.go2.go2handstand_config import Go2HandstandCfg, Go2HandstandRunnerCfg


class PPOHandstandDeployConfig(CustomConfig):
    task_name = "go2handstand"
    one_press_start = fixed_gains = True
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

    @staticmethod
    def _maneuver_buffers():
        return {
            "ppo_handstand_previous_target": None,
            "ppo_handstand_sample_time": None,
            "ppo_handstand_last_tick": None,
            "ppo_handstand_start_time": None,
            "ppo_handstand_start_position": None,
            "ppo_handstand_stable_since": None,
            "ppo_handstand_crouch_bias": None,
            "ppo_handstand_last_prepare": None,
            "ppo_handstand_phase": "idle",
            "ppo_handstand_active": False,
            "ppo_handstand_snapshot_age_ms": None,
            "ppo_handstand_prewrite_age_ms": None,
            "ppo_handstand_inference_ms": None,
        }

    def reset_maneuver(self, controller):
        for name, value in self._maneuver_buffers().items():
            setattr(controller, name, value)

    def begin_maneuver(self, controller, msg):
        self.reset_maneuver(controller)
        try:
            self._validate_snapshot_and_get_gyro(controller, msg)
            self._require_starting_stance(controller)
        finally:
            self.reset_maneuver(controller)

    def get_custom_buffers_dict(self):
        return self._maneuver_buffers()

    def initialize_controller(self, controller):
        if os.environ.get("GO2_HANDSTAND_PPO_HARDWARE_CONFIRMED") != "1":
            raise ValueError(
                "Staff hardware validation is required before PPO deployment"
            )
        if controller.cfg.ctrl_freq != Go2HandstandCfg.control.ctrl_frequency:
            raise ValueError("PPO handstand requires the training control frequency")
        model = build_fk_model()
        controller.ppo_handstand_bounds = torch.tensor(
            model.jnt_range[[model.joint(name).id for name in JOINTS]]
        )
        controller.ppo_handstand_slew = torch.tensor(
            0.7 * SPEED / controller.cfg.ctrl_freq
        )
        limits = parse_urdf_limits(
            Go2HandstandCfg.asset.file.format(GYM_ROOT_DIR=GYM_ROOT_DIR)
        )
        controller.ppo_handstand_effort = torch.tensor(
            [limits[joint][0] for joint in JOINTS]
        )

    def update_custom_buffers(self, controller, t):
        pass

    def get_custom_obs_pieces(self):
        return {
            "base_ang_vel": self._validate_snapshot_and_get_gyro,
            "dof_pos_obs": lambda c, msg: (
                c.ppo_handstand_measured_position - c.cfg.default_dof_pos
            ),
            "dof_vel": lambda c, msg: c.ppo_handstand_measured_velocity,
            "dof_pos_target": self._previous_offset,
        }

    @staticmethod
    def _previous_offset(controller, msg):
        target = controller.ppo_handstand_previous_target
        if target is None:
            return torch.zeros_like(controller.cfg.default_dof_pos)
        return target - controller.cfg.default_dof_pos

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
        controller.ppo_handstand_snapshot_age_ms = (now - sample_time) * 1000
        controller.ppo_handstand_upright = (
            abs(2 * (quat[1] * quat[3] - quat[0] * quat[2])) < 0.25
            and abs(2 * (quat[2] * quat[3] + quat[0] * quat[1])) < 0.25
            and 1 - 2 * (quat[1] ** 2 + quat[2] ** 2) > 0.9
        )
        controller.ppo_handstand_last_tick = tick
        return gyro

    @staticmethod
    def _phase(controller, phase):
        if controller.ppo_handstand_phase != phase:
            print(f"PPO handstand phase: {phase}")
            controller.ppo_handstand_phase = phase

    @staticmethod
    def _require_starting_stance(controller):
        position = controller.ppo_handstand_measured_position
        low, high = controller.ppo_handstand_bounds.T
        if not controller.ppo_handstand_upright or torch.any(
            (position < low) | (position > high)
        ):
            raise ValueError(
                "PPO handstand startup requires an upright, in-range stance"
            )

    def prepare_action(self, controller):
        if controller.ppo_handstand_active:
            return None
        now = controller.lowstate_clock()
        position = controller.ppo_handstand_measured_position
        speed = controller.ppo_handstand_measured_velocity.abs().max().item()
        previous = controller.ppo_handstand_previous_target
        self._require_starting_stance(controller)
        if controller.ppo_handstand_start_time is None:
            controller.ppo_handstand_start_time = now
            controller.ppo_handstand_start_position = position
        elapsed = now - controller.ppo_handstand_start_time
        if elapsed > 5.0:
            raise ValueError(
                "PPO handstand startup could not establish a stationary crouch"
            )
        start = controller.ppo_handstand_start_position
        nominal = controller.cfg.default_dof_pos
        crouch = nominal + nominal.new_tensor([0, 0.06, -0.12] * 4)
        fraction = max(0.0, min(1.0, (elapsed - 0.2) / 0.8))
        if fraction < 1.0:
            self._phase(controller, "settling" if fraction == 0 else "crouching")
            weight = fraction**2 * (3 - 2 * fraction)
            return torch.lerp(start, crouch, weight) - nominal
        error = crouch - position
        # Correct load-induced droop without changing the policy's PD gains.
        last_prepare = controller.ppo_handstand_last_prepare
        dt = 0.0 if last_prepare is None else min(max(now - last_prepare, 0), 0.02)
        controller.ppo_handstand_last_prepare = now
        bias = controller.ppo_handstand_crouch_bias
        if bias is None:
            bias = torch.zeros_like(crouch)
        bias = (bias + 3 * error * dt).clamp(-0.5, 0.5)
        controller.ppo_handstand_crouch_bias = bias
        low, high = controller.ppo_handstand_bounds.T
        target = (crouch + bias).clamp(low, high).float()
        tracking = error.abs().max().item()
        target_reached = previous is not None and (previous - target).abs().max() < 0.01
        stable = speed <= 0.2 and tracking <= 0.15 and target_reached
        if not stable:
            controller.ppo_handstand_stable_since = None
        elif controller.ppo_handstand_stable_since is None:
            controller.ppo_handstand_stable_since = now
        if (
            controller.ppo_handstand_stable_since is not None
            and now - controller.ppo_handstand_stable_since >= 0.25
        ):
            self._phase(controller, "launch")
            return None
        self._phase(controller, "stabilizing crouch")
        return target - nominal

    def validate_publication(self, controller):
        age = controller.lowstate_clock() - controller.ppo_handstand_sample_time
        controller.ppo_handstand_prewrite_age_ms = 1000 * age
        if not 0 <= age <= 0.015:
            raise deploy_utility.ObservationDeadlineExceeded(
                f"PPO observation age {age * 1000:.2f} ms before publication"
            )

    @staticmethod
    def command_gains(controller):
        if controller.ppo_handstand_phase in ("launch", "policy"):
            return controller.cfg.kp, controller.cfg.kd
        return 60.0, 5.0

    def bound_command(self, controller, offset, kp_mult=1.0, kd_mult=1.0):
        if kp_mult != 1.0 or kd_mult != 1.0:
            raise ValueError("PPO handstand requires the training gains")
        target = offset + controller.cfg.default_dof_pos
        if not torch.isfinite(target).all():
            raise ValueError("PPO handstand produced a nonfinite target")
        low, high = controller.ppo_handstand_bounds.T
        previous = controller.ppo_handstand_previous_target
        if previous is None:
            previous = controller.ppo_handstand_measured_position
        slew = controller.ppo_handstand_slew
        low = torch.maximum(low, previous - slew)
        high = torch.minimum(high, previous + slew)
        kp, kd = self.command_gains(controller)
        center = (
            controller.ppo_handstand_measured_position
            + kd / kp * controller.ppo_handstand_measured_velocity
        )
        radius = controller.ppo_handstand_effort / kp
        low, high = (
            torch.maximum(low, center - radius),
            torch.minimum(high, center + radius),
        )
        if torch.any(low > high):
            raise ValueError("PPO command has no target within slew and effort limits")
        return target.clamp(low, high).float()

    def on_command_sent(self, controller, command, accepted, t):
        if accepted is not True:
            raise ValueError("PPO handstand command publication failed")
        target = torch.tensor([motor.q for motor in command.motor_cmd[:12]])
        target = target[deploy_utility.UNITREE_TO_QGYM_JOINT_IDX]
        controller.ppo_handstand_previous_target = target
        if controller.ppo_handstand_phase == "launch":
            controller.ppo_handstand_active = True
            self._phase(controller, "policy")
        with controller.last_action_lock:
            controller.last_action[0] = target - controller.cfg.default_dof_pos

    @staticmethod
    def record_inference_duration(controller, elapsed):
        controller.ppo_handstand_inference_ms = elapsed * 1000

    def runtime_status(self, controller):
        return {
            "phase": controller.ppo_handstand_phase,
            "selected_lowstate_age_ms": controller.ppo_handstand_snapshot_age_ms,
            "prewrite_lowstate_age_ms": controller.ppo_handstand_prewrite_age_ms,
            "policy_inference_ms": controller.ppo_handstand_inference_ms,
        }
