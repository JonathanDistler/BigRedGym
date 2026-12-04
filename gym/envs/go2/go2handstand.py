"""Staged front-foot handstand primitives; all positive rewards are bounded."""

import torch

from gym.envs.go2.go2 import Go2
from gym.envs.go2.handstand_curriculum import HandstandCurriculum
from gym.envs.go2.handstand_quiet_catch import HandstandQuietCatch


class Go2Handstand(HandstandQuietCatch, HandstandCurriculum, Go2):
    @property
    def handstand_stage_obs(self):
        return self.handstand_stage.unsqueeze(1) / 2

    def _init_buffers(self):
        super()._init_buffers()
        self.handstand_stage = torch.zeros(self.num_envs, device=self.device)
        self._lean_time = torch.zeros_like(self.handstand_stage)
        self._kick_time = torch.zeros_like(self.handstand_stage)
        self._init_handstand_curriculum()
        self._init_quiet_catch()
        robust = getattr(self.cfg, "robustness", None)
        self.robustness_enabled = robust is not None and robust.enabled
        self.four_foot_randomization = self.robustness_enabled and getattr(
            robust, "four_foot_only", False
        )
        self.one_shot = getattr(robust, "one_shot", False)
        if self.one_shot:
            self._lift_time = torch.zeros_like(self._lean_time)
            self._unstable_time = torch.zeros_like(self._lean_time)
            self._rear_lifted = torch.zeros_like(self._lean_time, dtype=torch.bool)
            self._rear_grounded = torch.ones_like(self._rear_lifted)
            self._rear_touchdowns = torch.zeros_like(self._lean_time, dtype=torch.long)
            self._rear_touchdown_cost = torch.zeros_like(self._lean_time)
        if self.four_foot_randomization:
            self._push_step = torch.full(
                (self.num_envs,), -1, device=self.device, dtype=torch.long
            )
        if self.robustness_enabled:
            self._takeoff_progress = torch.zeros(self.num_envs, device=self.device)
            self._takeoff_progress_reward = torch.zeros_like(self._takeoff_progress)
            self._applied_target = torch.zeros_like(self.dof_pos_target)
            self._target_slew = (
                0.7
                * self.dt
                * self.dof_vel_limits.index_select(0, self.actuated_dof_indices)
            )
            self._target_bounds = self.dof_pos_limits.index_select(
                0, self.actuated_dof_indices
            )
            self._sensor_noise_level = torch.zeros(self.num_envs, 1, device=self.device)
            self._sensor_bias = torch.zeros(self.num_envs, 30, device=self.device)
            self._sensor_previous = torch.zeros_like(self._sensor_bias)
            self._sensor_previous_valid = torch.zeros(
                self.num_envs, 1, dtype=torch.bool, device=self.device
            )

    def reset_to_handstand(self, reset_mask):
        super().reset_to_handstand(reset_mask)
        if self.quiet_catch:
            self._mix_catch_resets(reset_mask)

    def _reset_idx(self, reset_mask):
        self._record_handstand_episodes(reset_mask)
        self._reset_stage[reset_mask] = 0
        if self.quiet_catch:
            self._catch_replay[reset_mask] = False
            self._catch_recorded[reset_mask] = False
            self._catch_time[reset_mask] = 0
            self._quiet_catch_reward[reset_mask] = 0
        super()._reset_idx(reset_mask)
        self.handstand_stage[reset_mask] = self._reset_stage[reset_mask]
        self._hold_time[reset_mask] = 0
        self._best_hold[reset_mask] = 0
        self._episode_active[reset_mask] = True
        # Match PD targets to the sampled pose; avoid snapping to standing.
        target = self.dof_pos.index_select(
            1, self.actuated_dof_indices
        ) - self.default_dof_pos.index_select(1, self.actuated_dof_indices)
        if self.quiet_catch:
            replay = reset_mask & self._catch_replay
            target[replay] = self._catch_reset_target[replay]
            self._catch_bonus_paid[reset_mask] = self._catch_replay[reset_mask]
        if self.robustness_enabled:
            standing = reset_mask & (self._reset_stage == 0)
            previous = target.new_tensor(self.cfg.robustness.handoff_previous_target)
            nominal = self.default_dof_pos.index_select(1, self.actuated_dof_indices)
            if not self.four_foot_randomization:
                target[standing] = (previous - nominal)[0]
            self._applied_target[reset_mask] = target[reset_mask]
            self._takeoff_progress[reset_mask] = self.projected_gravity[
                reset_mask, 0
            ].clamp(0, 1)
            self._takeoff_progress_reward[reset_mask] = 0
        self.dof_pos_target[reset_mask] = target[reset_mask]
        self.dof_pos_history[reset_mask] = target[reset_mask].repeat(1, 3)
        self._lean_time[reset_mask] = 0
        self._kick_time[reset_mask] = 0
        if self.one_shot:
            self._lift_time[reset_mask] = 0
            self._unstable_time[reset_mask] = 0
            self._rear_lifted[reset_mask] = False
            self._rear_grounded[reset_mask] = True
            self._rear_touchdowns[reset_mask] = 0
            self._rear_touchdown_cost[reset_mask] = 0
            if self.quiet_catch:
                self._rear_lifted[reset_mask] = self._catch_replay[reset_mask]
                self._rear_grounded[reset_mask] = ~self._catch_replay[reset_mask]
        if self.robustness_enabled:
            self._reset_robustness(reset_mask)

    def _reset_robustness(self, mask):
        cfg = self.cfg.robustness
        level = cfg.noise_multiplier[self.curriculum_level]
        self._sensor_noise_level[mask] = level
        if self.four_foot_randomization:
            self._randomize_four_foot_episode(mask, level)
        self._sensor_bias[mask] = (
            torch.randn_like(self._sensor_bias[mask]) * self._sensor_noise_level[mask]
        )
        self._sensor_previous_valid[mask] = False
        if self.four_foot_randomization:
            return
        for gains in (self.p_gains, self.d_gains):
            factor = 1 + (2 * torch.rand_like(gains[mask]) - 1) * (
                level * cfg.max_gain_variation
            )
            gains[mask] *= factor

    def _randomize_four_foot_episode(self, mask, level):
        cfg = self.cfg.robustness
        ids = mask.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return
        # Narrow but nonzero variation at the entry level.
        severity = 0.60 + 0.40 * level
        low, high = cfg.friction_range
        friction = 0.75 + severity * (
            low + (high - low) * torch.rand(ids.numel(), device=self.device) - 0.75
        )
        self._backend.set_contact_friction(ids, friction)
        for name, bounds in (
            ("p_gains", cfg.kp_scale_range),
            ("d_gains", cfg.kd_scale_range),
        ):
            low, high = bounds
            size = self.domain_randomizer.episode_scale(name).shape
            draws = torch.rand(size, device=self.device)
            if getattr(cfg, "transfer_enabled", False):
                shared = torch.rand(size[0], 1, device=self.device) < 0.5
                draws = torch.where(shared, draws[:, :1], draws)
            scales = 1 + severity * (low + (high - low) * draws - 1)
            self.domain_randomizer.set_episode_scale(name, mask, scales)
        noisy = torch.rand(ids.numel(), device=self.device) < cfg.noisy_episode_fraction
        self._sensor_noise_level[ids, 0] = noisy * severity * cfg.four_foot_sensor_scale
        pushed = (
            torch.rand(ids.numel(), device=self.device)
            < cfg.push_episode_fraction * level
        )
        steps = torch.randint(
            round(2 / self.dt), round(5 / self.dt), (ids.numel(),), device=self.device
        )
        self._push_step[ids] = torch.where(pushed, steps, -1)

    @property
    def handstand_grf_obs(self):
        # Critic-only vertical load measurement. Physics and rewards retain true forces.
        loads = self._handstand_loads()
        noise = self.cfg.robustness.grf_noise_std_bw * self._sensor_noise_level
        return (loads + noise * torch.randn_like(loads)).clamp(min=0)

    def corrupt_actor_observation(self, names, observation):
        cfg = self.cfg.robustness
        if tuple(names) != (*cfg.actor_sensors, "dof_pos_target"):
            raise ValueError(
                "Robust handstand training requires the deployment observation order"
            )
        raw = torch.cat([getattr(self, sensor) for sensor in cfg.actor_sensors], dim=1)
        widths = (3, 3, 12, 12)
        rms, bias_rms, scales = [], [], []
        for name, width, noise, bias in zip(
            cfg.actor_sensors,
            widths,
            cfg.standard_deviations,
            cfg.bias_standard_deviations,
            strict=True,
        ):
            rms.extend([noise] * width)
            bias_rms.extend([bias] * width)
            scales.append(
                torch.as_tensor(self.scales.get(name, 1.0), device=raw.device).expand(
                    width
                )
            )
        corrupted = (
            raw + torch.randn_like(raw) * raw.new_tensor(rms) * self._sensor_noise_level
        )
        corrupted += self._sensor_bias * raw.new_tensor(bias_rms)
        gravity = corrupted[:, 3:6]
        corrupted[:, 3:6] = torch.nn.functional.normalize(gravity, dim=1)
        repeat = self._sensor_previous_valid & (
            torch.rand_like(self._sensor_noise_level)
            < cfg.max_repeat_probability * self._sensor_noise_level
        )
        corrupted = torch.where(repeat, self._sensor_previous, corrupted)
        self._sensor_previous.copy_(corrupted)
        self._sensor_previous_valid.fill_(True)
        scaled = corrupted / torch.cat(scales)
        sensors = torch.where(self._sensor_noise_level > 0, scaled, observation[:, :30])
        return torch.cat((sensors, observation[:, 30:]), dim=1)

    def _reward_handstand_front_push(self):
        knees = self.actuated_dof_indices[[2, 5]]
        speed = self.dof_vel[:, knees].clamp(min=0)
        work_rate = self.torques[:, [2, 5]].clamp(min=0) * speed
        loaded = self._handstand_loads()[:, :2] > 0.10
        forward = self.base_ang_vel[:, 1] > 0
        below_vertical = self.projected_gravity[:, 0] < 0.94
        return (
            (work_rate * loaded).sum(dim=1).div(40).clamp(0, 1)
            * forward
            * below_vertical
        )

    def _resample_commands(self, command_mask):
        self.commands[command_mask] = 0

    def _handstand_loads(self):
        # Layout contract: FL, FR, RL, RR. Forces are world-frame upward loads.
        weight = 9.81 * self._backend.link_mass.sum(dim=1, keepdim=True)
        return self.contact_forces[:, self.feet_indices, 2].clamp(min=0) / weight

    def _reward_handstand_lean(self):
        s = self.cfg.reward_settings
        load = self._handstand_loads()
        total = load.sum(dim=1)
        front_share = load[:, :2].sum(dim=1) / total.clamp(min=1e-6)
        share = torch.exp(-((1 - front_share) / s.lean_share_sigma).square())
        # Positive projected gravity x means nose down; don't reward a rearward lean.
        pitch = (self.projected_gravity[:, 0] / s.lean_gravity_x).clamp(0, 1)
        support = torch.exp(-((total - 1) / s.support_sigma).square())
        both = (load[:, :2].amin(dim=1) / s.min_front_load).clamp(0, 1)
        return share * pitch * support * both

    def _rear_extension(self):
        s = self.cfg.reward_settings
        joints = self.dof_pos.index_select(1, self.actuated_dof_indices)
        # -0.95 rad is inside the URDF knee limit (~89% of full reach).
        return torch.exp(
            -((joints[:, [8, 11]] - s.kick_knee_target) / s.kick_knee_sigma).square()
        )

    def _rear_clearance(self):
        feet = self._rigid_body_pos[:, self.feet_indices]
        return feet[:, 2:, 2] - feet[:, :2, 2].mean(dim=1, keepdim=True)

    def _reward_handstand_kick(self):
        s = self.cfg.reward_settings
        clearance = (self._rear_clearance() / s.kick_clearance).clamp(0, 1)
        unloaded = (1 - self._handstand_loads()[:, 2:] / s.rear_load_tolerance).clamp(
            0, 1
        )
        # Either rear leg may initiate, but extension alone on the floor cannot win.
        kick = (self._rear_extension() * clearance * unloaded).amax(dim=1)
        if getattr(self, "four_foot_randomization", False):
            return kick * (self._handstand_loads()[:, :2].amin(dim=1) / 0.15).clamp(
                0, 1
            )
        return (self.handstand_stage >= 1) * kick

    def _reward_handstand_rear_lift(self):
        load = self._handstand_loads()
        front_support = (load[:, :2].amin(dim=1) / 0.12).clamp(0, 1)
        rear_unload = (1 - load[:, 2:].amax(dim=1) / 0.18).clamp(0, 1)
        clearance = (self._rear_clearance().amin(dim=1) / 0.20).clamp(0, 1)
        forward = ((self.projected_gravity[:, 0] - 0.2) / 0.65).clamp(0, 1)
        return front_support * rear_unload * clearance * forward

    def _reward_handstand_capture(self):
        load = self._handstand_loads()
        front = load[:, :2]
        supported = ((front.amin(dim=1) - 0.05) / 0.12).clamp(0, 1)
        rear_airborne = (1 - load[:, 2:].amax(dim=1) / 0.05).clamp(0, 1)
        clearance = ((self._rear_clearance().amin(dim=1) - 0.10) / 0.20).clamp(0, 1)
        upright = ((self.projected_gravity[:, 0] - 0.86) / 0.14).clamp(0, 1)
        sharing = 2 * front.amin(dim=1) / front.sum(dim=1).clamp(min=1e-6)
        rates = self.base_ang_vel
        calm = torch.exp(-rates[:, 0].square() / 0.6**2 - rates[:, 1].square() / 1.2**2)
        return supported * rear_airborne * clearance * upright * sharing * calm

    def _reward_handstand_balance(self):
        s = self.cfg.reward_settings
        load = self._handstand_loads()
        front = load[:, :2]
        support = torch.exp(-((front.sum(dim=1) - 1) / s.support_sigma).square())
        sharing = 2 * front.amin(dim=1) / front.sum(dim=1).clamp(min=1e-6)
        rear_off = torch.exp(-(load[:, 2:].sum(dim=1) / s.rear_load_tolerance).square())
        # Nose-down vertical body: gravity in body coordinates is (+1, 0, 0).
        target = self.projected_gravity.new_tensor([1.0, 0.0, 0.0])
        vertical = torch.exp(
            -(
                (self.projected_gravity - target).square().sum(dim=1)
                / s.vertical_sigma**2
            )
        )
        clearance = (self._rear_clearance().amin(dim=1) / s.balance_clearance).clamp(
            0, 1
        )
        stable = torch.exp(
            -self.base_ang_vel.square().sum(dim=1) / s.angular_sigma**2
            - self.base_lin_vel.square().sum(dim=1) / s.linear_sigma**2
        )
        return (
            (self.handstand_stage >= 2)
            * support
            * sharing
            * rear_off
            * vertical
            * clearance
            * self._rear_extension().amin(dim=1)
            * stable
        )

    def _reward_handstand_slip(self):
        contact = self._handstand_loads()[:, :2] > 0.02
        velocity = self._rigid_body_lin_vel[:, self.feet_indices[:2], :2]
        return -(velocity.square().sum(dim=2) * contact).sum(dim=1)

    def step(self):
        super().step()
        self._update_handstand_hold()
        if self.quiet_catch:
            self._score_quiet_catch()

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        if self.quiet_catch:
            self._previous_catch_state.copy_(self._catch_state())
        if self.four_foot_randomization:
            cfg = self.cfg.robustness
            magnitude = cfg.push_delta_v
            if getattr(cfg, "transfer_enabled", False):
                pushed = (
                    (self._push_step >= 0)
                    & (self.episode_length_buf >= self._push_step)
                    & (self._hold_time + 1e-5 >= cfg.hold_before_push_s)
                )
                level = cfg.noise_multiplier[self.curriculum_level]
                magnitude *= 1 / 3 + 2 / 3 * level
            else:
                pushed = self.episode_length_buf == self._push_step
            if pushed.any():
                delta = (
                    2 * torch.rand_like(self.root_states[pushed, 7:9]) - 1
                ) * magnitude
                self.root_states[pushed, 7:9] += delta
                self._push_step[pushed] = -1
                self._backend.set_all_root_states()
        if self.robustness_enabled:
            nominal = self.default_dof_pos.index_select(1, self.actuated_dof_indices)
            low, high = self._target_bounds.T
            target = (self.dof_pos_target + nominal).clamp(low, high) - nominal
            delta = (target - self._applied_target).clamp(
                -self._target_slew, self._target_slew
            )
            self._applied_target.add_(delta)
            self.dof_pos_target.copy_(self._applied_target)

    def _reward_handstand_takeoff_progress(self):
        return self._takeoff_progress_reward

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self._advance_handstand_stage()
        if self.robustness_enabled:
            front = self._handstand_loads()[:, :2].amin(dim=1)
            supported = (front / 0.1).clamp(0, 1)
            pitch = self.projected_gravity[:, 0].clamp(0, 1)
            change = (pitch - self._takeoff_progress).clamp(min=0)
            self._takeoff_progress_reward.copy_(change * supported / self.dt)
            self._takeoff_progress.copy_(torch.maximum(self._takeoff_progress, pitch))

        if self.one_shot:
            self._track_rear_touchdowns()

    def _track_rear_touchdowns(self):
        loads = self._handstand_loads()
        rear_load = loads[:, 2:].amax(dim=1)
        airborne = rear_load < 0.025
        grounded = (rear_load >= 0.05) | (self._rear_grounded & ~airborne)
        clean_lift = (
            airborne
            & (loads[:, :2].amin(dim=1) >= 0.05)
            & (self._rear_clearance().amin(dim=1) >= 0.08)
        )
        self._lift_time[:] = torch.where(clean_lift, self._lift_time + self.dt, 0)
        self._rear_lifted |= self._lift_time + 1e-6 >= 0.06
        touchdown = self._rear_lifted & grounded & ~self._rear_grounded
        self._rear_touchdown_cost[:] = touchdown * torch.where(
            self._rear_touchdowns > 0, 2.0, 0.75
        )
        self._rear_touchdowns += touchdown
        self._rear_grounded[:] = grounded

    def _reward_handstand_rear_touchdown(self):
        # Cancel the runner's dt multiplier for the one-time impact charge.
        grounded_after_lift = self._rear_lifted & self._rear_grounded
        return -self._rear_touchdown_cost / self.dt - grounded_after_lift.float()

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        if self.one_shot:
            gravity = self.projected_gravity
            excessive_tilt = (gravity[:, 1].abs() > 0.65) | (gravity[:, 2] > 0.55)
            unstable = self._rear_lifted & excessive_tilt
            self._unstable_time[:] = torch.where(
                unstable, self._unstable_time + self.dt, 0
            )
            self.terminated |= self._unstable_time + 1e-6 >= 0.08

    def _advance_handstand_stage(self):
        s = self.cfg.reward_settings
        lean = self._reward_handstand_lean() >= s.lean_threshold
        self._lean_time[:] = torch.where(lean, self._lean_time + self.dt, 0.0)
        # Evaluate kick against the previous stage: no skipping both gates in one step.
        kick = self._reward_handstand_kick() >= s.kick_threshold
        if getattr(self, "four_foot_randomization", False):
            # A valid direct lift can occur without dwelling in the lean stage.
            kick = self._reward_handstand_rear_lift() >= s.kick_threshold
        self._kick_time[:] = torch.where(kick, self._kick_time + self.dt, 0.0)
        self.handstand_stage[:] = torch.where(
            (
                (
                    (self.handstand_stage == 1)
                    | getattr(self, "four_foot_randomization", False)
                )
                & (self._kick_time >= s.kick_hold_s)
            ),
            2.0,
            self.handstand_stage,
        )
        self.handstand_stage[:] = torch.where(
            (self.handstand_stage == 0) & (self._lean_time >= s.lean_hold_s),
            1.0,
            self.handstand_stage,
        )
