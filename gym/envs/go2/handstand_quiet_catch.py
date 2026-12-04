"""Continuous capture shaping and resets from observed four-foot rollouts."""

import torch


class HandstandQuietCatch:
    def _init_quiet_catch(self):
        robust = getattr(self.cfg, "robustness", None)
        self.quiet_catch = getattr(robust, "quiet_catch", False)
        if not self.quiet_catch:
            return

        self._catch_time = torch.zeros_like(self._hold_time)
        self._catch_bonus_paid = torch.zeros_like(self._primary_reset)
        self._catch_recorded = torch.zeros_like(self._primary_reset)
        self._catch_replay = torch.zeros_like(self._primary_reset)
        self._quiet_catch_reward = torch.zeros_like(self._hold_time)
        self._catch_reset_target = torch.zeros_like(self.dof_pos_target)
        width = 13 + 2 * self.num_dof + self.dof_pos_target.shape[1]
        self._previous_catch_state = self.root_states.new_zeros(self.num_envs, width)
        # Each slot stores the control step before and at first capture.
        self._catch_bank = self.root_states.new_zeros(512, 2, width)
        self._catch_cursor = 0
        self.catch_pairs_buffered = 0
        self.catch_replay_resets = 0

    def _catch_state(self):
        root = self.root_states.clone()
        root[:, :3] -= self.env_origins
        return torch.cat((root, self.dof_pos, self.dof_vel, self._applied_target), dim=1)

    def _score_quiet_catch(self):
        loads = self._handstand_loads()
        front = loads[:, :2]
        front_min = front.amin(dim=1)
        captured = (
            (front_min >= 0.05)
            & (loads[:, 2:].amax(dim=1) < 0.04)
            & (self._rear_clearance().amin(dim=1) >= 0.10)
            & (self.projected_gravity[:, 0] >= 0.90)
            & ~self.terminated
            & ~self.timed_out
        )
        slip_sq = self._rigid_body_lin_vel[:, self.feet_indices[:2], :2].square()
        slip_sq = slip_sq.sum(dim=2).amax(dim=1)
        roll, pitch = self.base_ang_vel[:, :2].unbind(dim=1)
        calm = torch.exp(-(roll / 0.6).square() - (pitch / 1.0).square())
        planted = torch.exp(-slip_sq / 0.08**2)
        sharing = 2 * front_min / front.sum(dim=1).clamp_min(1e-6)
        quality = captured * calm * planted * sharing
        quiet = captured & (roll.abs() <= 0.6) & (pitch.abs() <= 1.0)
        quiet &= (slip_sq <= 0.08**2) & (sharing >= 0.6)
        self._catch_time[:] = torch.where(quiet, self._catch_time + self.dt, 0.0)
        first = (self._catch_time + 1e-6 >= 0.12) & ~self._catch_bonus_paid
        self._catch_bonus_paid |= first
        # The runner scales reward rates by dt. The first catch earns one unit.
        self._quiet_catch_reward[:] = quality + first.float() / self.dt

        fresh = (
            captured & self._primary_reset & ~self._catch_recorded
            & (self.episode_length_buf > 1)
        )
        self._catch_recorded |= fresh
        ids = fresh.nonzero(as_tuple=True)[0]
        if ids.numel():
            self._store_catch_pairs(ids)

    def _store_catch_pairs(self, ids):
        capacity = len(self._catch_bank)
        if ids.numel() > capacity:
            ids = ids[torch.randperm(ids.numel(), device=self.device)[:capacity]]
        count = ids.numel()
        slots = (self._catch_cursor + torch.arange(count, device=self.device)) % capacity
        self._catch_bank[slots, 0] = self._previous_catch_state[ids]
        self._catch_bank[slots, 1] = self._catch_state()[ids]
        self._catch_cursor = (self._catch_cursor + count) % capacity
        self.catch_pairs_buffered = min(capacity, self.catch_pairs_buffered + count)

    def _mix_catch_resets(self, reset_mask):
        if self.catch_pairs_buffered < 16:
            return
        # Keep 75% of resets on the primary, four-foot distribution in expectation.
        draw = torch.rand(self.num_envs, device=self.device)
        ids = (reset_mask & (draw < 0.25)).nonzero(as_tuple=True)[0]
        if not ids.numel():
            return
        slots = torch.randint(self.catch_pairs_buffered, (ids.numel(),), device=self.device)
        phase = torch.randint(2, (ids.numel(),), device=self.device)
        root, pos, vel, target = self._catch_bank[slots, phase].split(
            (13, self.num_dof, self.num_dof, self.dof_pos_target.shape[1]), dim=1
        )
        # Preserve the contact geometry and perturb only the recorded velocities.
        root[:, 7:10] += (2 * torch.rand_like(root[:, 7:10]) - 1) * 0.05
        root[:, 10:13] += (2 * torch.rand_like(root[:, 10:13]) - 1) * 0.15
        vel += (2 * torch.rand_like(vel) - 1) * 0.10
        self.root_states[ids] = root
        self.dof_pos[ids] = pos
        self.dof_vel[ids] = vel
        self._catch_reset_target[ids] = target
        self._reset_stage[ids] = 2.0
        self._primary_reset[ids] = False
        self._catch_replay[ids] = True
        self.catch_replay_resets += ids.numel()

    def _reward_handstand_quiet_catch(self):
        return self._quiet_catch_reward
