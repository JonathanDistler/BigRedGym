"""Initial handstand curriculum settings; tune in simulation before deployment."""

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


class Go2HandstandCfg(Go2Cfg):
    class env(Go2Cfg.env):
        episode_length_s = 8
        min_base_height = 0.12

    class init_state(Go2Cfg.init_state):
        reset_mode = "reset_to_handstand"

    class handstand_curriculum:
        enabled = True
        initial_level = 0
        pitch_degrees = [90.0, 90.0, 70.0, 45.0, 20.0, 0.0]
        tilt_noise_degrees = [1.0, 5.0, 5.0, 5.0, 5.0, 0.0]
        angular_velocity_noise = [0.0, 0.1, 0.1, 0.1, 0.1, 0.0]
        ground_clearance = 0.003
        replay_fraction = 0.2
        standing_fraction = 0.1
        hold_seconds = 2.0
        hold_score = 0.5
        min_episodes = 128
        success_fraction = 0.7
        required_batches = 2

    class robustness:
        enabled = False
        four_foot_only = False
        transfer_enabled = False
        quiet_catch = False
        hold_before_push_s = 0.5
        friction_range = [0.25, 1.35]
        crouch_thigh_range = [0.56, 0.92]
        stance_sweep_max = 0.14
        transfer_start_tilt_deg = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0]
        hold_seconds_by_level = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        kp_scale_range = [0.75, 1.25]
        kd_scale_range = [0.60, 1.40]
        noisy_episode_fraction = 0.10
        four_foot_sensor_scale = 0.35
        grf_noise_std_bw = 0.02
        push_episode_fraction = 0.10
        push_delta_v = 0.15
        # At each reset level: raw sensor RMS and per-episode bias are scaled
        # together. Packet repeats retain the previous sensor sample for one read.
        noise_multiplier = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        actor_sensors = ("base_ang_vel", "projected_gravity", "dof_pos_obs", "dof_vel")
        standard_deviations = [0.08, 0.04, 0.02, 0.20]
        bias_standard_deviations = [0.04, 0.025, 0.015, 0.05]
        max_repeat_probability = 0.05
        max_gain_variation = 0.15
        # Rounded from a MuJoCo one-button handoff at 1.78 s. Position
        # is symmetrized for grounded reset kinematics; previous target
        # retains the support offset of the preparation controller.
        handoff_thigh = [0.742, 0.742, 0.729, 0.729]
        handoff_calf = [-1.484, -1.484, -1.466, -1.466]
        handoff_previous_target = [
            -0.049,
            0.715,
            -1.398,
            0.048,
            0.713,
            -1.399,
            -0.068,
            0.734,
            -1.390,
            0.069,
            0.733,
            -1.393,
        ]
        handoff_position_jitter = 0.025
        handoff_velocity_jitter = 0.12

    class scaling(Go2Cfg.scaling):
        # Larger residual range lets the policy reach the kick-up posture.
        dof_pos_target = 12 * [1.5]

    class reward_settings(Go2Cfg.reward_settings):
        lean_share_sigma = 0.25
        lean_gravity_x = 0.25
        support_sigma = 0.3
        min_front_load = 0.15  # fraction of randomized body weight, per foot
        kick_knee_target = -0.95
        kick_knee_sigma = 0.4
        kick_clearance = 0.12  # metres above the front feet
        balance_clearance = 0.35
        rear_load_tolerance = 0.05
        vertical_sigma = 0.25
        angular_sigma = 1.0
        linear_sigma = 0.25
        lean_threshold = 0.5
        kick_threshold = 0.5
        lean_hold_s = 0.10
        kick_hold_s = 0.04


class Go2HandstandRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        obs = [name for name in Go2RunnerCfg.actor.obs if name != "commands"]

    class critic(Go2RunnerCfg.critic):
        obs = Go2RunnerCfg.critic.obs + ["handstand_stage_obs"]

        class reward:
            class weights:
                handstand_lean = 1.0
                handstand_kick = 2.0
                handstand_balance = 8.0
                handstand_slip = 0.2
                torques = 5e-6
                action_rate = 0.1
                action_rate2 = 0.01
                dof_pos_limits = 1.0
                feet_contact_forces = 0.2
                collision = 1.0

            class termination_weight:
                termination = 2.0

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2handstand"
        max_iterations = 1500
