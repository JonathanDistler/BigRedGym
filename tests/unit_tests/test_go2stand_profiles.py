import pytest

from gym.envs.go2.go2stand_config import Go2StandCfg
from gym.utils.go2stand_profiles import apply_stand_profile


@pytest.mark.parametrize(
    ("profile", "pd", "friction", "orientation"),
    [
        ("baseline", False, False, False),
        ("pd", True, False, False),
        ("friction", False, True, False),
        ("orientation", False, False, True),
        ("combined", True, True, True),
    ],
)
def test_stand_profile_changes_only_selected_distributions(
    profile, pd, friction, orientation
):
    cfg = Go2StandCfg()
    metadata = apply_stand_profile(cfg, profile)
    randomization = cfg.domain_randomization
    assert tuple(randomization.episode.scale_ranges["p_gains"]) == (
        (0.8, 1.2) if pd else (0.9, 1.1)
    )
    assert tuple(randomization.episode.scale_ranges["d_gains"]) == (
        (0.75, 1.25) if pd else (0.9, 1.1)
    )
    assert tuple(randomization.startup.contact_friction_range) == (
        (0.65, 1.05) if friction else (0.8, 1.0)
    )
    assert cfg.curriculum.reset_lean_power == (0.65 if orientation else 1.0)
    assert metadata["profile"] == profile
    assert tuple(Go2StandCfg().domain_randomization.episode.scale_ranges["p_gains"]) == (
        0.9, 1.1
    )
