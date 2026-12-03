"""Opt-in distributions for matched Go2 stand training runs."""

STAND_PROFILES = {
    "baseline": {},
    "pd": {"p_gains": (0.8, 1.2), "d_gains": (0.75, 1.25)},
    "friction": {"friction": (0.65, 1.05)},
    "orientation": {"lean_power": 0.65},
    "combined": {
        "p_gains": (0.8, 1.2),
        "d_gains": (0.75, 1.25),
        "friction": (0.65, 1.05),
        "lean_power": 0.65,
    },
}


def apply_stand_profile(cfg, name):
    overrides = STAND_PROFILES[name]
    randomization = cfg.domain_randomization
    scales = dict(randomization.episode.scale_ranges)
    for gain in ("p_gains", "d_gains"):
        if gain in overrides:
            scales[gain] = overrides[gain]
    randomization.episode.scale_ranges = scales
    if "friction" in overrides:
        randomization.startup.contact_friction_range = overrides["friction"]
    cfg.curriculum.reset_lean_power = overrides.get("lean_power", 1.0)

    return {
        "profile": name,
        "p_gains": scales["p_gains"],
        "d_gains": scales["d_gains"],
        "contact_friction": randomization.startup.contact_friction_range,
        "reset_lean_power": cfg.curriculum.reset_lean_power,
    }
