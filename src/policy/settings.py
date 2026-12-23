"""Interpret saved policy settings for the panel, evaluator and experiment logger."""


def policy_settings(saved):
    """Normalize a loaded run in memory. Never rewrite the original config."""
    if "ppo" in saved and "adaptive_spread" not in saved["ppo"]:
        # Original actors had one global spread per motor and independent draws.
        saved["ppo"]["adaptive_spread"] = False
        saved["ppo"]["noise_rho"] = 0.
    if "drawer" in saved:
        # Early drawer runs reused the lift decoder for sponge and jaw pixels.
        saved["drawer"].setdefault("masks", "lift")
    if "machine" in saved:
        saved["machine"].setdefault("single_tray", False)
        saved["machine"].setdefault("memory_weight", 0.)
        saved["machine"].setdefault("directed_carry", False)
    if "memory" in saved:
        saved.setdefault("start", "workspace")
    else:
        # The first close-only runs predate both start and recurrent settings.
        saved.setdefault("start", "close")
        gru = saved.pop("gru", False)
        transformer = saved.pop("transformer", False)
        saved["memory"] = "transformer" if transformer else "gru" if gru else "feedforward"
    return saved


def randomized(w):
    """The target profile also includes desk appearance and lighting."""
    if "sort" in w or w.get("machine", {}).get("enabled"):
        return False
    return any((w["dr"]["scale"], w.get("dynamics", {}).get("scale"),
                w.get("latency", {}).get("enabled"), w.get("hiwonder", {}).get("enabled"),
                w.get("mount", {}).get("enabled")))


def single_cnn(w):
    return "single_cnn" in w.network and w.network.single_cnn


def rgb_size(size, mode):
    """Side length of a policy RGB frame before channel packing."""
    return size//2 if mode == "area2" else size


def config(overrides=()):
    """Compose the project settings without importing the simulation stack."""
    from pathlib import Path
    import hydra

    root = Path(__file__).resolve().parents[2]
    with hydra.initialize_config_dir(config_dir=str(root / "conf"), version_base=None):
        return hydra.compose(config_name="config", overrides=list(overrides))
