"""Interpret saved policy settings for the panel, evaluator and experiment logger."""


def policy_settings(saved):
    """Normalize a loaded run in memory. Never rewrite the original config."""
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
