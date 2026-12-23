"""Interpret saved policy settings for the panel, evaluator and experiment logger."""


def randomized(w):
    """The target profile also includes desk appearance and lighting."""
    if "sort" in w or w.get("machine", {}).get("enabled"):
        return False
    return any((w["dr"]["scale"], w.get("dynamics", {}).get("scale"),
                w.get("latency", {}).get("enabled"), w.get("hiwonder", {}).get("enabled"),
                w.get("mount", {}).get("enabled")))


def rgb_size(size, mode):
    """Side length of the RGB frame passed to the encoder."""
    return size//2 if mode == "area2" else size


def config(overrides=()):
    """Compose the project settings without importing the simulation stack."""
    from pathlib import Path
    import hydra

    root = Path(__file__).resolve().parents[2]
    with hydra.initialize_config_dir(config_dir=str(root / "conf"), version_base=None):
        return hydra.compose(config_name="config", overrides=list(overrides))
