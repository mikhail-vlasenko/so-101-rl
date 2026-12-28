"""Save and read wrist runs independently of the simulator and PPO."""
from pathlib import Path

from omegaconf import OmegaConf
import torch

from real.twin.constants import DRIVE_SESSION
from src.policy.model import Policy, VISUAL_FEATURES
from src.policy.settings import config


def save_config(out, w, critic_init, *, goal_dim=0):
    settings = OmegaConf.to_container(w, resolve=True)
    settings.update(drive_session=DRIVE_SESSION, critic_init=critic_init,
                    goal_dim=int(goal_dim), hardware=torch.cuda.get_device_name())
    OmegaConf.save(settings, out / "config.yaml")


def saved_config(out):
    cfg = config()
    cfg.lift = OmegaConf.load(out/"config.yaml")
    return cfg


def load_weights(path):
    """Read weights independently of the GPU used to save them."""
    return torch.load(path, weights_only=True, map_location="cpu")


def load_policy(folder, checkpoint="final.pt", *, device="cpu"):
    """Restore a saved policy for inference without constructing an environment."""
    folder = Path(folder)
    cfg = saved_config(folder)
    w = cfg.lift
    weights = load_weights(folder / checkpoint)
    if "geometry_weight" not in w.ppo:
        OmegaConf.update(w, "ppo.geometry_weight", 0., force_add=True)
    if "done_weight" not in w.ppo:
        OmegaConf.update(w, "ppo.done_weight", 0., force_add=True)
        OmegaConf.update(w, "ppo.done_threshold", 0.90, force_add=True)
        OmegaConf.update(w, "ppo.done_streak", 1, force_add=True)
    for key, default in (("visual_features", VISUAL_FEATURES), ("goal_embed", 0),
                         ("goal_vision", "none"), ("goal_queries", 8), ("goal_skip", False)):
        if key not in w.network:
            OmegaConf.update(w, f"network.{key}", default, force_add=True)
    goal_dim = int(w["goal_dim"]) if "goal_dim" in w else 0
    if "goal_dim" not in w and "sort" in w:
        # Before dense goals the command bits were concatenated directly.
        from src.workbench.vocabulary import goal_vectors, vocabulary

        goals, _, _ = vocabulary(w.sort)
        goal_dim = goal_vectors(w, goals).size(1)
    z_dim = w.network.goal_embed if w.network.goal_embed else goal_dim
    # Recover the state width at the layer where vision and state meet.
    motor_dim = weights["gru.weight_ih_l0"].shape[1] - w.network.visual_features - z_dim
    state_dim = motor_dim + goal_dim
    critic_dim = weights["critic.0.weight"].shape[1]
    net = Policy(w, state_dim, critic_dim, goal_dim=goal_dim)
    net.load_state_dict(weights)
    net.run_config = cfg  # Bind inference and preflight to the same snapshot.
    return net.to(device).eval()
