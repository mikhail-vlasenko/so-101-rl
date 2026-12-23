"""Save and read wrist runs independently of the simulator and PPO."""
from pathlib import Path

from omegaconf import OmegaConf
import torch

from real.twin.constants import DRIVE_SESSION
from src.policy.model import build_policy, MOTOR_INPUTS, VISUAL_FEATURES
from src.policy.settings import config, policy_settings


def save_config(out, w, critic_init):
    settings = OmegaConf.to_container(w, resolve=True)
    settings.update(drive_session=DRIVE_SESSION, critic_init=critic_init,
                    hardware=torch.cuda.get_device_name())
    OmegaConf.save(settings, out / "config.yaml")


def saved_config(out):
    cfg = config()
    saved = policy_settings(OmegaConf.load(out/"config.yaml"))
    if "dynamics" not in saved:
        saved.dynamics = cfg.lift.dynamics
        saved.dynamics.scale = 0.
    if "total_steps" not in saved:
        saved.total_steps = None
    if "curriculum" not in saved:
        saved.curriculum = cfg.lift.curriculum
        saved.curriculum.enabled = False
    elif "easy_start_updates" not in saved.curriculum:
        saved.curriculum.easy_start_updates = 0
    if "approach_range" not in saved.curriculum:
        saved.curriculum.approach_range = [0., 1.]
        saved.curriculum.approach_noise = saved.cube_noise
    if "init_spread_multiplier" not in saved.ppo:
        saved.ppo.init_spread_multiplier = cfg.lift.ppo.init_spread_multiplier
    if "reset_spread" not in saved.ppo:
        saved.ppo.reset_spread = False
    if "machine" in saved and "set_down" not in saved.machine.reward:
        saved.machine.reward.set_down = 0.
    if "drawer" in saved and "curiosity" not in saved.drawer:
        saved.drawer.curiosity = cfg.lift.drawer.curiosity
    if "episode_ticks" not in saved:
        saved.episode_ticks = None
    if "network" not in saved:
        # Legacy checkpoints used the original fixed encoder, MLPs and single GRU.
        saved.network = cfg.lift.network
    if "input_mode" not in saved:
        saved.input_mode = "native"
    if "hiwonder" in saved and "wood_probability" not in saved.hiwonder:
        saved.hiwonder.wood_probability = 0.
    if "hiwonder" in saved and "decoy_probability" not in saved.hiwonder:
        saved.hiwonder.decoy_probability = 0.
    if "hiwonder" in saved and "raised_probability" not in saved.hiwonder:
        saved.hiwonder.raised_probability = 0.
    if "latency" not in saved:
        saved.latency = cfg.lift.latency
        saved.latency.enabled = False
    if "alignment" not in saved:
        saved.alignment = False
    if "recovery" not in saved:
        saved.recovery = cfg.lift.recovery
    if "narrow" not in saved.reward:
        saved.reward.narrow = 0.
    if "table_per_n" not in saved.reward:
        saved.reward.table_per_n = 0.
    # Historical acquisition runs had no table contact or sliding costs.
    if "table" not in saved.reward:
        saved.reward.table = 0.0
        saved.reward.slide_per_m = 0.0
    if "dr" not in saved:
        saved.dr = OmegaConf.to_container(cfg.lift.dr, resolve=True)
        saved.dr.scale = 0.0
    cfg.lift = saved
    return cfg


def load_weights(path):
    """Read weights independently of the GPU used to save them."""
    return torch.load(path, weights_only=True, map_location="cpu")


def load_policy(folder, checkpoint="final.pt", *, device="cpu"):
    """Restore a saved policy for inference without constructing an environment."""
    folder = Path(folder)
    w = saved_config(folder).lift
    weights = load_weights(folder / checkpoint)
    # The actor concatenates the visual embedding and motor state. The critic
    # input width varies by task and by the use of privileged observations.
    if "goal.weight" in weights:
        state_dim = MOTOR_INPUTS + weights["goal.weight"].shape[1]
    else:
        state_dim = weights["actor.0.weight"].shape[1] - VISUAL_FEATURES
    critic_dim = weights["critic.0.weight"].shape[1]
    net = build_policy(w, state_dim, critic_dim)
    net.load_state_dict(weights)
    return net.to(device).eval()
