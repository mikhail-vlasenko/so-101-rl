"""Public run filters, history keys and evaluation summaries. No learner dependencies."""
from collections import deque

from src.policy.settings import policy_settings, randomized


GROUPS = {
    "progress": {"iteration", "seconds", "steps", "sps", "active_steps", "skipped_batches",
                 "episodes", "episodes_per_second", "active_fraction"},
    "ppo": {"loss", "policy_loss", "value_loss", "entropy", "clip_fraction", "gradient_norm",
            "explained_variance", "kl", "lr", "std", "geometry_loss", "segmentation_loss", "memory_loss"},
    "exploration": {"bonus", "visual_signal", "prediction_loss", "imitation_mse", "archive_return"},
    "curriculum": {"easy_fraction", "easy_success", "workspace_success", "curriculum_level",
                   "curriculum_progress", "rolling_success", "stage", "delay_ticks", "rule_strength"},
    "train": {"success", "return", "short", "time_to_success_fraction", "terminal_failure",
              "timeout", "high", "peak_z"},
    "manipulation": {"touch", "grasp", "pickup", "empty_close"},
    "control": {"action_magnitude", "action_delta", "action_saturation", "joint_limit_rate", "tracking_error_rad"},
    "contact": {"table_rate", "table_peak_n", "table_peak_p95_n", "table_impulse_ns"},
}
KEYS = {key: group+"/"+key for group, keys in GROUPS.items() for key in keys}
KEYS.update(short="train/success_short", curriculum_progress="curriculum/progress",
            curriculum_level="curriculum/level", peak_z="train/peak_z_mm")


def run_config(cfg):
    """Project the resolved run onto scalar filters without copying local paths."""
    policy_settings(cfg)
    drawer, machine = cfg.get("drawer", {}), cfg.get("machine", {})
    # The first fixed lift runs predate transfer, curricula and the desk camera.
    if "curriculum" not in cfg:
        cfg["curriculum"] = {"enabled": False}
        cfg.setdefault("init_checkpoint", None)
        cfg.setdefault("init_decoder", None)
    ppo, desk = cfg["ppo"], cfg.get("hiwonder", {})
    if "sort" in cfg:
        task = "sort"
        label = "layout_curriculum" if cfg["curriculum"]["enabled"] else "shuffled"
    elif machine.get("enabled"):
        task = "sponge_machine"
        label = ("single_tray_" if machine["single_tray"] else "") + machine["stage"]
    elif drawer.get("enabled"):
        task = "drawer"
        label = drawer.get("experiment", "delayed")
    else:
        task = "lift"
        label = "staged" if cfg["curriculum"]["enabled"] else "fixed"
    sensor = task == "drawer" and drawer.get("sensors_only")
    if sensor is not None:
        cfg["critic_inputs"] = "sensors" if sensor else "privileged"
    transfer = cfg["init_checkpoint"] is not None
    cfg["actor_init"] = "transfer" if transfer else "scratch"
    if not transfer:
        cfg["critic_init"] = "scratch"
    elif sensor is False and "critic_init" not in cfg:
        cfg["critic_init"] = "transfer"
    origin = f"from{cfg['parent_job']}" if "parent_job" in cfg else cfg["actor_init"]
    curriculum = "staged" if cfg["curriculum"]["enabled"] else "fixed"
    if task == "sort" and cfg["curriculum"]["enabled"]:
        curriculum = "tray_layout"
    if task == "sponge_machine" and machine.get("advance"):
        curriculum = "machine"
    cfg.update(task=task, experiment=label, origin=origin, curriculum_type=curriculum,
               action_spread="adaptive" if ppo["adaptive_spread"] else "global",
               action_noise="correlated" if ppo["noise_rho"] else "independent",
               exploration=drawer.get("curiosity", {}).get("method", "none") if task == "drawer" else "none",
               memory_supervision=task == "sponge_machine" and machine["memory_weight"] > 0)
    if "geometry_weight" in ppo:
        cfg["geometry_supervision"] = bool(cfg.get("alignment") and ppo["geometry_weight"])
    if "segmentation_weight" in desk:
        masks = drawer["masks"] if task == "drawer" else "lift"
        cfg["segmentation"] = masks if desk["enabled"] and desk["segmentation_weight"] else "none"
    if "latency" in cfg:
        cfg["latency_enabled"] = cfg["latency"]["enabled"]
    if "dr" in cfg:
        cfg["sensor_randomization"] = bool(cfg["dr"]["scale"])
        cfg["motor_randomization"] = bool(cfg.get("dynamics", {}).get("scale"))
        cfg["domain_randomization"] = randomized(cfg)
    if "hardware" in cfg:
        cfg["gpu_model"] = cfg["hardware"]
        for model in ("A100", "H100", "4090"):
            if model in cfg["hardware"]:
                cfg["hardware"] = model
                break
    if "horizon" in cfg:
        cfg.update(short_ticks=cfg["horizon"], deadline_ticks=cfg.get("episode_ticks") or cfg["horizon"])
    cfg.pop("parent_run", None)
    for key in ("init_checkpoint", "init_decoder"):
        cfg[key] = cfg[key] is not None
    desk.pop("teacher", None)
    return cfg


def training_metrics(row, task):
    result = {}
    for key, value in row.items():
        name = KEYS.get(key)
        if name is None:
            name = task+"/"+(key.removeprefix("drawer_") if task == "drawer" else key)
        result[name] = value*1000 if key == "peak_z" else value
    if "stage_success" in row:
        # Older machine logs included deposit rehearsals in the aggregate.
        result["train/success_all"] = row["success"]
        result["train/success"] = result.pop(f"{task}/stage_success")
        if "rehearsal_success" in row:
            result.pop("train/success_short", None)
    return result


class Milestones:
    """First sustained training scores at the actual target difficulty."""
    def __init__(self, cfg):
        self.staged = cfg["curriculum_type"] != "fixed"
        schedule = cfg["machine"] if cfg["task"] == "sponge_machine" else cfg["curriculum"]
        self.window = deque(maxlen=schedule.get("window_updates", 0))
        self.summary = {}

    def observe(self, row):
        if not self.window.maxlen or (self.staged and row.get("curriculum_progress") != 1):
            return
        self.window.append(row["stage_success"] if "stage_success" in row else row["success"])
        if len(self.window) < self.window.maxlen:
            return
        rate = sum(self.window)/len(self.window)
        for threshold in (50, 90):
            if rate >= threshold/100:
                for unit in ("steps", "seconds"):
                    self.summary.setdefault(f"progress/{unit}_to_{threshold}", row[unit])


def evaluation_metrics(data):
    """A complete matrix belongs to one checkpoint, objective and seed."""
    matrix = data["conditions"]
    seed = data["eval_seed"] if "eval_seed" in data else data["seed"]
    result = {"eval/worlds": data["worlds"], "eval/seed": seed,
              "eval/horizon_ticks": data["episode_ticks"], "eval/short_ticks": data["short_ticks"]}
    for profile, pair in matrix.items():
        for action, scores in pair.items():
            suffix = f"_{action}_{profile}"
            result["eval/success_short"+suffix] = scores["short"]
            result["eval/success_full"+suffix] = scores["success"]
            if "time_to_success_fraction" in scores:
                result["eval/time_to_success_fraction"+suffix] = scores["time_to_success_fraction"]
            result["eval/late_success"+suffix] = scores["success"]-scores["short"]
        result["eval/sampling_gap_"+profile] = pair["mean"]["success"]-pair["sample"]["success"]
    if "dr_on" in matrix and "dr_off" in matrix:
        for action in ("mean", "sample"):
            result["eval/randomization_gap_"+action] = (
                matrix["dr_off"][action]["success"]-matrix["dr_on"][action]["success"])
    primary = "dr_on" if "dr_on" in matrix else "dr_off"
    for key, value in matrix[primary]["mean"].items():
        if key == "peak_z":
            key, value = "peak_z_mm", value*1000
        if key == "short":
            key = "success_short"
        result["eval/"+key] = value
    result["eval/primary_profile"] = primary
    if "history" in data:
        history = data["history"]
        final = history[-1]
        comparable = [row for row in history if all(
            row.get(k) == final.get(k) for k in ("stage", "delay_ticks", "rule_strength"))]
        if len(comparable) > 1:
            key = "by_deadline" if "by_deadline" in final else "short"
            if "stage" in final or "both_trays" in final:
                key = "success"
            result["eval/best_success"] = max(row[key] for row in comparable)
    return result
