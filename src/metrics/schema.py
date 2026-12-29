"""Public run filters, history keys and evaluation summaries. No learner dependencies."""
from collections import deque

from src.policy.settings import randomized


GROUPS = {
    "progress": {"iteration", "seconds", "steps", "sps", "active_steps", "skipped_batches",
                 "episodes", "episodes_per_second", "active_fraction"},
    "ppo": {"loss", "policy_loss", "value_loss", "entropy", "clip_fraction", "gradient_norm",
            "explained_variance", "kl", "marginal_kl", "lr", "std", "geometry_loss",
            "segmentation_loss", "memory_loss", "done_loss"},
    "exploration": {"bonus", "visual_signal", "prediction_loss", "curiosity_gate",
                    "imitation_mse", "archive_return"},
    "curriculum": {"curriculum_level", "curriculum_progress", "curriculum_passed_goals",
                   "rolling_success", "stage", "delay_ticks", "rule_strength"},
    "train": {"success", "return", "short", "time_to_success_fraction", "terminal_failure",
              "timeout", "high", "peak_z", "done_valid_stop", "done_false_stop", "done_precision"},
    "manipulation": {"touch", "grasp", "pickup", "empty_close"},
    "control": {"action_magnitude", "action_delta", "action_saturation", "joint_limit_rate", "tracking_error_rad"},
    "contact": {"table_rate", "table_peak_n", "table_peak_p95_n", "table_impulse_ns"},
}
KEYS = {key: group+"/"+key for group, keys in GROUPS.items() for key in keys}
KEYS.update(short="train/success_short", curriculum_progress="curriculum/progress",
            curriculum_level="curriculum/level", curriculum_passed_goals="curriculum/passed_goals",
            peak_z="train/peak_z_mm")
SORT_SUCCESS = "sort_success"


def run_config(cfg):
    """Project the resolved run onto scalar filters without copying local paths."""
    if not {"hardware", "critic_init", "memory"} <= cfg.keys():
        raise ValueError("Publishing requires a current trainer config with hardware, critic_init and memory")
    drawer, machine = cfg["drawer"], cfg["machine"]
    ppo, desk = cfg["ppo"], cfg["hiwonder"]
    curriculum = "staged" if cfg["curriculum"]["enabled"] else "fixed"
    if "sort" in cfg:
        task = "sort"
        label = cfg["sort"].get("study", "shuffled")
        if cfg["curriculum"]["enabled"]:
            if "study" in cfg["sort"]:
                curriculum = "scene_mix" if label == "interactions" else "object_order"
            else:
                label, curriculum = "layout_curriculum", "tray_layout"
    elif machine["enabled"]:
        task = "sponge_machine"
        label = ("single_tray_" if machine["single_tray"] else "") + machine["stage"]
        if machine["advance"]:
            curriculum = "machine"
    elif drawer["enabled"]:
        task = "drawer"
        label = drawer["experiment"]
    else:
        task = "lift"
        label = curriculum
    cfg["actor_init"] = "transfer" if cfg["init_checkpoint"] is not None else "scratch"
    origin = f"from{cfg['parent_job']}" if "parent_job" in cfg else cfg["actor_init"]
    sensor = task == "drawer" and drawer["sensors_only"]
    masks = drawer["masks"] if task == "drawer" else "lift"
    if task == "sort":
        masks = "four_objects" if label == "tabletop" else (
            "interactions" if label in ("interactions", "chains") else "tabletop")
    generic_curiosity = cfg["curiosity"]["method"] if "curiosity" in cfg else "none"
    exploration = (generic_curiosity if generic_curiosity != "none"
                   else (drawer["curiosity"]["method"] if task == "drawer" else "none"))
    network = cfg["network"]
    cfg.update(training_stack="torchrl", task=task, experiment=label, origin=origin,
               curriculum_type=curriculum, critic_inputs="sensors" if sensor else "privileged",
               action_spread="adaptive" if ppo["adaptive_spread"] else "global",
               action_noise="correlated" if ppo["noise_rho"] else "independent",
               exploration=exploration,
               goal_encoder=cfg["sort"].get("goal_encoder", "bits") if task == "sort" else "none",
               goal_vision=network.get("goal_vision", "none"),
               goal_skip=bool(network.get("goal_skip", False)),
               memory_supervision=task == "sponge_machine" and machine["memory_weight"] > 0,
               geometry_supervision=bool("geometry_weight" in ppo and ppo["geometry_weight"]
                                         and task != "sort" and not sensor),
               done_supervision=bool("done_weight" in ppo and ppo["done_weight"]),
               segmentation=masks if (desk["enabled"] or task == "sort") and desk["segmentation_weight"] else "none",
               latency_enabled=cfg["latency"]["enabled"], sensor_randomization=bool(cfg["dr"]["scale"]),
               motor_randomization=bool(cfg["dynamics"]["scale"]), domain_randomization=randomized(cfg),
               short_ticks=cfg["horizon"], deadline_ticks=cfg["episode_ticks"] or cfg["horizon"],
               gpu_model=cfg["hardware"])
    for model in ("A100", "H100", "4090", "L4", "G4", "T4"):
        if model in cfg["gpu_model"]:
            cfg["hardware"] = model
            break
    cfg.pop("parent_run", None)
    for key in ("init_checkpoint", "init_decoder"):
        cfg[key] = cfg[key] is not None
    return cfg


def training_metrics(row, task):
    result = {}
    for key, value in row.items():
        name = KEYS.get(key)
        if task == "sort" and key.startswith("task_success_"):
            name = SORT_SUCCESS + "/" + key.removeprefix("task_success_")
        elif name is None:
            name = task+"/"+(key.removeprefix("drawer_") if task == "drawer" else key)
        result[name] = value*1000 if key == "peak_z" else value
    return result


class Milestones:
    """First sustained training scores at the actual target difficulty."""
    def __init__(self, cfg):
        self.staged = cfg["curriculum_type"] != "fixed"
        schedule = cfg["machine"] if cfg["task"] == "sponge_machine" else cfg["curriculum"]
        self.window = deque(maxlen=schedule["window_updates"])
        self.summary = {}

    def observe(self, row):
        if self.staged and row.get("curriculum_progress") != 1:
            return
        self.window.append(row["success"])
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
            if "stage" in final or "all_goals" in final:
                key = "success"
            result["eval/best_success"] = max(row[key] for row in comparable)
    return result
