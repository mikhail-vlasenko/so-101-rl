"""Workbench command encodings: binary slots or frozen dense language embeddings."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.policy.workbench_spec import SIDES, SUBJECTS, TABLETOP, resolve_workbench

NOUNS = {"charger": "USB charger", "pad": "ink pad", "carton": "cardboard carton"}
EMBEDDERS = {
    "bge_small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384),
    "bge_base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", 768),
}
CACHE_DIR = Path("outputs/goal_embeddings")


def mask_channels(sort):
    return resolve_workbench(sort).mask_channels


def uses_pair(w):
    return "sort" in w and resolve_workbench(w.sort).multi_object


def uses_controls(w):
    return "sort" in w and resolve_workbench(w.sort).fixtures


def encode(goal, *, interactions=False):
    bits = [goal.relation == "hold", goal.relation == "inside",
            *(goal.subject == name for name in SUBJECTS),
            *(goal.destination == name for name in SIDES)]
    if interactions:
        bits.extend(goal.relation == command for command in ("open", "close", "high", "low"))
    return bits


def phrase(goal):
    """Canonical English prompt for an atomic Workbench goal or tuple chain."""
    if isinstance(goal, tuple):
        if len(goal) < 2:
            raise ValueError("A chained goal requires at least two atomic steps")
        parts = [phrase(step) for step in goal]
        return ", ".join(parts[:-1]) + ", then " + parts[-1]
    noun = NOUNS.get(goal.subject, goal.subject)
    if goal.relation == "touch":
        return f"touch the {noun}"
    if goal.relation == "hold":
        return f"lift and hold the {noun}"
    if goal.relation == "inside":
        dest = (f"the {goal.destination} tray" if goal.destination in SIDES
                else f"the {goal.destination.replace('_', ' ')}")
        return f"put the {noun} in {dest}"
    if goal.relation == "on":
        dest = NOUNS.get(goal.destination, goal.destination)
        return f"put the {noun} on the {dest}"
    if goal.relation == "drop":
        return f"drop the held object in the {goal.destination} tray"
    if goal.relation == "stack_drop":
        dest = NOUNS.get(goal.destination, goal.destination)
        return f"set the held object down on the {dest}"
    if goal.relation in ("open", "close"):
        return f"{goal.relation} the {noun}"
    if goal.relation == "high":
        return f"flip the {noun} up"
    if goal.relation == "low":
        return f"flip the {noun} down"
    raise ValueError(f"Unknown goal relation {goal.relation}")


@torch.inference_mode()
def embed_phrases(phrases, mode, *, cache_dir=None):
    """Return L2-normalized CLS embeddings (N, D) using a frozen sentence encoder."""
    if mode not in EMBEDDERS:
        raise ValueError(f"Unknown dense goal encoder {mode!r}; expected one of {tuple(EMBEDDERS)}")
    model_id, revision, width = EMBEDDERS[mode]
    cache_path = Path(CACHE_DIR if cache_dir is None else cache_dir) / f"{mode}.json"
    cached = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    missing = [text for text in dict.fromkeys(phrases) if text not in cached]
    if missing:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModel.from_pretrained(model_id, revision=revision).eval()
        batch = tokenizer(missing, return_tensors="pt", padding=True)
        cls = model(**batch).last_hidden_state[:, 0]
        vectors = F.normalize(cls, dim=-1).cpu().tolist()
        for text, vec in zip(missing, vectors, strict=True):
            cached[text] = vec
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached, indent=2, sort_keys=True) + "\n")
    rows = [cached[text] for text in phrases]
    tensor = torch.tensor(rows, dtype=torch.float32)
    if tensor.shape != (len(phrases), width):
        raise ValueError(f"Expected embeddings of shape {(len(phrases), width)}, got {tuple(tensor.shape)}")
    return F.normalize(tensor, dim=-1)


def encode_goals(goals, *, mode="bits", direct=True, interactions=False, trays=(), cache_dir=None):
    """Build the per-goal instruction matrix (num_goals, goal_dim)."""
    if mode == "bits":
        if any(isinstance(g, tuple) for g in goals):
            raise ValueError("Chained goals require a dense goal_encoder such as bge_small")
        rows = [
            encode(g, interactions=interactions) if direct else
            [g.relation == "hold", g.relation == "inside", *(g.destination == t for t in trays)]
            for g in goals
        ]
        return torch.tensor(rows, dtype=torch.float32)
    return embed_phrases([phrase(g) for g in goals], mode, cache_dir=cache_dir)


def phrasings(goal):
    """Ten train and two held-out requests. Chains retain explicit temporal order."""
    if isinstance(goal, tuple):
        variants = zip(*(phrasings(g) for g in goal), strict=True)
        return tuple(parts[0] + ", then " + ", then ".join(
            part.removeprefix("please ") for part in parts[1:]) for parts in variants)
    noun = NOUNS.get(goal.subject, goal.subject)
    side = goal.destination
    dest_noun = NOUNS.get(side, side)
    variants = {
        "hold": (
            f"pick up the {noun} and hold it", f"keep the {noun} raised",
            f"hold the {noun} up", f"please lift the {noun} and keep it up",
            f"raise the {noun} and hold it there", f"hold the {noun} above the desk",
            f"pick up the {noun} and keep holding it", f"please hold the {noun} up",
            f"lift the {noun} off the table and hold it",
            f"keep the {noun} in the air", f"pick the {noun} up and keep it raised"),
        "touch": (
            f"tap the {noun}", f"give the {noun} a tap", f"please touch the {noun}",
            f"lightly tap the {noun}", f"touch the {noun} and pull back",
            f"give the {noun} a gentle tap", f"briefly touch the {noun}",
            f"please tap the {noun}", f"touch the {noun} lightly",
            f"give the {noun} a quick tap", f"make brief contact with the {noun}"),
        "inside": (
            f"place the {noun} in the {side} tray", f"put the {noun} into the tray on the {side}",
            f"move the {noun} into the {side} tray", f"please put the {noun} in the {side} tray",
            f"set the {noun} down in the {side} tray", f"leave the {noun} in the tray on the {side}",
            f"pick up the {noun} and place it in the {side} tray",
            f"put the {noun} in the tray on the {side}", f"place the {noun} into the {side} tray",
            f"set the {noun} in the tray on the {side}", f"please move the {noun} to the {side} tray"),
        "on": (
            f"stack the {noun} on the {dest_noun}", f"place the {noun} on top of the {dest_noun}",
            f"set the {noun} on the {dest_noun}", f"put the {noun} on top of the {dest_noun}",
            f"please stack the {noun} on the {dest_noun}",
            f"lift the {noun} and place it on the {dest_noun}",
            f"set the {noun} down on the {dest_noun}", f"move the {noun} onto the {dest_noun}",
            f"balance the {noun} on the {dest_noun}",
            f"stack the {noun} on top of the {dest_noun}",
            f"please put the {noun} on the {dest_noun}"),
        "drop": (
            f"set it down in the {side} tray", f"lower it into the {side} tray",
            f"drop what you are holding into the {side} tray", f"release the object into the {side} tray",
            f"put what is in your gripper into the {side} tray", f"place the held item in the {side} tray",
            f"let go of it over the {side} tray", f"set the held object down on the {side}",
            f"put it down in the tray on the {side}", f"release it inside the {side} tray",
            f"lower the held item into the tray on the {side}"),
        "stack_drop": (
            f"set it down on the {dest_noun}", f"put what you are holding on the {dest_noun}",
            f"stack the held item on the {dest_noun}", f"lower it onto the {dest_noun}",
            f"place the held object on top of the {dest_noun}",
            f"drop what you are holding onto the {dest_noun}",
            f"release the object on top of the {dest_noun}", f"put it down on the {dest_noun}",
            f"stack it on top of the {dest_noun}", f"lower the held item onto the {dest_noun}",
            f"please set it down on the {dest_noun}"),
        "open": (
            "pull the drawer open", "open up the drawer", "please open the drawer",
            "pull out the drawer", "slide the drawer open", "pull the drawer toward you",
            "pull the drawer out", "slide out the drawer", "open the drawer all the way",
            "please slide the drawer out", "pull the drawer all the way open"),
        "close": (
            "shut the drawer", "push the drawer closed", "please close the drawer",
            "slide the drawer shut", "push in the drawer", "close the drawer all the way",
            "push the drawer in", "slide the drawer closed", "push the drawer shut",
            "please shut the drawer", "slide the drawer back in"),
    }
    if goal.relation in ("high", "low"):
        direction, position, verb = (("up", "upper", "raise") if goal.relation == "high"
                                     else ("down", "lower", "lower"))
        rest = (f"move the switch {direction}", f"push the switch {direction}",
                f"slide the switch {direction}", f"please flip the switch {direction}",
                f"put the switch in the {position} position", f"{verb} the switch",
                f"set the switch to the {position} position", f"flick the switch {direction}",
                f"please move the switch {direction}", f"shift the switch {direction}",
                f"move the switch to its {position} position")
    else:
        rest = variants[goal.relation]
    return (phrase(goal), *rest)


def instruction_bank(goals, mode, *, audit):
    """Shape [goal, wording, feature]. Encode only the active language split."""
    split = slice(10, None) if audit else slice(None, 10)
    texts = [text for g in goals for text in phrasings(g)[split]]
    return embed_phrases(texts, mode).reshape(len(goals), -1, EMBEDDERS[mode][2])
