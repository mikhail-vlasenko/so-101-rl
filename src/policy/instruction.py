"""Workbench command encodings: binary slots or frozen dense language embeddings."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

SIDES = ("left", "right")
SUBJECTS = ("sponge", "brick")
EMBEDDERS = {
    "bge_small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b9f05a9e1f00d5113bf8d40", 384),
    "bge_base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", 768),
}
CACHE_DIR = Path("outputs/goal_embeddings")


def mask_channels(sort):
    # Sponge, brick, jaws and trays, plus moving drawer and switch when present.
    return 6 if sort.get("study") in ("interactions", "chains") else 4


def uses_pair(w):
    return "sort" in w and "study" in w.sort and w.sort.study != "direction"


def uses_controls(w):
    return "sort" in w and w.sort.get("study") in ("interactions", "chains")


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
    if goal.relation == "hold":
        return f"lift and hold the {goal.subject}"
    if goal.relation == "inside":
        dest = (f"the {goal.destination} tray" if goal.destination in SIDES
                else f"the {goal.destination.replace('_', ' ')}")
        return f"put the {goal.subject} in {dest}"
    if goal.relation in ("open", "close"):
        return f"{goal.relation} the {goal.subject}"
    if goal.relation == "high":
        return f"flip the {goal.subject} up"
    if goal.relation == "low":
        return f"flip the {goal.subject} down"
    raise ValueError(f"Unknown goal relation {goal.relation}")


@torch.inference_mode()
def embed_phrases(phrases, mode, *, cache_dir=None):
    """Return L2-normalized CLS embeddings (N, D) using a frozen sentence encoder."""
    if mode not in EMBEDDERS:
        raise ValueError(f"Unknown dense goal encoder {mode!r}; expected one of {tuple(EMBEDDERS)}")
    model_id, revision, width = EMBEDDERS[mode]
    cache_path = (CACHE_DIR if cache_dir is None else Path(cache_dir)) / f"{mode}.json"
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
