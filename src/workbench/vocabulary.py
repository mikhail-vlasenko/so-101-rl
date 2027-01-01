"""Saved task vocabularies shared by Warp and CPU wrist inference."""
from src.policy.instruction import SIDES, SUBJECTS, TABLETOP, encode_goals, uses_controls
from src.workbench.chains import FIXTURE_COMMANDS, resolve_chains
from src.workbench.world import Goal, TRAYS

GOALS = (Goal("hold", "sponge"), *(Goal("inside", "sponge", name) for name in TRAYS))


def direct_goals(subjects, sides):
    return tuple(Goal("hold" if side is None else "inside", subject, side)
                 for subject in subjects for side in (None, *sides))


def vocabulary(c):
    """Evaluation goals and allowed training IDs, independent of simulation."""
    if "study" not in c:
        return GOALS, [g.destination or g.relation for g in GOALS], list(range(len(GOALS)))
    if c.study == "direction":
        goals = direct_goals(("sponge",), SIDES)
        return goals, [g.destination or g.relation for g in goals], list(range(len(goals)))
    if c.study == "chains":
        if c.get("holdout") is not None:
            raise ValueError("Chains study does not support holdout exclusion")
        chains, names = resolve_chains(c.get("chains"))
        return chains, names, list(range(len(chains)))
    if c.study not in ("selection", "combined", "composition", "interactions", "tabletop"):
        raise ValueError(f"Unknown Workbench study {c.study}")
    goals = direct_goals(SUBJECTS, SIDES[:1] if c.study == "selection" else SIDES)
    if c.study == "tabletop":
        goals = direct_goals(TABLETOP, SIDES) + tuple(Goal("touch", name) for name in TABLETOP)
    if c.study in ("interactions", "tabletop"):
        goals += FIXTURE_COMMANDS
    if c.get("loaded_drop", False):
        if c.study != "interactions":
            raise ValueError("loaded_drop is only supported on the interactions study")
        goals += tuple(Goal("drop", "drop", side) for side in SIDES)
    names = [g.subject+"_"+(g.destination or g.relation) for g in goals]
    if c.study == "composition" or (c.study == "tabletop" and c.holdout is not None):
        if c.holdout not in [name for name, g in zip(names, goals, strict=True) if g.destination]:
            raise ValueError("Choose one held-out object and destination")
    elif c.holdout is not None:
        raise ValueError("Only composition and tabletop allow excluding a goal")
    return goals, names, [i for i, name in enumerate(names) if name != c.holdout]


def goal_vectors(w, goals):
    """Encode the same ordered goals for training and frozen inference."""
    mode = w.sort.get("goal_encoder", "bits")
    if w.sort.get("study") == "tabletop" and mode == "bits":
        raise ValueError("Tabletop requests require a dense encoder")
    return encode_goals(goals, mode=mode,
                        direct="study" in w.sort, interactions=uses_controls(w), trays=TRAYS)
