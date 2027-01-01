"""Saved task vocabularies shared by Warp and CPU wrist inference."""
from src.policy.instruction import SIDES, encode_goals
from src.workbench.chains import FIXTURE_COMMANDS, resolve_chains
from src.policy.workbench_spec import resolve_workbench
from src.workbench.world import Goal, TRAYS

GOALS = (Goal("hold", "sponge"), *(Goal("inside", "sponge", name) for name in TRAYS))


def direct_goals(subjects, sides):
    return tuple(Goal("hold" if side is None else "inside", subject, side)
                 for subject in subjects for side in (None, *sides))


def vocabulary(c):
    """Evaluation goals and allowed training IDs, independent of simulation."""
    spec = resolve_workbench(c)
    if not spec.direct:
        return GOALS, [g.destination or g.relation for g in GOALS], list(range(len(GOALS)))
    if spec.is_chain:
        if spec.holdout is not None:
            raise ValueError("Chains do not support holdout exclusion")
        chains, names = resolve_chains(c.get("chains"))
        return chains, names, list(range(len(chains)))
    sides = SIDES[:spec.trays]
    goals = direct_goals(spec.objects, sides)
    if spec.touch:
        goals += tuple(Goal("touch", name) for name in spec.objects)
    if spec.fixtures:
        goals += FIXTURE_COMMANDS
    if spec.loaded_drop:
        goals += tuple(Goal("drop", "drop", side) for side in sides)
    names = [(g.destination or g.relation) if not spec.multi_object
             else g.subject+"_"+(g.destination or g.relation)
             for g in goals]
    if spec.holdout is not None:
        if not spec.multi_object:
            raise ValueError("Holdout exclusion requires a multi-object scene")
        if spec.holdout not in [name for name, g in zip(names, goals, strict=True) if g.destination]:
            raise ValueError("Choose one held-out object and destination")
    return goals, names, [i for i, name in enumerate(names) if name != spec.holdout]


def goal_vectors(w, goals):
    """Encode the same ordered goals for training and frozen inference."""
    spec = resolve_workbench(w.sort)
    mode = w.sort.get("goal_encoder", "bits")
    if (len(spec.objects) > 2 or spec.touch) and mode == "bits":
        raise ValueError("Tabletop requests require a dense encoder")
    return encode_goals(goals, mode=mode,
                        direct=spec.direct, interactions=spec.fixtures, trays=TRAYS)
