"""Direct Workbench commands appended after motor state, constant across stages."""

SIDES = ("left", "right")
SUBJECTS = ("sponge", "brick")


def mask_channels(study):
    # Sponge, brick, jaws and trays, plus moving drawer and switch when present.
    return 6 if study == "interactions" else 4


def uses_pair(w):
    return "sort" in w and "study" in w.sort and w.sort.study != "direction"


def encode(goal, *, interactions=False):
    bits = [goal.relation == "hold", goal.relation == "inside",
            *(goal.subject == name for name in SUBJECTS),
            *(goal.destination == name for name in SIDES)]
    if interactions:
        bits.extend(goal.relation == command for command in ("open", "close", "high", "low"))
    return bits


def subject_bits(state):
    return state[:, -len(SIDES)-len(SUBJECTS):-len(SIDES)]
