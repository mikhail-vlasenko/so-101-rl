"""Direct Workbench commands appended after motor state, constant across stages."""

SIDES = ("left", "right")
SUBJECTS = ("sponge", "brick")


def uses_pair(w):
    return "sort" in w and "study" in w.sort and w.sort.study != "direction"


def encode(goal):
    return [goal.relation == "hold", goal.relation == "inside",
            *(goal.subject == name for name in SUBJECTS),
            *(goal.destination == name for name in SIDES)]


def subject_bits(state):
    return state[:, -len(SIDES)-len(SUBJECTS):-len(SIDES)]
