"""Compositional multi-step chains built from the shared tabletop's atomic goals."""
from src.workbench.world import Goal

FIXTURE_COMMANDS = (
    Goal("open", "drawer"),
    Goal("close", "drawer"),
    Goal("high", "switch"),
    Goal("low", "switch"),
)
CHAINS = {
    "switch_then_drawer": (
        Goal("high", "switch"),
        Goal("open", "drawer"),
    ),
    "drawer_then_sponge_left": (
        Goal("open", "drawer"),
        Goal("inside", "sponge", "left"),
    ),
    "switch_then_brick_right": (
        Goal("high", "switch"),
        Goal("inside", "brick", "right"),
    ),
    "switch_drawer_sponge_left": (
        Goal("high", "switch"),
        Goal("open", "drawer"),
        Goal("inside", "sponge", "left"),
    ),
}
DEFAULT_CHAINS = tuple(CHAINS)


def resolve_chains(selected):
    """Return ordered (chains, names) for the requested chain keys."""
    keys = DEFAULT_CHAINS if selected is None else tuple(selected)
    if not keys:
        raise ValueError("Select at least one chain for study=chains")
    unknown = [name for name in keys if name not in CHAINS]
    if unknown:
        raise ValueError(f"Unknown Workbench chains: {unknown}")
    return tuple(CHAINS[name] for name in keys), list(keys)


def atomic_vocabulary(direct_goals_fn, subjects, sides):
    """All ten atomic commands shared by interactions and chains."""
    return direct_goals_fn(subjects, sides) + FIXTURE_COMMANDS
