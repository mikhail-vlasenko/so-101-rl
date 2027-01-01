"""Single source of truth for resolving Workbench scene and task settings.

Pure Python (no numpy, torch, hydra or mujoco) so W&B schema publishing, CPU
inference, scene compilation and Warp tasks all interpret a `sort` block
identically, including older saved configs that only stored `study`.
"""
from __future__ import annotations

from dataclasses import dataclass

SIDES = ("left", "right")
SUBJECTS = ("sponge", "brick")
TABLETOP = (*SUBJECTS, "charger", "eraser", "pad", "carton")
CATALOG = TABLETOP  # Ordered pool of supported loose objects; index 0 is always sponge.

_STUDY_DEFAULTS = {
    None: dict(direct=False, objects=("sponge",), trays=2, fixtures=False,
               layout="jitter", touch=False, is_chain=False),
    "direction": dict(direct=True, objects=("sponge",), trays=2, fixtures=False,
                      layout="jitter", touch=False, is_chain=False),
    "selection": dict(direct=True, objects=SUBJECTS, trays=1, fixtures=False,
                      layout="jitter", touch=False, is_chain=False),
    "combined": dict(direct=True, objects=SUBJECTS, trays=2, fixtures=False,
                     layout="jitter", touch=False, is_chain=False),
    "composition": dict(direct=True, objects=SUBJECTS, trays=2, fixtures=False,
                        layout="jitter", touch=False, is_chain=False),
    "interactions": dict(direct=True, objects=SUBJECTS, trays=2, fixtures=True,
                         layout="jitter", touch=False, is_chain=False),
    "chains": dict(direct=True, objects=SUBJECTS, trays=2, fixtures=True,
                   layout="jitter", touch=False, is_chain=True),
    "tabletop": dict(direct=True, objects=TABLETOP, trays=2, fixtures=True,
                     layout="bank", touch=True, is_chain=False),
}


@dataclass(frozen=True)
class WorkbenchSpec:
    direct: bool
    objects: tuple[str, ...]
    trays: int
    fixtures: bool
    layout: str
    touch: bool
    stack: bool
    loaded_drop: bool
    loaded_stack: bool
    is_chain: bool
    crushable_carton: bool
    holdout: str | None
    study: str | None

    @property
    def multi_object(self) -> bool:
        return len(self.objects) > 1

    @property
    def uses_bank(self) -> bool:
        return self.layout == "bank"

    @property
    def has_stack(self) -> bool:
        return self.stack or self.loaded_stack

    @property
    def mask_channels(self) -> int:
        # Sponge (0), second object or unused slot (1), jaws (2), trays (3),
        # optional drawer (4) and switch (5), then any remaining objects.
        base = 6 if self.fixtures else 4
        return base + max(0, len(self.objects) - 2)

    @property
    def segmentation_label(self) -> str:
        if len(self.objects) == 6 and self.fixtures:
            return "six_objects"
        if len(self.objects) > 2:
            return f"{len(self.objects)}_objects"
        return "interactions" if self.fixtures else "tabletop"


def _get(cfg, key, default):
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    return default


def resolve_workbench(sort) -> WorkbenchSpec:
    """Resolve explicit Workbench config fields with boundary fallback for legacy `study`."""
    study = sort["study"] if "study" in sort else None
    if study not in _STUDY_DEFAULTS:
        raise ValueError(f"Unknown Workbench study {study!r}")
    base = _STUDY_DEFAULTS[study]

    direct = bool(_get(sort, "direct", base["direct"]))
    raw_objects = _get(sort, "objects", base["objects"])
    objects = tuple(raw_objects)
    trays = int(_get(sort, "trays", base["trays"]))
    fixtures = bool(_get(sort, "fixtures", base["fixtures"]))
    layout = str(_get(sort, "layout", base["layout"]))
    touch = bool(_get(sort, "touch", base["touch"]))
    stack = bool(_get(sort, "stack", False))
    loaded_drop = bool(_get(sort, "loaded_drop", False))
    loaded_stack = bool(_get(sort, "loaded_stack", False))
    has_chains = "chains" in sort and sort["chains"] is not None
    is_chain = bool(base["is_chain"] or has_chains)
    crushable_carton = bool(_get(sort, "crushable_carton", False))
    holdout = sort["holdout"] if "holdout" in sort else None

    if not objects or objects[0] != "sponge":
        raise ValueError("Workbench objects must be non-empty and start with 'sponge'")
    if len(set(objects)) != len(objects):
        raise ValueError(f"Duplicate objects in Workbench config: {objects}")
    unknown = [name for name in objects if name not in CATALOG]
    if unknown:
        raise ValueError(f"Unknown Workbench objects: {unknown}; expected subset of {CATALOG}")
    if trays not in (1, 2):
        raise ValueError(f"Workbench trays must be 1 or 2, got {trays}")
    if not direct and (len(objects) > 1 or fixtures or trays != 2 or layout != "jitter"
                       or touch or stack or loaded_drop or loaded_stack or is_chain):
        raise ValueError("Color-shuffled sort only supports one sponge, two trays and jitter layout")
    if fixtures and trays != 2:
        raise ValueError("Workbench fixtures require two trays")
    if layout not in ("jitter", "bank"):
        raise ValueError(f"Unknown Workbench layout {layout!r}; expected 'jitter' or 'bank'")
    if layout == "jitter" and len(objects) > 2:
        raise ValueError("Jitter layout supports at most two objects; use layout=bank for 3+ objects")
    if layout == "bank" and (len(objects) < 3 or not fixtures):
        raise ValueError("Bank layout requires at least three objects and fixtures=true")
    if loaded_drop and (not direct or trays != 2 or is_chain):
        raise ValueError("loaded_drop requires direct two-tray non-chain tasks")
    if (stack or loaded_stack) and (not direct or len(objects) < 2 or is_chain):
        raise ValueError("stack and loaded_stack require direct multi-object non-chain tasks")

    return WorkbenchSpec(
        direct=direct,
        objects=objects,
        trays=trays,
        fixtures=fixtures,
        layout=layout,
        touch=touch,
        stack=stack,
        loaded_drop=loaded_drop,
        loaded_stack=loaded_stack,
        is_chain=is_chain,
        crushable_carton=crushable_carton,
        holdout=holdout,
        study=study,
    )
