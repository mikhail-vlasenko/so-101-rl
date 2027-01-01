"""Reproducible CPU scenes. Geometry uses metres, positive Y is the arm's left.

Each layout reserves the entire swept volume of the drawer. Other fixtures
occupy disjoint 124 mm squares. Objects start flat, one per source. Only
unoccupied destinations are offered. The goal never changes the reset.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

from src.policy.settings import config
from src.tasks.drawer import add_cabinet, SPAWN_OFFSET_X
from src.tasks.placement import Support, add_support


def _geom_name(subject):
    return "cube_geom" if subject == "sponge" else subject


def settings(overrides=()):
    return config(["+workbench=default", *overrides])


# Half extents (m), mass (kg), RGB. The sponge always comes from the lift XML.
# See research/tabletop_catalog.md for retail sizes and carton crush risks.
OBJECTS = {
    "brick": ((.026, .016, .014), .018, (.85, .17, .11)),
    "block": ((.018, .018, .018), .025, (.10, .36, .86)),
    "eraser": ((.024, .012, .010), .014, (.97, .29, .52)),
    "cards": ((.02225, .016, .0095), .020, (.34, .88, .025)),
    "staples": ((.0305, .014, .007), .025, (.31, .065, .61)),
}
TRAY_COLORS = {"teal_tray": (.08, .57, .53), "orange_tray": (.92, .47, .12)}
TRAYS = tuple(TRAY_COLORS)
LAYOUTS = ("retrieve", "sort", "search", "arrange")
RELATIONS = ("hold", "open", "close", "inside", "on")
# Stable CPU instruction IDs, including fixtures in saved scenes.
ENTITY_IDS = {name: i for i, name in enumerate((
    None, "sponge", "brick", "block", "eraser", "drawer", *TRAYS, "cards", "staples", "platform"))}


@dataclass(frozen=True)
class Goal:
    relation: str
    subject: str
    destination: str | None = None

    def encode(self):
        """Stable categorical indices. No poses, sources, visibility or stage."""
        return (RELATIONS.index(self.relation), ENTITY_IDS[self.subject],
                ENTITY_IDS[self.destination])

    def __str__(self):
        args = self.subject if self.destination is None else f"{self.subject}, {self.destination}"
        return f"{self.relation.upper()}({args})"


@dataclass
class World:
    seed: int
    layout: str
    model: mujoco.MjModel
    data: mujoco.MjData
    supports: dict[str, Support]
    sources: dict[str, str]
    goals: tuple[Goal, ...]

    def geom(self, subject):
        return self.model.geom(_geom_name(subject)).id


def add_fixture(spec, name, xy, tray):
    # Use the same wall, rim and floor dimensions as the exchange trays.
    if name == "platform":
        rim, height, color = 0., .035, (.49, .35, .76)
    else:
        rim, height, color = tray.rim, tray.base_height, TRAY_COLORS[name]
    return add_support(spec, name, xy, half=.062, height=height, rim=rim, wall=tray.wall, color=color)


def _layout(layout, rng, spec, w):
    """Return supports, two source positions and the initial drawer displacement."""
    side = rng.choice([-1, 1])
    supports = {}
    opened = 0.
    # Leave clearance for the rotating shoulder at the nearer two corners.
    lane = [(.132, .116), (.270, .094)]
    if layout == "sort":
        # Permute both trays and both loose objects across all four corners.
        cells = [(x, sign*y) for x, y in lane for sign in (-1, 1)]
        rng.shuffle(cells)
        names = [*TRAYS, "table", "table"]
    else:
        supports["drawer"] = add_cabinet(spec, w.drawer, y=side*rng.uniform(.082, .095))
        cells = [(x, -side*y) for x, y in lane]
        rng.shuffle(cells)
        if layout == "search":
            names = TRAYS
        elif layout == "retrieve":
            names = [rng.choice(TRAYS), "table"]
        else:
            names = ["platform", rng.choice(TRAYS)]
            opened = rng.choice([0., w.drawer.travel_m])
    slots = []
    for name, xy in zip(names, cells, strict=True):
        xy = np.array(xy) + rng.uniform(-.005, .005, 2)
        if name != "table":
            supports[str(name)] = add_fixture(spec, name, xy, w.machine)
        slots.append((str(name), xy))
    if layout in ("retrieve", "arrange"):
        slots.append(("drawer", None))
    if layout == "arrange":
        rng.shuffle(slots)
    return supports, slots[-2:], opened


def add_object(spec, other):
    import mujoco

    half, mass, rgb = OBJECTS[other]
    body = spec.worldbody.add_body(name=other)
    body.add_freejoint(name=other+"_joint")
    body.add_geom(name=other, type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=mass,
                  rgba=[*rgb, 1], friction=[1.2, .01, .001], condim=6, solref=[.01, 1])
    return body


def generate(seed, cfg, layout=None):
    """Build a fresh MjModel and initialized MjData, including servo filter state."""
    import mujoco
    from src.sim.scene import lift_scene

    if layout is None:
        layout = LAYOUTS[seed % len(LAYOUTS)]
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout {layout}")
    w = cfg.lift
    if w.machine.enabled or w.drawer.enabled or not w.mount.enabled:
        raise ValueError("Workbench requires the mounted lift scene without a task fixture")
    rng = np.random.default_rng(seed)
    spec = lift_scene(w)
    supports, slots, opened = _layout(layout, rng, spec, w)
    other = str(rng.choice(list(OBJECTS)))
    add_object(spec, other)
    model = spec.compile()
    data = mujoco.MjData(model)
    if "drawer" in supports:
        data.joint("drawer_slide").qpos[0] = opened
    pose = np.array(cfg.workbench.start)
    pose[0] += rng.uniform(-.25, .25)
    if layout == "search":
        # Begin facing away from both trays. The two contents are randomized
        # independently of this pose and the requested object.
        pose[0] = np.sign(slots[0][1][1])*rng.uniform(.73, .82)
        pose[4] = 1.5
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = data.ctrl[:] = data.act[:] = pose
    mujoco.mj_forward(model, data)

    sources = {}
    rng.shuffle(slots)
    for name, (source, xy) in zip(("sponge", other), slots, strict=True):
        sources[name] = source
        center = np.array([*xy, 0.]) if source == "table" else supports[source].center(model, data)
        center[:2] += rng.uniform(-.006, .006, 2)
        if source == "drawer":
            center[0] += SPAWN_OFFSET_X
        yaw = pi/2 + rng.uniform(-.18, .18) if source == "drawer" else rng.uniform(-pi, pi)
        obj = "cube" if name == "sponge" else name
        center[2] += model.geom(_geom_name(name)).size[2]
        data.joint(obj+"_joint").qpos[:] = [*center, cos(yaw/2), 0., 0., sin(yaw/2)]
    mujoco.mj_forward(model, data)
    goals = [Goal("on" if dest == "platform" else "inside", name, dest)
             for dest in supports if dest not in sources.values() for name in sources]
    if layout == "retrieve":
        goals.sort(key=lambda g: sources[g.subject] != "drawer")
    goals.extend(Goal("hold", name) for name in sources)
    if "drawer" in supports:
        goals.append(Goal("close" if opened else "open", "drawer"))
    return World(seed, layout, model, data, supports, sources, tuple(goals))
