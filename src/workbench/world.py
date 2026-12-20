"""Reproducible CPU scenes. Geometry uses metres, positive Y is the arm's left.

Each layout reserves the entire swept volume of the drawer. Other fixtures
occupy disjoint 124 mm squares. Objects start flat, one per source. Only
unoccupied destinations are offered. The goal never changes the reset.
"""
from dataclasses import dataclass
from math import cos, pi, sin

import mujoco
import numpy as np

from src.policy.settings import config
from src.sim.scene import lift_scene
from src.tasks.drawer import add_cabinet


def _geom_name(subject):
    return "cube_geom" if subject == "sponge" else subject


def settings(overrides=()):
    return config(["+workbench=default", *overrides])


# Half extents, mass (kg), RGB. The sponge always comes from the lift XML.
OBJECTS = {
    "brick": ((.026, .016, .014), .018, (.85, .17, .11)),
    "block": ((.018, .018, .018), .025, (.10, .36, .86)),
    "eraser": ((.024, .012, .010), .014, (.88, .43, .69)),
}
# Rim above the support, support height, RGB.
FIXTURES = {
    "teal_tray": (.012, .006, (.08, .57, .53)),
    "orange_tray": (.012, .006, (.92, .47, .12)),
    "teal_box": (.053, .006, (.08, .57, .53)),
    "orange_box": (.053, .006, (.92, .47, .12)),
    "platform": (0., .035, (.49, .35, .76)),
}
LAYOUTS = ("retrieve", "sort", "search", "arrange")
RELATIONS = ("hold", "open", "close", "inside", "on")
ENTITIES = (None, "sponge", *OBJECTS, "drawer", *FIXTURES)


@dataclass(frozen=True)
class Goal:
    relation: str
    subject: str
    destination: str | None = None

    def encode(self):
        """Stable categorical indices. No poses, sources, visibility or stage."""
        return (RELATIONS.index(self.relation), ENTITIES.index(self.subject),
                ENTITIES.index(self.destination))

    def __str__(self):
        args = self.subject if self.destination is None else f"{self.subject}, {self.destination}"
        return f"{self.relation.upper()}({args})"


@dataclass(frozen=True)
class Support:
    geom: str
    # Interior limits relative to the moving support geom, in metres.
    low: tuple[float, float]
    high: tuple[float, float]
    rim: float

    def center(self, model, data):
        gid = model.geom(self.geom).id
        return data.geom_xpos[gid] + [0., 0., model.geom_size[gid, 2]]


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


def _fixture(spec, name, xy):
    rim, height, color = FIXTURES[name]
    body = spec.worldbody.add_body(name=name, pos=[*xy, 0])

    def box(part, pos, size):
        body.add_geom(name=name+part, type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=pos, size=size, rgba=[*color, 1])

    half, wall = .062, .004
    box("_base", [0, 0, height/2], [half, half, height/2])
    if rim:
        z = height+rim/2
        for sign in (-1, 1):
            edge = sign*(half-wall/2)
            box(f"_x{sign}", [edge, 0, z], [wall/2, half, rim/2])
            box(f"_y{sign}", [0, edge, z], [half-wall, wall/2, rim/2])
        half -= wall
    return Support(name+"_base", (-half, -half), (half, half), rim)


def _drawer(spec, y, cfg):
    add_cabinet(spec, cfg, y=y)
    # The front and back panels are asymmetric about the moving tray origin.
    base = spec.geom("tray")
    front, back, side = (spec.geom(n) for n in ("drawer_front", "drawer_back", "tray_left"))
    xmin = front.pos[0]+front.size[0]-base.pos[0]
    xmax = back.pos[0]-back.size[0]-base.pos[0]
    hy = side.pos[1]-side.size[1]
    rim = front.pos[2]+front.size[2]-base.pos[2]-base.size[2]
    return Support("tray", (xmin, -hy), (xmax, hy), rim)


def _layout(layout, rng, spec, cfg):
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
        names = ["teal_tray", "orange_tray", "table", "table"]
    else:
        supports["drawer"] = _drawer(spec, side*rng.uniform(.082, .095), cfg)
        cells = [(x, -side*y) for x, y in lane]
        rng.shuffle(cells)
        if layout == "search":
            names = ["teal_box", "orange_box"]
        elif layout == "retrieve":
            names = [rng.choice(["teal_tray", "orange_tray"]), "table"]
        else:
            names = ["platform", rng.choice(["teal_box", "orange_tray"])]
            opened = rng.choice([0., cfg.travel_m])
    slots = []
    for name, xy in zip(names, cells, strict=True):
        xy = np.array(xy) + rng.uniform(-.005, .005, 2)
        if name != "table":
            supports[str(name)] = _fixture(spec, name, xy)
        slots.append((str(name), xy))
    if layout in ("retrieve", "arrange"):
        slots.append(("drawer", None))
    if layout == "arrange":
        rng.shuffle(slots)
    return supports, slots[-2:], opened


def generate(seed, cfg, layout=None):
    """Build a fresh MjModel and initialized MjData, including servo filter state."""
    if layout is None:
        layout = LAYOUTS[seed % len(LAYOUTS)]
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout {layout}")
    w = cfg.lift
    if w.machine.enabled or w.drawer.enabled or not w.mount.enabled:
        raise ValueError("Workbench requires the mounted lift scene without a task fixture")
    rng = np.random.default_rng(seed)
    spec = lift_scene(w)
    supports, slots, opened = _layout(layout, rng, spec, w.drawer)
    other = str(rng.choice(list(OBJECTS)))
    half, mass, rgb = OBJECTS[other]
    body = spec.worldbody.add_body(name=other)
    body.add_freejoint(name=other+"_joint")
    body.add_geom(name=other, type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=mass,
                  rgba=[*rgb, 1], friction=[1.2, .01, .001], condim=6, solref=[.01, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    if "drawer" in supports:
        data.joint("drawer_slide").qpos[0] = opened
    pose = np.array(cfg.workbench.start)
    pose[0] += rng.uniform(-.25, .25)
    if layout == "search":
        # Begin facing away from both boxes. The two contents are randomized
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
            center[0] -= .012  # clearance from the roof at full travel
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
