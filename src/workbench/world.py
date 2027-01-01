"""Reproducible CPU scenes. Geometry uses metres, positive Y is the arm's left.

Each layout reserves the entire swept volume of the drawer. Other fixtures
occupy disjoint 124 mm squares. Objects start flat, one per source. Only
unoccupied destinations are offered. The goal never changes the reset.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import cos, pi, sin

import numpy as np

from src.policy.settings import config
from src.sim.geometry import HEX_COS, is_hexagonal
from src.tasks.drawer import add_cabinet, SPAWN_OFFSET_X
from src.tasks.placement import Support, add_support


def _geom_name(subject):
    return "cube_geom" if subject == "sponge" else subject


def settings(overrides=()):
    return config(["+workbench=default", *overrides])


# Nominal half dimensions in the free body's frame, mass in kg and RGB.
# The charger dimensions describe its housing. The blades extend along +X.
# Mesh compilation can permute local axes, so never read grasp width from
# a compiled mesh's geom_size. See research/tabletop_catalog.md.
OBJECTS = {
    "brick": ((.026, .016, .014), .018, (.85, .17, .11)),
    "charger": ((.018, .016, .015), .034, (.10, .36, .86)),
    "eraser": ((.026, .013, .011), .016, (.97, .29, .52)),
    "pad": ((.021, .021*HEX_COS, .011), .019, (.34, .88, .025)),
    "carton": ((.029, .018, .014), .012, (.38, .08, .70)),
}


def half_size(model, name):
    if name == "sponge":
        return model.geom("cube_geom").size
    return np.asarray(OBJECTS[name][0])


def object_geoms(model, name):
    """All physical parts of one free joint, including sliding children."""
    root = model.geom(_geom_name(name)).bodyid[0]
    return tuple(np.flatnonzero((model.body_rootid[model.geom_bodyid] == root) & (model.geom_contype != 0)))


def visible_geoms(model, name):
    from src.sim.scene import LAYERS
    if name == "sponge":
        return tuple(model.geom(layer).id for layer in LAYERS)
    return object_geoms(model, name)


def contact_frames(model, names):
    """For each geom, map contacts to a target ID, free body and face layout."""
    frames = np.zeros((model.ngeom, 3), dtype=np.int32)
    frames[:, 0] = np.arange(model.ngeom)
    for name in names:
        geom = model.geom(_geom_name(name))
        frames[list(object_geoms(model, name))] = [geom.id, geom.bodyid[0], is_hexagonal(model, geom.bodyid[0])]
    return frames


def bounds(model, data, parts):
    """Conservative world AABB across all current parts, including prongs."""
    ids = list(parts)
    rot = data.geom_xmat[ids].reshape(-1, 3, 3)
    box = model.geom_aabb[ids]
    center = data.geom_xpos[ids] + (rot @ box[:, :3, None]).squeeze(-1)
    half = (abs(rot) @ box[:, 3:, None]).squeeze(-1)
    lo, hi = (center-half).min(0), (center+half).max(0)
    return (lo+hi)/2, (hi-lo)/2


TRAY_COLORS = {"teal_tray": (.08, .57, .53), "orange_tray": (.92, .47, .12)}
TRAYS = tuple(TRAY_COLORS)
LAYOUTS = ("retrieve", "sort", "search", "arrange")
RELATIONS = ("hold", "open", "close", "inside", "on")
# Do not recycle retired IDs 3, 8 and 9 in saved CPU instructions.
ENTITY_IDS = {None: 0, "sponge": 1, "brick": 2, "eraser": 4, "drawer": 5,
              TRAYS[0]: 6, TRAYS[1]: 7, "platform": 10, "charger": 11, "pad": 12, "carton": 13}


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


def _rounded_case(half, radius):
    # Sample an octant at each corner. The convex hull connects the arcs
    # with flat pads and leaves the gap between the separate blades open.
    rays = np.array([v for v in product(range(4), repeat=3) if sum(v) == 3], dtype=float)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    corners = np.array(list(product((-1, 1), repeat=3)))
    return (np.array(half)-radius+radius*rays)*corners[:, None, :]


def add_object(spec, other, *, crushable=False):
    import mujoco

    half, mass, rgb = OBJECTS[other]
    x, y, z = half
    body = spec.worldbody.add_body(name=other)
    body.add_freejoint(name=other+"_joint")

    rolling = .003 if other == "carton" else .001

    def part(parent, name, size, kg, *, pos=(0., 0., 0.), vertices=None):
        geom = parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size,
                               pos=pos, mass=kg, rgba=[*rgb, 1], friction=[1.2, .01, rolling],
                               condim=6, solref=[.01, 1])
        if vertices is not None:
            spec.add_mesh(name=name, uservert=np.asarray(vertices).ravel().tolist())
            geom.type = mujoco.mjtGeom.mjGEOM_MESH
            geom.meshname = name
        return geom

    def prism(points, foot):
        # Mesh-on-box contacts can alternate between corners after release.
        # An inset 1 mm sole gets the primitive box manifold on a flat tray.
        depth = .001
        vertices = [(a, b, h) for a, b in points for h in (-z+depth, z)]
        part(body, other, half, mass, vertices=vertices)
        part(body, other+"_sole", (*foot, depth/2), 0., pos=(0., 0., -z+depth/2))

    if other == "charger":
        blade = (.008, .001, .0032)
        blade_mass = .0015
        case = part(body, other, half, mass-2*blade_mass, vertices=_rounded_case(half, .005))
        # Override priority-1 jaw friction for the slick plastic housing.
        case.priority = 2
        case.friction = [.65, .006, .0005]
        for i, sign in enumerate((-1, 1)):
            part(body, f"blade_{i}", blade, blade_mass, pos=(x+blade[0], sign*.00635, 0.))
    elif other == "eraser":
        # Narrow from 34 to 18 mm in plan, keeping the central grasp width.
        prism([(a*x, b*(y-a*.004)) for a, b in product((-1, 1), repeat=2)], (.024, .009))
    elif other == "pad":
        prism([(x*cos(i*pi/3), x*sin(i*pi/3)) for i in range(6)], (.013, .013))
    elif other == "carton" and crushable:
        # Two telescoping half shells. The joint retains plastic set after
        # 1 mm of elastic travel. Armature slows only the internal motion to
        # keep a hard squeeze stable at 150 Hz. The fit is illustrative.
        shell = (x, y/2, z)
        part(body, other, shell, mass/2, pos=(0., -y/2, 0.))
        panel = body.add_body(name="carton_panel", pos=[0., y/2, 0.])
        panel.add_joint(name="carton_crush", type=mujoco.mjtJoint.mjJNT_SLIDE,
                        axis=[0, -1, 0], limited=True, range=[0., .007],
                        stiffness=3000., springyield=.001, damping=10., armature=.04,
                        solref_limit=[.014, 1.], solimp_limit=[.999, .999, .001, .5, 2.])
        part(panel, "carton_panel", shell, mass/2)
    else:
        part(body, other, half, mass)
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
        center[2] += half_size(model, name)[2]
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
