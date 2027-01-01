"""One mounted wrist scene for CPU, Warp and offline video.

Older saved runs have no mount section. Keep their virtual viewpoint, robot
inertia and single yellow sponge. The mount and camera live on a welded
child, so MuJoCo accumulates their off-axis inertia without overriding the
explicit fitted inertia of the gripper. Dimensions follow Menagerie's
robotstudio_so101 mount with a provisional 32 mm PCB and lens.
"""
from pathlib import Path

import mujoco
import numpy as np

from src.tasks import drawer, sponge_machine


SO101 = Path(__file__).resolve().parents[2] / "so101"
JAW_MATERIALS = ("wrist_roll_follower_so101_v1_material", "moving_jaw_so101_v1_material")
LAYERS = ("sponge_foam", "sponge_scrub")


def mounted(w):
    return "mount" in w and w.mount.enabled


def layer_shapes(half, fraction):
    """Return local half-height and center Z for foam and scrub, for tensors or scalars."""
    return ((half*(1-fraction), -half*fraction), (half*fraction, half*(1-fraction)))


def resize_sponge(model, w, half):
    """Keep CPU replay and overview geometry aligned with the sampled GPU box."""
    model.geom("cube_geom").size[:] = half
    names = ["cube_geom"]
    if mounted(w):
        names.extend(LAYERS)
        shapes = layer_shapes(half[2], w.mount.scrub_fraction)
        for name, (height, center) in zip(LAYERS, shapes, strict=True):
            geom = model.geom(name)
            geom.size[:] = [half[0], half[1], height]
            geom.pos[2] = center
    for name in names:
        geom = model.geom(name)
        model.geom_rbound[geom.id] = np.linalg.norm(geom.size)
        model.geom_aabb[geom.id, 3:] = geom.size


def _assembly(spec, mount):
    if min(mount.bracket_kg, mount.board_kg, mount.lens_kg) <= 0:
        raise ValueError("Bracket, PCB and lens masses must be positive")
    for name in JAW_MATERIALS:
        spec.material(name).rgba = [mount.white]*3+[1]
    mesh = SO101 / "assets/wrist_roll_follower_so101_camera_mount.stl"
    spec.add_mesh(name="wrist_bracket", file=str(mesh))
    payload = spec.body("gripper").add_body(name="wrist_payload")
    payload.add_geom(name="wrist_bracket", type=mujoco.mjtGeom.mjGEOM_MESH,
                     meshname="wrist_bracket", pos=[0, -.000218, .00095], quat=[0, 1, 0, 0],
                     mass=mount.bracket_kg, group=2, contype=0, conaffinity=0,
                     material=JAW_MATERIALS[0])
    quat = list(mount.camera_quat)
    payload.add_geom(name="wrist_pcb", type=mujoco.mjtGeom.mjGEOM_BOX,
                     pos=[-.00101, .05958, -.04515], quat=quat, size=[.016, .016, .0008],
                     mass=mount.board_kg, group=2, contype=0, conaffinity=0, rgba=[.08, .10, .09, 1])
    # The optical center is inside the barrel. Only the overview should draw it.
    lens_pos = [-.00298, .05669, -.04954]
    radius, half_length = .007, .00475
    payload.add_geom(name="wrist_lens", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                     pos=lens_pos, quat=quat, size=[radius, half_length, 0],
                     mass=mount.lens_kg, group=5, contype=0, conaffinity=0, rgba=[.06, .06, .06, 1])
    # Simple contact envelopes, separate from the inertia-carrying visual parts.
    payload.add_geom(name="bracket_contact", type=mujoco.mjtGeom.mjGEOM_BOX, group=3,
                     pos=[-.0025, .03, -.03], size=[.015, .015, .003], mass=0)
    payload.add_geom(name="camera_contact", type=mujoco.mjtGeom.mjGEOM_BOX, group=3,
                     pos=[-.001, .06, -.04], quat=quat, size=[.021, .021, .003], mass=0)
    payload.add_geom(name="lens_contact", type=mujoco.mjtGeom.mjGEOM_BOX, group=3,
                     pos=lens_pos, quat=quat, size=[radius, radius, half_length], mass=0)


def _sponge(spec, mount):
    if not 0 < mount.scrub_fraction < 1:
        raise ValueError("Scrub layer must occupy part of the sponge")
    collision = spec.geom("cube_geom")
    collision.group = 3
    x, y, z = collision.size
    colors = (mount.foam_rgb, mount.scrub_rgb)
    for name, color, (height, center) in zip(LAYERS, colors, layer_shapes(z, mount.scrub_fraction), strict=True):
        spec.body("cube").add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, group=2,
                                   size=[x, y, height], pos=[0, 0, center], rgba=[*color, 1],
                                   mass=0, contype=0, conaffinity=0)


def wrist_arm(w):
    """Compile just the arm with the saved payload for encoder compliance."""
    spec = mujoco.MjSpec.from_file(str(SO101 / "scene.xml"))
    if mounted(w):
        _assembly(spec, w.mount)
    return spec.compile()


def lift_scene(w):
    spec = mujoco.MjSpec.from_file("so101/scene_lift.xml")
    if drawer.enabled(w):
        drawer.add_drawer(spec, w.drawer)
    if sponge_machine.enabled(w):
        sponge_machine.add_machine(spec, w.machine)
    if "sort" in w:
        from src.policy.instruction import SUBJECTS, TABLETOP, uses_controls, uses_pair
        from src.workbench.interactions import add_controls
        from src.workbench.sort import add_trays
        from src.workbench.world import add_object

        add_trays(spec, w)
        if uses_pair(w):
            # Keep the loose boxes clear of the workspace arm bank until reset.
            subjects = TABLETOP if w.sort.study == "tabletop" else SUBJECTS
            for i, name in enumerate(subjects[1:]):
                add_object(spec, name).pos = [1.+i, -1., 1.]
        if uses_controls(w):
            add_controls(spec, w)
    hand = spec.body("gripper")
    if mounted(w):
        _assembly(spec, w.mount)
        _sponge(spec, w.mount)
        hand.add_camera(name="wrist", pos=list(w.mount.camera_pos),
                        quat=list(w.mount.camera_quat), fovy=w.fovy)
    else:
        hand.add_camera(name="wrist", pos=list(w.camera_pos), xyaxes=list(w.camera_axes), fovy=w.fovy)
    if "checker" in w and w.checker.enabled:
        grid = w.checker
        # Equal shades give a plain tabletop for matched contrast ablations.
        if not (0 < grid.square_m and 0 <= grid.dark <= grid.light <= 1):
            raise ValueError("Invalid wrist checkerboard pitch or brightness")
        tex = spec.texture("groundplane")
        tex.rgb1 = [grid.dark]*3
        tex.rgb2 = [grid.light]*3
        tex.mark = mujoco.mjtMark.mjMARK_NONE
        mat = spec.material("groundplane")
        mat.reflectance = 0.
        # Two cells per texture period, infinite plane UVs in half meters.
        mat.texrepeat = [1/grid.square_m]*2
    return spec
