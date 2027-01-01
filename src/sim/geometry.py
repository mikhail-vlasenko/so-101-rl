"""Sponge spawn orientations and jaw contacts shared by CPU MuJoCo and Warp."""
import numpy as np

# Evaluation site and render indicator for the tag-free live channel.
CUBE_TAG_SITE_NAME = "cube_tag"
GRASP_MAX_DISTANCE_M = 0.05

# Warp contact flags. The table and tray both interrupt a free lift, but
# only the tray floor can support a placement. Rim contact is neutral.
SUPPORT_CONTACT = 4
FOREIGN_CONTACT = 8
HANDLE_CONTACT = 32
TRAY_CONTACT = 64
SWITCH_CONTACT = 128


# Resting orientations of the box: which body axis is vertical (with sign) and
# the matching half-extent index for the rest height. Quats are the 90-degree
# tilts (or identity/flip for z) that put that axis vertical; a uniform yaw is
# composed on top in sample_cube_orientation.
_S = np.sqrt(0.5)
REST_FACES = {
    "x_down": (np.array([_S, 0.0, _S, 0.0]), 0),   # +x -> -z
    "x_up": (np.array([_S, 0.0, -_S, 0.0]), 0),
    "y_up": (np.array([_S, _S, 0.0, 0.0]), 1),
    "y_down": (np.array([_S, -_S, 0.0, 0.0]), 1),
    "z_up": (np.array([1.0, 0.0, 0.0, 0.0]), 2),   # flat on the largest face
    "z_down": (np.array([0.0, 1.0, 0.0, 0.0]), 2),
}

FIXED_JAW_NAMES = [
    "fixed_jaw_box1", "fixed_jaw_box2", "fixed_jaw_box3",
    "fixed_jaw_box4", "fixed_jaw_box5", "fixed_jaw_box6",
    "fixed_jaw_box7", "fixed_jaw_sph_tip1", "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
]
MOVING_JAW_NAMES = [
    "moving_jaw_box1", "moving_jaw_box2", "moving_jaw_box3",
    "moving_jaw_sph_tip1", "moving_jaw_sph_tip2", "moving_jaw_sph_tip3",
]


# A regular hexagonal prism has three opposing side pairs and two end caps.
HEX_COS = 3**.5/2
HEX_AXES = np.array([[HEX_COS, .5, 0.], [0., 1., 0.], [0., 0., 1.], [HEX_COS, -.5, 0.]])


def is_hexagonal(model, root):
    return model.body(root).name == "pad"


def _dominant_loaded_cube_face(
        cube_rotation: np.ndarray,
        world_normals: list[np.ndarray],
        normal_forces: list[float], *, hexagonal=False,
) -> tuple[int, int] | None:
    """Return the object face carrying most of one jaw's normal contact load.

    A face is ``(axis, sign)`` in the free body frame.  Summing load per face
    makes the result insensitive to the number of small collision geoms used
    to approximate each jaw.  Unloaded/touching-only contacts do not constitute
    a grip.
    """
    if len(world_normals) != len(normal_forces):
        raise ValueError("world_normals and normal_forces must have equal length")
    face_loads = np.zeros((4 if hexagonal else 3, 2))
    for world_normal, normal_force in zip(world_normals, normal_forces):
        if normal_force < 0.0:
            raise ValueError("normal contact force must be non-negative")
        local_normal = cube_rotation.T @ world_normal
        if hexagonal:
            local_normal = HEX_AXES @ local_normal
        axis = int(np.argmax(np.abs(local_normal)))
        sign_index = int(local_normal[axis] > 0.0)
        face_loads[axis, sign_index] += normal_force
    flat_index = int(np.argmax(face_loads))
    axis, sign_index = np.unravel_index(flat_index, face_loads.shape)
    if face_loads[axis, sign_index] <= 0.0:
        return None
    return int(axis), 1 if sign_index else -1


def _cube_faces_opposed(
        fixed_face: tuple[int, int] | None,
        moving_face: tuple[int, int] | None,
) -> bool:
    """Whether two loaded jaw contacts act on opposite faces of the box."""
    return (fixed_face is not None
            and moving_face is not None
            and fixed_face[0] == moving_face[0]
            and fixed_face[1] == -moving_face[1])


def opposed_grip(model, data, geom, jaws, fixed):
    """Sum loads across the target free body, including any sliding panels."""
    import mujoco

    root = model.geom_bodyid[geom]
    hexagonal = is_hexagonal(model, root)
    fixed_normals = []
    fixed_forces = []
    moving_normals = []
    moving_forces = []
    wrench = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        if model.body_rootid[model.geom_bodyid[contact.geom1]] == root:
            other = contact.geom2
            cube_normal = contact.frame[:3]
        elif model.body_rootid[model.geom_bodyid[contact.geom2]] == root:
            other = contact.geom1
            cube_normal = -contact.frame[:3]
        else:
            continue
        if other not in jaws:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        normal_force = abs(float(wrench[0]))
        if other in fixed:
            fixed_normals.append(cube_normal.copy())
            fixed_forces.append(normal_force)
        else:
            moving_normals.append(cube_normal.copy())
            moving_forces.append(normal_force)

    cube_rotation = data.xmat[root].reshape(3, 3)
    fixed_face = _dominant_loaded_cube_face(
        cube_rotation, fixed_normals, fixed_forces, hexagonal=hexagonal)
    moving_face = _dominant_loaded_cube_face(
        cube_rotation, moving_normals, moving_forces, hexagonal=hexagonal)
    return _cube_faces_opposed(fixed_face, moving_face)
