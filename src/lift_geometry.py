"""Sponge spawn orientations and jaw contacts shared by CPU MuJoCo and Warp."""
import numpy as np

# Evaluation site and render indicator for the tag-free live channel.
CUBE_TAG_SITE_NAME = "cube_tag"
GRASP_MAX_DISTANCE_M = 0.05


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
