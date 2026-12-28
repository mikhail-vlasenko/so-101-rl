"""Contact flags and opposing-face jaw loads shared by wrist tasks."""
from mujoco_warp._src.math import quat_to_mat
import warp as wp

from src.sim.geometry import (FOREIGN_CONTACT, GRASP_MAX_DISTANCE_M, HANDLE_CONTACT,
                              SUPPORT_CONTACT, SWITCH_CONTACT, TRAY_CONTACT)

# Negative codes in the jaw lookup distinguish non-jaw fixture contacts.
PULL_BAR = -2
TRAY = -3
TRAY_WALL = -4
LOOSE_OBJECT = -5
PADDLE = -6
OUTER_JAW = -7


@wp.kernel
def contacts(count: wp.array[int], ids: wp.array[int], pair: wp.array[wp.vec2i],
              frame: wp.array[wp.mat33], distance: wp.array[float],
              address: wp.array2d[int], force: wp.array2d[float],
              rotation: wp.array2d[wp.quat], jaw: wp.array[int], targets: wp.array[int], floor: int,
              flags: wp.array[int], loads: wp.array3d[float], table_force: wp.array[float]):
    i = wp.tid()
    if i >= count[0]:
        return
    a = pair[i][0]
    b = pair[i][1]
    w = ids[i]
    cube = targets[w]
    if a != cube and b != cube:
        # A non-target object resting on the ground is not an arm strike.
        if jaw[a] == LOOSE_OBJECT or jaw[b] == LOOSE_OBJECT:
            return
        # A closed gripper can hook the bar with its outer collision mesh.
        finger = jaw[a] >= 0 or jaw[b] >= 0 or jaw[a] == OUTER_JAW or jaw[b] == OUTER_JAW
        if finger and distance[i] <= 0.0 and (jaw[a] == PULL_BAR or jaw[b] == PULL_BAR):
            wp.atomic_or(flags, w, HANDLE_CONTACT)
        if finger and distance[i] <= 0.0 and (jaw[a] == PADDLE or jaw[b] == PADDLE):
            wp.atomic_or(flags, w, SWITCH_CONTACT)
        if (a == floor or b == floor) and distance[i] <= 0.0:
            wp.atomic_or(flags, w, 16)
            # Elliptic contacts without adhesion have the normal force in
            # the first constraint row. Simultaneous contact points add.
            if table_force:
                normal_row = address[i, 0]
                if normal_row >= 0 and normal_row < force.shape[1]:
                    wp.atomic_add(table_force, w, wp.abs(force[w, normal_row]))
        return
    other = b if a == cube else a
    row = address[i, 0]
    j = jaw[other]
    if other == floor or j == TRAY:
        if row >= 0 and distance[i] <= 0.0:
            mask = SUPPORT_CONTACT
            if j == TRAY:
                mask = SUPPORT_CONTACT | TRAY_CONTACT
            wp.atomic_or(flags, w, mask)
    elif j != TRAY_WALL:
        wp.atomic_or(flags, w, FOREIGN_CONTACT)
    if j >= 0:
        wp.atomic_or(flags, w, 1 << j)
        if row >= 0 and row < force.shape[1]:
            normal = frame[i][0] if a == cube else -frame[i][0]
            local = wp.transpose(quat_to_mat(rotation[w, cube])) @ normal
            axis = int(0)
            for k in range(1, 3):
                if wp.abs(local[k]) > wp.abs(local[axis]):
                    axis = k
            face = 2 * axis + int(local[axis] > 0.0)
            wp.atomic_add(loads, w, j, face, wp.abs(force[w, row]))


def grasped(loads, distance_squared):
    load, face = loads.max(-1)
    opposed = ((face[..., 0] ^ 1) == face[..., 1]) & (load > 0).all(-1)
    return opposed & (distance_squared < GRASP_MAX_DISTANCE_M**2)
