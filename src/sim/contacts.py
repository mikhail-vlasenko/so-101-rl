"""Contact flags and opposing-face jaw loads shared by wrist tasks."""
from mujoco_warp._src.math import quat_to_mat
import warp as wp

from src.sim.geometry import (FOREIGN_CONTACT, GRASP_MAX_DISTANCE_M, HANDLE_CONTACT, HEX_COS,
                              SUPPORT_CONTACT, SWITCH_CONTACT, TRAY_CONTACT)

# Negative codes in the jaw lookup distinguish non-jaw fixture contacts.
PULL_BAR = -2
TRAY = -3
TRAY_WALL = -4
LOOSE_OBJECT = -5
PADDLE = -6


@wp.kernel
def contacts(count: wp.array[int], ids: wp.array[int], pair: wp.array[wp.vec2i],
              frame: wp.array[wp.mat33], distance: wp.array[float],
              address: wp.array2d[int], force: wp.array2d[float],
              rotation: wp.array2d[wp.quat], jaw: wp.array[int], targets: wp.array[int], floor: int,
              flags: wp.array[int], loads: wp.array3d[float], table_force: wp.array[float],
              frames: wp.array[wp.vec3i], support_targets: wp.array[int]):
    i = wp.tid()
    if i >= count[0]:
        return
    a = pair[i][0]
    b = pair[i][1]
    w = ids[i]
    cube = targets[w]
    # For compound objects, a blade or moving panel has the same target
    # identity as the housing. Other geom IDs pass through unchanged.
    if frames:
        a = frames[a][0]
        b = frames[b][0]
    if a == b:
        return
    if a != cube and b != cube:
        # A non-target object resting on the ground is not an arm strike.
        if jaw[a] == LOOSE_OBJECT or jaw[b] == LOOSE_OBJECT:
            return
        # A closed gripper can hook the bar with its outer collision mesh.
        if distance[i] <= 0.0 and (jaw[a] == PULL_BAR or jaw[b] == PULL_BAR):
            wp.atomic_or(flags, w, HANDLE_CONTACT)
        if distance[i] <= 0.0 and (jaw[a] == PADDLE or jaw[b] == PADDLE):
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
    support = support_targets[w] if support_targets else -1
    goal_support = (other == support) if support >= 0 else (j == TRAY)
    if other == floor or j == TRAY or goal_support:
        if row >= 0 and distance[i] <= 0.0:
            mask = SUPPORT_CONTACT
            if goal_support:
                mask = SUPPORT_CONTACT | TRAY_CONTACT
            wp.atomic_or(flags, w, mask)
    elif j != TRAY_WALL:
        wp.atomic_or(flags, w, FOREIGN_CONTACT)
    if j >= 0:
        wp.atomic_or(flags, w, 1 << j)
        if row >= 0 and row < force.shape[1]:
            normal = frame[i][0] if a == cube else -frame[i][0]
            index = cube
            if frames:
                index = frames[cube][1]
            local = wp.transpose(quat_to_mat(rotation[w, index])) @ normal
            # Each signed projection has its opposite in the neighboring bin.
            # The regular hexagon has three horizontal normal pairs plus Z.
            projections = wp.vec4(local[0], local[1], local[2], 0.0)
            if frames and frames[cube][2] != 0:
                projections[0] = HEX_COS*local[0] + 0.5*local[1]
                projections[3] = HEX_COS*local[0] - 0.5*local[1]
            axis = int(0)
            for k in range(1, 4):
                if wp.abs(projections[k]) > wp.abs(projections[axis]):
                    axis = k
            face = 2 * axis + int(projections[axis] > 0.0)
            wp.atomic_add(loads, w, j, face, wp.abs(force[w, row]))


def grasped(loads, distance_squared):
    load, face = loads.max(-1)
    opposed = ((face[..., 0] ^ 1) == face[..., 1]) & (load > 0).all(-1)
    return opposed & (distance_squared < GRASP_MAX_DISTANCE_M**2)
