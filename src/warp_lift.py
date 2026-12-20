"""Shared jaw contact loads and lift scoring for fixed-horizon throughput probes.

Consumes the existing shaping=none weights exported by review_warp_cpu.
The replay keeps stepping after success to exercise sustained contacts.
"""
import mujoco
from mujoco_warp._src.math import quat_to_mat
import warp as wp

# Negative codes in the jaw lookup distinguish non-jaw drawer contacts.
PULL_BAR = -2
TRAY = -3


@wp.kernel
def contacts(count: wp.array[int], ids: wp.array[int], pair: wp.array[wp.vec2i],
              frame: wp.array[wp.mat33], distance: wp.array[float],
              address: wp.array2d[int], force: wp.array2d[float],
              rotation: wp.array2d[wp.quat], jaw: wp.array[int], cube: int, floor: int,
              flags: wp.array[int], loads: wp.array3d[float], table_force: wp.array[float]):
    i = wp.tid()
    if i >= count[0]:
        return
    a = pair[i][0]
    b = pair[i][1]
    w = ids[i]
    if a != cube and b != cube:
        # A closed gripper can hook the bar with its outer collision mesh.
        if distance[i] <= 0.0 and (jaw[a] == PULL_BAR or jaw[b] == PULL_BAR):
            wp.atomic_or(flags, w, 32)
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
    if (other == floor or jaw[other] == TRAY) and row >= 0 and distance[i] <= 0.0:
        wp.atomic_or(flags, w, 4)
    if other != floor and jaw[other] != TRAY:
        wp.atomic_or(flags, w, 8)
    j = jaw[other]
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


@wp.func
def _dominant(loads: wp.array3d[float], w: int, jaw: int):
    face = int(-1)
    best = float(0.0)
    for k in range(6):
        if loads[w, jaw, k] > best:
            face = k
            best = loads[w, jaw, k]
    return face


@wp.kernel
def _score(q: wp.array2d[float], sites: wp.array2d[wp.vec3], ee: int, cube: int,
           flags: wp.array[int], loads: wp.array3d[float], prev_z: wp.array[float],
           time_cost: float, tip_coeff: float, jaw_reward: float, closure: float,
           grip: int, low: float, high: float, grasp_dist: float, hold: float,
           progress: float, height: float, bonus: float, tick: wp.array[int],
           rewards: wp.array2d[float], success: wp.array2d[bool]):
    w = wp.tid()
    step = tick[0] - 1
    obj = wp.vec3(q[w, cube], q[w, cube+1], q[w, cube+2])
    dist = wp.length(obj - sites[w, ee])
    fixed = _dominant(loads, w, 0)
    moving = _dominant(loads, w, 1)
    opposed = fixed >= 0 and (fixed ^ 1) == moving
    grasp = opposed and dist < grasp_dist
    reward = time_cost + tip_coeff * dist
    if grasp:
        if (flags[w] & 4) == 0:
            reward += hold
        reward += progress * (obj[2] - prev_z[w])
    elif (flags[w] & 3) != 0:
        reward += jaw_reward
        if opposed:
            reward += closure * wp.clamp((high - q[w, grip]) / (high - low), 0.0, 1.0)
    prev_z[w] = obj[2]
    done = grasp and obj[2] >= height
    success[w, step] = done
    rewards[w, step] = reward + (bonus if done else 0.0)


@wp.kernel
def _proprio(q: wp.array2d[float], v: wp.array2d[float],
             joints: wp.array[int], dof: wp.array[int],
             target: wp.array2d[wp.float64], actions: wp.array2d[float],
             state: wp.array3d[float]):
    w, j = wp.tid()
    state[w, 0, j] = q[w, joints[j]]
    state[w, 1, j] = v[w, dof[j]]
    state[w, 2, j] = actions[w, j]
    state[w, 3, j] = float(target[w, j])


class LiftScore:
    def __init__(self, batch):
        assert batch.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        self.batch = batch
        self.flags = wp.zeros(batch.n, dtype=int)
        self.loads = wp.zeros((batch.n, 2, 6))
        self.jaw = wp.array(batch.trace["jaw"], dtype=int)
        self.cube = int(batch.model.joint("cube_joint").qposadr[0])
        self.prev_z = wp.empty(batch.n)
        self.rewards = wp.empty((batch.n, batch.ticks))
        self.success = wp.empty((batch.n, batch.ticks), dtype=bool)
        self.state = wp.empty((batch.n, 4, batch.model.nu))
        grip = int(batch.trace["gripper"])
        self.grip = int(batch.trace["joints"][grip])
        self.low, self.high = batch.model.joint("gripper").range

    def reset(self):
        wp.copy(self.prev_z, self.batch.q[:, self.cube+2])

    def step(self):
        b = self.batch
        d, t, drive = b.d, b.trace, b.drive
        c = d.contact
        self.flags.zero_()
        self.loads.zero_()
        wp.launch(contacts, d.naconmax, inputs=[
            d.nacon, c.worldid, c.geom, c.frame, c.dist, c.efc_address, d.efc.force,
            d.geom_xquat, self.jaw, int(t["cube"]), int(t["floor"]), self.flags, self.loads, None])
        wp.launch(_score, b.n, inputs=[
            d.qpos, d.site_xpos, int(t["ee"]), self.cube, self.flags, self.loads, self.prev_z,
            float(t["time_cost"]), float(t["tip_coeff"]), float(t["jaw_reward"]),
            float(t["closure"]), self.grip, self.low, self.high, float(t["grasp_dist"]),
            float(t["hold"]), float(t["progress"]), float(t["height"]), float(t["bonus"]),
            b.index, self.rewards, self.success])
        wp.launch(_proprio, d.ctrl.shape, inputs=[
            d.qpos, d.qvel, drive.joints, drive.dof, drive.target, drive.actions, self.state])
