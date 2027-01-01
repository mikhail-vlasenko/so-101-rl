"""Pre-grasped starts sampled across the tabletop workspace for drop tasks.

Builds a bank of physically settled MuJoCo grasps per object at startup,
distributed across the tabletop (independent of target tray side) so drop
tasks practice carrying, lowering and releasing from realistic mid-air poses.
"""
import mujoco
import numpy as np
import torch

from src.sim.geometry import FIXED_JAW_NAMES, GRASP_MAX_DISTANCE_M, MOVING_JAW_NAMES, opposed_grip
from src.workbench.world import half_size, object_geoms

_ALIGN_OBJECT = np.array([[0., 0., -1.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float64)
_CLOSE_TARGET = -0.15
_OPEN_START = 1.25


def _solve_ik(model, data, joints, dofs, ee_id, target, q_init, q_lo, q_hi):
    q = q_init.copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    down = np.array([0., 0., -1.])
    for _ in range(30):
        data.qpos[joints] = np.clip(q, q_lo, q_hi)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err_pos = target - data.site_xpos[ee_id]
        x_axis = data.site_xmat[ee_id].reshape(3, 3)[:, 0]
        err_ori = np.cross(x_axis, down)
        mujoco.mj_jacSite(model, data, jacp, jacr, ee_id)
        jac = np.vstack([jacp[:, dofs[:5]], 0.12 * jacr[:, dofs[:5]]])
        err = np.concatenate([err_pos, 0.12 * err_ori])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
        q[:5] = np.clip(q[:5] + dq, q_lo[:5], q_hi[:5])
    data.qpos[joints] = q
    mujoco.mj_kinematics(model, data)
    return q, float(np.linalg.norm(data.site_xpos[ee_id] - target))


class LoadedBank:
    """Physically verified mid-air grasped start states per object, side-independent."""

    def __init__(self, env, task, rng, *, per_obj=32):
        model = env.model
        data = mujoco.MjData(model)
        joints = [int(model.jnt_qposadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)]
        dofs = [int(model.jnt_dofadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)]
        q_lo = np.array([model.jnt_range[model.actuator_trnid[j, 0], 0] for j in range(model.nu)])
        q_hi = np.array([model.jnt_range[model.actuator_trnid[j, 0], 1] for j in range(model.nu)])
        ee_id = env.ee_id
        fixed_ids = {model.geom(name).id for name in FIXED_JAW_NAMES}
        jaws = fixed_ids | {model.geom(name).id for name in MOVING_JAW_NAMES}
        jaw_bodies = {model.body("gripper").id, model.body("moving_jaw_so101_v1").id}
        floor_id = model.geom("floor").id

        obj_names = list(task.pair.names) if task.pair else ["sponge"]
        geom_ids = list(task.pair.ids) if task.pair else [env.obj]
        qadrs = [int(model.joint(("cube" if name == "sponge" else name) + "_joint").qposadr[0])
                 for name in obj_names]
        min_z = float(task.c.base_height + task.c.rim)
        arm_seed = np.array(env.w.arm_high, dtype=np.float64)
        x_lo = float(min(task.c.center_x, task.origin[0].item())) - 0.020
        x_hi = float(max(task.c.center_x, task.origin[0].item())) + 0.025
        y_span = float(task.c.pitch) + 0.010

        n_obj = len(obj_names)
        q_phys = np.zeros((n_obj, per_obj, model.nu), dtype=np.float32)
        q_cmd = np.zeros((n_obj, per_obj, model.nu), dtype=np.float32)
        raw_cmd = np.zeros((n_obj, per_obj, model.nu), dtype=np.float32)
        obj_pose = np.zeros((n_obj, per_obj, 7), dtype=np.float32)

        # The crushable carton also needs its internal slide and yielded spring reference.
        has_crush = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "carton_crush") >= 0
        self.carton = obj_names.index("carton") if "carton" in obj_names and has_crush else None
        if self.carton is not None:
            crush = model.joint("carton_crush")
            self.slide = int(crush.qposadr[0])
            self.plastic = int(model.jnt_plasticadr[crush.id])
            compression = np.zeros((per_obj, 2), dtype=np.float32)
        grav = model.opt.gravity.copy()
        try:
            for o, (gid, qadr) in enumerate(zip(geom_ids, qadrs, strict=True)):
                _, half_y, half_z = half_size(model, obj_names[o])
                parts = object_geoms(model, obj_names[o])
                found = 0
                for _ in range(per_obj * 12):
                    if found >= per_obj:
                        break
                    mujoco.mj_resetData(model, data)
                    for other_idx, other_q in enumerate(qadrs):
                        if other_idx != o:
                            data.qpos[other_q:other_q + 3] = [2.5 + other_idx, -1.0, 0.02]
                    data.qpos[qadr:qadr + 3] = [2.0, 1.0, 0.02]
                    tx = rng.uniform(x_lo, x_hi)
                    ty = rng.uniform(-y_span, y_span)
                    tz = rng.uniform(0.065, 0.160)
                    q_init = arm_seed.copy()
                    q_init[0] = -np.arctan2(ty, tx)
                    q_init[4] = rng.uniform(-0.35, 0.35)
                    q_init[5] = _OPEN_START
                    q_sol, pos_err = _solve_ik(
                        model, data, joints, dofs, ee_id, np.array([tx, ty, tz]), q_init, q_lo, q_hi)
                    if pos_err > 0.01:
                        continue
                    ee_pos = data.site_xpos[ee_id].copy()
                    ee_mat = data.site_xmat[ee_id].reshape(3, 3).copy()
                    quat = np.zeros(4)
                    mujoco.mju_mat2Quat(quat, (ee_mat @ _ALIGN_OBJECT).ravel())
                    # Center the object between the fixed and moving jaw pads before closing.
                    data.qpos[qadr:qadr + 3] = (
                        ee_pos + ee_mat[:, 2] * (half_y - 0.002) - ee_mat[:, 0] * 0.012
                    )
                    data.qpos[qadr + 3:qadr + 7] = quat
                    data.qvel[:] = 0.
                    data.ctrl[:] = q_sol
                    data.act[:] = q_sol
                    model.opt.gravity[:] = 0.
                    for step in range(90):
                        data.ctrl[5] = _OPEN_START + (_CLOSE_TARGET - _OPEN_START) * min(1.0, (step + 1) / 70.0)
                        mujoco.mj_step(model, data)
                    model.opt.gravity[:] = grav
                    for _ in range(90):
                        mujoco.mj_step(model, data)
                    bad = False
                    for k in range(data.ncon):
                        con = data.contact[k]
                        a, b = con.geom1, con.geom2
                        if a in parts or b in parts:
                            other = b if a in parts else a
                            if int(model.geom_bodyid[other]) not in jaw_bodies:
                                bad = True
                        elif floor_id not in (a, b):
                            bad = True
                    pos = data.qpos[qadr:qadr + 3]
                    ee_now = data.site_xpos[ee_id]
                    if (bad or not opposed_grip(model, data, gid, jaws, fixed_ids)
                            or pos[2] < min_z + half_z + 0.015
                            or np.linalg.norm(pos - ee_now) >= GRASP_MAX_DISTANCE_M):
                        continue
                    if o == self.carton:
                        # Reject overtravel at the soft joint limits.
                        width_change = data.qpos[self.slide]
                        dent = data.plastic[self.plastic]
                        if not (0 <= dent <= width_change <= crush.range[1]):
                            continue
                        compression[found] = width_change, dent
                    cmd = data.ctrl.copy()
                    env.drive.limiter.reset(cmd)
                    q_phys[o, found] = data.qpos[joints]
                    q_cmd[o, found] = cmd
                    raw_cmd[o, found] = env.drive.limiter.previous_raw
                    obj_pose[o, found] = data.qpos[qadr:qadr + 7]
                    found += 1
                if found < per_obj:
                    raise RuntimeError(
                        f"Only found {found}/{per_obj} loaded grasps for {obj_names[o]}")
        finally:
            model.opt.gravity[:] = grav

        dev = env.q.device
        if self.carton is not None:
            self.compression = torch.tensor(compression, device=dev)
        self.per_obj = per_obj
        self.q_phys = torch.tensor(q_phys, device=dev)
        self.q_cmd = torch.tensor(q_cmd, device=dev)
        self.raw_cmd = torch.tensor(raw_cmd, device=dev)
        self.obj_pose = torch.tensor(obj_pose, device=dev)

    def apply(self, env, task, q, raw):
        """Overwrite arm and gripped-object poses for loaded-drop worlds."""
        mask = task.loaded_place
        if not mask.any():
            return q, raw
        rows = mask.nonzero().flatten()
        dev = env.q.device
        active = task.active_atomic[rows]
        if task.pair:
            obj_idx = torch.where(task.drop_goals[active], task.drop_object[rows], task.objects[active])
        else:
            obj_idx = torch.zeros_like(rows)
        pick = torch.randint(self.per_obj, (len(rows),), device=dev)
        env.q[rows[:, None], env.joints[None, :]] = self.q_phys[obj_idx, pick]
        if task.pair:
            for o, pose in enumerate(task.pair.poses):
                sel = obj_idx == o
                if sel.any():
                    pose[rows[sel]] = self.obj_pose[o, pick[sel]]
            if self.carton is not None:
                import warp as wp
                selected = obj_idx == self.carton
                idx = rows[selected]
                state = self.compression[pick[selected]]
                env.q[idx, self.slide] = state[:, 0]
                wp.to_torch(env.d.plastic)[idx, self.plastic] = state[:, 1]
            task.pair.refresh(env)
        else:
            env.sponge[rows] = self.obj_pose[0, pick]
        q_out = q.clone()
        raw_out = raw.clone()
        q_out[rows] = self.q_cmd[obj_idx, pick]
        raw_out[rows] = self.raw_cmd[obj_idx, pick]
        env.render()
        return q_out, raw_out
