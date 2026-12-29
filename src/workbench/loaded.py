"""Pre-grasped placement starts suspended over the target tray.

Builds a small bank of physically settled MuJoCo grasps per (object, tray side)
at startup so a fraction of training placement episodes can start already
gripped above the target tray without earning reach, grasp, lift or carry
shaping. Held-out evaluation never uses loaded starts.
"""
import mujoco
import numpy as np
import torch

from src.sim.geometry import FIXED_JAW_NAMES, GRASP_MAX_DISTANCE_M, MOVING_JAW_NAMES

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
    """Physically verified gripped-over-tray start states per (object, side)."""

    def __init__(self, env, task, rng, *, per_slot=16):
        model = env.model
        data = mujoco.MjData(model)
        joints = [int(model.jnt_qposadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)]
        dofs = [int(model.jnt_dofadr[model.actuator_trnid[j, 0]]) for j in range(model.nu)]
        q_lo = np.array([model.jnt_range[model.actuator_trnid[j, 0], 0] for j in range(model.nu)])
        q_hi = np.array([model.jnt_range[model.actuator_trnid[j, 0], 1] for j in range(model.nu)])
        ee_id = env.ee_id
        fixed_ids = {model.geom(name).id for name in FIXED_JAW_NAMES}
        moving_ids = {model.geom(name).id for name in MOVING_JAW_NAMES}
        jaw_bodies = {model.body("gripper").id, model.body("moving_jaw_so101_v1").id}
        floor_id = model.geom("floor").id

        obj_names = list(task.pair.names) if task.pair else ["sponge"]
        geom_ids = list(task.pair.ids) if task.pair else [env.obj]
        qadrs = [int(model.joint(("cube" if name == "sponge" else name) + "_joint").qposadr[0])
                 for name in obj_names]
        centers = task.centers[0].detach().cpu().numpy()
        bounds = task.bounds.detach().cpu().numpy()
        min_z = float(task.c.base_height + task.c.rim)
        arm_seed = np.array(env.w.arm_high, dtype=np.float64)

        n_obj, n_side = len(obj_names), len(task.trays)
        q_phys = np.zeros((n_obj, n_side, per_slot, model.nu), dtype=np.float32)
        q_cmd = np.zeros((n_obj, n_side, per_slot, model.nu), dtype=np.float32)
        raw_cmd = np.zeros((n_obj, n_side, per_slot, model.nu), dtype=np.float32)
        obj_pose = np.zeros((n_obj, n_side, per_slot, 7), dtype=np.float32)

        grav = model.opt.gravity.copy()
        try:
            for o, (gid, qadr) in enumerate(zip(geom_ids, qadrs, strict=True)):
                half_y = float(model.geom_size[gid, 1])
                half_z = float(model.geom_size[gid, 2])
                for s in range(n_side):
                    cx, cy = float(centers[s, 0]), float(centers[s, 1])
                    found = 0
                    for _ in range(per_slot * 12):
                        if found >= per_slot:
                            break
                        mujoco.mj_resetData(model, data)
                        for other_idx, other_q in enumerate(qadrs):
                            if other_idx != o:
                                data.qpos[other_q:other_q + 3] = [2.5 + other_idx, -1.0, 0.02]
                        data.qpos[qadr:qadr + 3] = [2.0, 1.0, 0.02]
                        tx = cx + rng.uniform(-0.020, 0.020)
                        ty = cy + rng.uniform(-0.020, 0.020)
                        tz = rng.uniform(0.065, 0.130)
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
                        has_fixed = False
                        has_moving = False
                        bad = False
                        for k in range(data.ncon):
                            con = data.contact[k]
                            a, b = con.geom1, con.geom2
                            if gid in (a, b):
                                other = b if a == gid else a
                                if other in fixed_ids:
                                    has_fixed = True
                                elif other in moving_ids:
                                    has_moving = True
                                elif int(model.geom_bodyid[other]) not in jaw_bodies:
                                    bad = True
                            elif floor_id not in (a, b):
                                bad = True
                        pos = data.qpos[qadr:qadr + 3]
                        ee_now = data.site_xpos[ee_id]
                        inside = (abs(pos[0] - cx) <= bounds[0] - 0.015
                                  and abs(pos[1] - cy) <= bounds[1] - 0.015)
                        if (not (has_fixed and has_moving) or bad or not inside
                                or pos[2] < min_z + half_z + 0.015
                                or np.linalg.norm(pos - ee_now) >= GRASP_MAX_DISTANCE_M):
                            continue
                        cmd = data.ctrl.copy()
                        env.drive.limiter.reset(cmd)
                        q_phys[o, s, found] = data.qpos[joints]
                        q_cmd[o, s, found] = cmd
                        raw_cmd[o, s, found] = env.drive.limiter.previous_raw
                        obj_pose[o, s, found] = data.qpos[qadr:qadr + 7]
                        found += 1
                    if found < per_slot:
                        raise RuntimeError(
                            f"Only found {found}/{per_slot} loaded grasps for {obj_names[o]} side {s}")
        finally:
            model.opt.gravity[:] = grav

        dev = env.q.device
        self.per_slot = per_slot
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
        side_idx = task.side[rows]
        pick = torch.randint(self.per_slot, (len(rows),), device=dev)
        env.q[rows[:, None], env.joints[None, :]] = self.q_phys[obj_idx, side_idx, pick]
        if task.pair:
            for o, pose in enumerate(task.pair.poses):
                sel = obj_idx == o
                if sel.any():
                    pose[rows[sel]] = self.obj_pose[o, side_idx[sel], pick[sel]]
            task.pair.refresh(env)
        else:
            env.sponge[rows] = self.obj_pose[0, side_idx, pick]
        q_out = q.clone()
        raw_out = raw.clone()
        q_out[rows] = self.q_cmd[obj_idx, side_idx, pick]
        raw_out[rows] = self.raw_cmd[obj_idx, side_idx, pick]
        env.render()
        return q_out, raw_out
