"""CPU lift reference for MuJoCo replay, marker visibility and BPS observations."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from omegaconf import DictConfig, OmegaConf

from src.sim.geometry import (
    CUBE_TAG_SITE_NAME, FIXED_JAW_NAMES, GRASP_MAX_DISTANCE_M, MOVING_JAW_NAMES, REST_FACES,
)
from src.observations.camera_sim import CameraSim
from src.control.controller_state import CONTROLLER_OBS_DIM, controller_state
from src.observations.bps import (
    BPS_OBS_DIM,
    BPSConfig,
    BPSMeasurement,
    BPSObsState,
    load_bps_config,
)
from src.observations.marker_noise import CameraIntrinsics, anisotropic_pos_noise, load_camera_intrinsics
from src.observations.history import ObsHistory
from src.control.robot_spec import EE_SITE_NAME, JOINT_NAMES
from src.control.servo_profile import ServoProfile
from src.control.servo_target import ServoTargetLimiter
from src.observations.shape_obs import (
    MARKER_AGE_CAP_S,
    STATIC_DWELL_S,
    VISIBLE_FRACTION_MIN,
    ObjectChannelDriver,
)
from src.observations.sim_bps import (
    SyntheticBPSGenerator,
    SyntheticCloudConfig,
    clean_synthetic_cloud_config,
)
from src.observations.surface_cloud import (
    OCCLUDER_GEOMGROUP as _OCCLUDER_GEOMGROUP,
    transform_box_surface_points_world,
    unit_box_surface_points,
    visible_surface as cube_visible_surface,
    visible_surface_mask,
    visible_surface_summary,
)
from real.marker_spec import ARM_TAG_TO_SITE, TAG_SIZE_MM

EE_OBJECT_DELTA_DIM = 3


def ee_object_delta(ee_pos: np.ndarray, object_center: np.ndarray) -> np.ndarray:
    """End-effector position relative to the held live centroid."""
    return np.asarray(ee_pos) - np.asarray(object_center)


def state_dim_for(prev_actions_n: int, marker_include_rot: bool = False) -> int:
    """One encoder, marker, live centroid, action history and EE delta frame."""
    marker_dim = 6 if marker_include_rot else 3
    return (12 + N_MARKERS * marker_dim + N_MARKERS + 4
            + prev_actions_n * 6 + EE_OBJECT_DELTA_DIM)


def obs_dim_for(prev_actions_n: int, marker_include_rot: bool = False,
                history_taps: tuple[int, ...] = (0,)) -> int:
    """State history followed by current BPS and controller state."""
    return (len(history_taps) * state_dim_for(prev_actions_n, marker_include_rot)
            + BPS_OBS_DIM + CONTROLLER_OBS_DIM)


# AprilTags glued to the arm (ids per real/marker_spec.py ROLES): "finger" on
# the bottom face of the fixed jaw, "wrist" on the right face of the wrist.
# Sites of the same names in so101.xml mirror their placement.
MARKER_SITE_NAMES = ["marker_finger", "marker_wrist"]
N_MARKERS = len(MARKER_SITE_NAMES)


def _dominant_loaded_cube_face(
        cube_rotation: np.ndarray,
        world_normals: list[np.ndarray],
        normal_forces: list[float],
) -> tuple[int, int] | None:
    """Return the cube face carrying most of one jaw's normal contact load.

    A face is ``(axis, sign)`` in the cube-local frame.  Summing load per face
    makes the result insensitive to the number of small collision geoms used
    to approximate each jaw.  Unloaded/touching-only contacts do not constitute
    a grip.
    """
    if len(world_normals) != len(normal_forces):
        raise ValueError("world_normals and normal_forces must have equal length")
    face_loads = np.zeros((3, 2))
    for world_normal, normal_force in zip(world_normals, normal_forces):
        if normal_force < 0.0:
            raise ValueError("normal contact force must be non-negative")
        local_normal = cube_rotation.T @ world_normal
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

# Fixed cameras in so101.xml standing in for the two physical webcams: tag_cam
# (main) watches the AprilTags, and together with tag_cam_aux drives the
# dual-view cube channels. A tag counts as visible when it projects inside the
# main camera frame (CameraModel.in_view — the real camera's field of view)
# *and* the angle between its outward normal (+z of the site frame) and the
# tag->camera ray is under MAX — past that the AprilTag detector loses the
# grazing view. NEAR marks a softer band: from NEAR up to MAX the view grazes
# and the detector flakes, so the DR dropout (marker_dropout_prob) drops those
# tags more often than tags comfortably facing the camera.
TAG_CAM_NAME = "tag_cam"
TAG_CAM_AUX_NAME = "tag_cam_aux"
MARKER_VIS_MAX_ANGLE_DEG = 70.0
MARKER_VIS_NEAR_ANGLE_DEG = 65.0
_MARKER_VIS_COS_MIN = np.cos(np.radians(MARKER_VIS_MAX_ANGLE_DEG))
_MARKER_VIS_COS_NEAR = np.cos(np.radians(MARKER_VIS_NEAR_ANGLE_DEG))

# Render-only tints for the marker sites: green when the tag is detected this
# frame, red when not (over-angle or dropped). Visual only — never read by obs.
MARKER_VISIBLE_RGBA = np.array([0.1, 0.8, 0.1, 1.0])
MARKER_HIDDEN_RGBA = np.array([0.9, 0.1, 0.1, 1.0])


def set_marker_render_colors(model, site_ids, detected: np.ndarray) -> None:
    """Tint marker sites green when currently detected and red otherwise."""
    detected = np.asarray(detected, dtype=bool)
    if detected.shape != (len(site_ids),):
        raise ValueError(
            f"detected must have shape ({len(site_ids)},), got {detected.shape}")
    for sid, seen in zip(site_ids, detected):
        model.site_rgba[sid] = MARKER_VISIBLE_RGBA if seen else MARKER_HIDDEN_RGBA


@dataclass(frozen=True)
class RuntimeEnvConfig:
    """CPU reference observation and randomization settings."""
    obs_noise: dict | None = None
    cam_latency: dict | None = None
    obs_bias: dict | None = None
    marker_dropout: dict | None = None
    marker_always_visible: bool = False
    marker_include_rot: bool = False
    prev_actions_n: int = 2
    cube_size_jitter: float = 0.0
    history_taps: tuple = (0,)
    bps_config: BPSConfig | None = None
    synthetic_cloud: SyntheticCloudConfig | None = None


def runtime_cfg_from_hydra(cfg: DictConfig) -> RuntimeEnvConfig:
    """Build typed runtime env options from the composed Hydra config."""
    return RuntimeEnvConfig(
        obs_noise=OmegaConf.to_container(cfg.obs_noise, resolve=True),
        cam_latency=(OmegaConf.to_container(cfg.cam_latency, resolve=True)
                     if cfg.cam_latency is not None else None),
        obs_bias=OmegaConf.to_container(cfg.obs_bias, resolve=True),
        marker_dropout=OmegaConf.to_container(cfg.marker_dropout, resolve=True),
        marker_always_visible=bool(cfg.marker_always_visible),
        marker_include_rot=bool(cfg.marker_include_rot),
        prev_actions_n=int(cfg.prev_actions_n),
        cube_size_jitter=float(cfg.cube_size_jitter),
        history_taps=tuple(int(t) for t in cfg.history_taps),
        bps_config=BPSConfig(
            basis_axis_m=tuple(float(v) for v in cfg.bps.basis_axis_m),
            distance_cap_m=float(cfg.bps.distance_cap_m),
            synthetic_surface_grid_size=int(cfg.bps.synthetic_surface_grid_size),
        ),
        synthetic_cloud=SyntheticCloudConfig(
            point_noise_sigma_m=float(cfg.synthetic_cloud.point_noise_sigma_m),
            point_dropout_probability=float(
                cfg.synthetic_cloud.point_dropout_probability),
            whole_view_loss_probability=float(
                cfg.synthetic_cloud.whole_view_loss_probability),
            voxel_size_m=float(cfg.dense_stereo_feasibility.voxel_size_m),
        ),
    )


def marker_world_poses(data, site_ids):
    """World poses of the marker sites: (pos (N,3), rot (N,3)).

    rot is an axis-angle rotation vector, matching the Rodrigues-vector
    convention of cv2.solvePnP in real/vision/pose.py.
    """
    pos = np.empty((len(site_ids), 3))
    rot = np.empty((len(site_ids), 3))
    quat = np.empty(4)
    for i, sid in enumerate(site_ids):
        pos[i] = data.site_xpos[sid]
        mujoco.mju_mat2Quat(quat, data.site_xmat[sid])
        mujoco.mju_quat2Vel(rot[i], quat, 1.0)
    return pos, rot


def marker_world_normals(data, site_ids):
    """Outward tag normals (N,3): +z of each marker site's world frame."""
    return np.stack([data.site_xmat[sid].reshape(3, 3)[:, 2] for sid in site_ids])


@dataclass(frozen=True)
class CameraModel:
    """The fixed tag camera as a calibrated pinhole: its world pose (cam_xpos /
    cam_xmat, MuJoCo convention — the camera looks down its local -z with +y up)
    plus the intrinsics from real/vision/camera_intrinsics.yaml.

    in_view() is the field-of-view test the marker-visibility pipeline uses in
    place of the old world-height proxy: a world point is projected through the
    real camera matrix and must land inside the image, exactly the bound a real
    detection has (a tag off the frame is simply never seen). Distortion is
    ignored — the coeffs are small and this is a coarse in/out gate softened by
    the grazing-angle band and the DR dropout.
    """
    pos: np.ndarray   # (3,) world position
    mat: np.ndarray   # (3,3) world rotation, columns = camera-frame axes in world
    intr: CameraIntrinsics

    def in_view(self, points):
        """Bool (N,) — each world point of `points` (N,3) projects inside the frame."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        # World -> camera frame: (R^T @ rel) per row is (rel @ R) for row vectors.
        cam = (pts - self.pos) @ self.mat
        depth = -cam[:, 2]                       # camera looks down -z; in front -> depth > 0
        in_front = depth > 0
        safe_depth = np.where(in_front, depth, 1.0)  # avoid 0-division for points behind
        # MuJoCo cam frame is +y up; the OpenCV pixel v axis points down, so flip y.
        u = self.intr.fx * (cam[:, 0] / safe_depth) + self.intr.cx
        v = self.intr.fy * (-cam[:, 1] / safe_depth) + self.intr.cy
        return (in_front & (u >= 0) & (u < self.intr.width)
                & (v >= 0) & (v < self.intr.height))


def tag_cam_world_pos(model, data):
    """World position of TAG_CAM_NAME. The camera hangs off a fixed mount body,
    so cam_xpos (filled by forward kinematics) is its constant world position;
    model.cam_pos is body-relative and would be wrong. Runs mj_kinematics so the
    caller need not have forwarded data first (the mount is qpos-independent)."""
    return tag_cam_model(model, data).pos


def tag_cam_model(model, data, name=TAG_CAM_NAME, camera="main"):
    """CameraModel for a fixed scene camera: its world pose (cam_xpos /
    cam_xmat, both filled by mj_camlight — the mounts are qpos-independent, so
    this needs no prior forward) plus that physical unit's calibrated
    intrinsics (real/vision/intrinsics.py names). Single source for the camera
    geometry the visibility checks consume; defaults to the main tag camera,
    pass (TAG_CAM_AUX_NAME, "aux") for the second unit."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    assert cam_id >= 0, f"Camera '{name}' not found in model"
    # cam_xpos/cam_xmat are filled by mj_camlight, which needs body frames from mj_kinematics.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    return CameraModel(pos=data.cam_xpos[cam_id].copy(),
                       mat=data.cam_xmat[cam_id].reshape(3, 3).copy(),
                       intr=load_camera_intrinsics(camera))


def markers_visible(data, site_ids, cam):
    """Per-marker geometric visibility from the CameraModel `cam` as a bool array:
    inside the camera frame (cam.in_view) *and* plane angle under
    MARKER_VIS_MAX_ANGLE_DEG (see TAG_CAM_NAME doc). No stochastic dropout — used
    by tests and the real-arm twin rollout."""
    pos, _ = marker_world_poses(data, site_ids)
    normals = marker_world_normals(data, site_ids)
    return marker_dropout_prob(pos, normals, cam, p_near=0.0, p_far=0.0) < 1.0


def marker_dropout_prob(pos, normals, cam, p_near, p_far):
    """Per-marker probability the tag is undetected this frame (its held pose
    goes stale), from the tags' world positions (N,3) and outward normals (N,3)
    and the CameraModel `cam`.

    Projecting outside the camera frame (cam.in_view — the real FOV) or past
    MARKER_VIS_MAX_ANGLE_DEG the camera can't see the tag at all -> 1.0.
    In the near-boundary band [NEAR, MAX] the grazing view is flaky -> p_near.
    Comfortably facing the camera (angle < NEAR) -> p_far (rare detector miss).
    """
    in_view = cam.in_view(pos)
    prob = np.empty(len(pos))
    for i in range(len(pos)):
        to_cam = cam.pos - pos[i]
        cos = (normals[i] @ to_cam) / np.linalg.norm(to_cam)
        if not in_view[i] or cos < _MARKER_VIS_COS_MIN:
            prob[i] = 1.0
        elif cos < _MARKER_VIS_COS_NEAR:
            prob[i] = p_near
        else:
            prob[i] = p_far
    return prob


CUBE_SURFACE_UNIT_POINTS, CUBE_SURFACE_UNIT_NORMALS = unit_box_surface_points(3)


def cube_surface_points_world(data, cube_geom_id, half_extents):
    """(points (54, 3), normals (54, 3)) of the box-surface sample grid in
    world coordinates, from the cube geom's current world pose."""
    rotation = data.geom_xmat[cube_geom_id].reshape(3, 3)
    center = data.geom_xpos[cube_geom_id]
    points = center + (CUBE_SURFACE_UNIT_POINTS
                       * np.asarray(half_extents)) @ rotation.T
    return points, CUBE_SURFACE_UNIT_NORMALS @ rotation.T


class CamState(NamedTuple):
    """World-state snapshot recorded per physics substep for CameraSim: what a
    camera frame captured at that instant would see. Occlusion is resolved here,
    at capture time, where live MjData exists — the frame may be consumed ticks
    later, when the world has moved on."""
    marker_pos: np.ndarray     # (N_MARKERS, 3)
    marker_rot: np.ndarray     # (N_MARKERS, 3) axis-angle
    marker_normal: np.ndarray  # (N_MARKERS, 3) outward tag normals
    cube_center: np.ndarray    # (3,) GT box center
    cube_vis_frac: np.ndarray  # (2,) per-camera visible fraction (main, aux)
    cube_vis_centroid: np.ndarray  # (2, 3) per-camera visible-point centroid
    cube_seen: np.ndarray      # (2,) bool — any surface point visible per camera
    live_detected: bool
    bps_measurement: BPSMeasurement | None


class CamFrame(NamedTuple):
    """One processed detection: dropout, bias, and noise frozen at capture time.
    marker_pos/rot entries are only meaningful where detected, live only when
    live_detected — _ingest_frame folds the detected ones into the held state
    the obs serves. The synthetic BPS measurement was resolved against the
    captured world and is held here until the frame becomes available; the
    ingest-time static gate decides whether it refreshes the precise state."""
    marker_pos: np.ndarray  # (N_MARKERS, 3)
    marker_rot: np.ndarray  # (N_MARKERS, 3)
    detected: np.ndarray    # (N_MARKERS,) bool
    live: np.ndarray        # (3,) measured live centroid (visible-surface avg)
    live_gate: np.ndarray   # (3,) pre-noise live measurement for the static gate
    live_detected: bool
    vis_frac: np.ndarray    # (2,) per-camera visible fraction at capture
    bps_measurement: BPSMeasurement | None


_SIDE_FACES = ("x_down", "x_up", "y_up", "y_down")
_FLAT_FACES = ("z_up", "z_down")


def sample_cube_orientation(rng, half_extents, smallest_face_only=False,
                            no_flat_spawns=False):
    """Spawn orientation for the sponge box: resting on any face + free yaw.

    half_extents (hx, hy, hz) must be strictly ordered hx > hy > hz (the
    6 x 4 x 2.5 cm box). By default the box rests on any of its six faces —
    flat on a largest hx*hy face included, since the tag-free object channels
    impose no facing constraint — chosen uniformly, with a uniform random yaw.
    Returns (quat wxyz, rest_half_z).

    Curriculum crutches (conf/config.yaml, no obs-dim change):
    - smallest_face_only: always stand on the smallest hy*hz face (x-axis
      vertical, tallest, easiest-to-grasp pose every episode).
    - no_flat_spawns: exclude the flat largest-face poses, i.e. the historic
      side-standing spawn distribution.
    """
    hx, hy, hz = half_extents
    assert hx > hy > hz, f"expected strictly ordered half extents, got {half_extents}"
    if smallest_face_only:
        face = "x_down"
    elif no_flat_spawns:
        face = _SIDE_FACES[rng.integers(len(_SIDE_FACES))]
    else:
        faces = _SIDE_FACES + _FLAT_FACES
        face = faces[rng.integers(len(faces))]
    tilt, rest_axis = REST_FACES[face]
    yaw = rng.uniform(-np.pi, np.pi)
    yaw_quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, yaw_quat, tilt)
    return quat, float(half_extents[rest_axis])


class SO101LiftEnv(gym.Env):
    """CPU diagnostic scene. The Gym reward indicates a grasped height crossing.

    Wrist training and its sustained-hold metric live in src.sim.env.
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    XML_PATH = "so101/scene_lift.xml"

    def __init__(self, *, env_cfg, cfg: RuntimeEnvConfig, render_mode=None, xml_path=None):
        super().__init__()
        self.render_mode = render_mode
        self.prev_actions_n = int(cfg.prev_actions_n)

        self.model = mujoco.MjModel.from_xml_path(xml_path or self.XML_PATH)
        self.data = mujoco.MjData(self.model)

        self.n_joints = len(JOINT_NAMES)
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                          for n in JOINT_NAMES]
        self.joint_qposadr = self.model.jnt_qposadr[self.joint_ids]
        self.joint_dofadr = self.model.jnt_dofadr[self.joint_ids]
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        assert self.floor_geom_id >= 0, "Floor geom 'floor' not found in XML"
        self.arm_geom_ids = {i for i in range(self.model.ngeom) if self.model.geom_group[i] == 3}

        self.joint_low = self.model.jnt_range[self.joint_ids, 0]
        self.joint_high = self.model.jnt_range[self.joint_ids, 1]

        self.action_scale = float(env_cfg["action_scale"])
        self.max_steps = int(env_cfg["max_steps"])
        self.n_substeps = int(env_cfg["n_substeps"])
        self._step_dt = self.model.opt.timestep * self.n_substeps

        self._prev_actions = np.zeros((self.prev_actions_n, self.n_joints), dtype=np.float32)

        # Firmware motion-profile model: ctrl carries the profiled setpoint,
        # not the raw tick target (see src/control/servo_profile.py).
        self._servo_profile = ServoProfile(self.n_joints)
        self._target_limiter = ServoTargetLimiter(self.model, self.action_scale)
        self._ctrl_target = None

        self.action_space = spaces.Box(low=-1.0, high=1.0,
                                       shape=(self.n_joints,), dtype=np.float32)

        self.step_count = 0
        self.viewer = None

        # Deployment reconstructs FK from the observed motor joints, with
        # unobserved passive joints at their model defaults. Copying the
        # physical state's loaded gear-play pose here would leak true state.
        self._obs_fk_data = mujoco.MjData(self.model)
        # Frame noise is sampled at capture time. Encoder noise is sampled at
        # each control tick and velocity follows from consecutive readings.
        self.obs_noise = cfg.obs_noise
        self.marker_dropout = cfg.marker_dropout
        self.marker_always_visible = cfg.marker_always_visible
        self.marker_include_rot = cfg.marker_include_rot
        self.cam_latency = cfg.cam_latency
        self.obs_bias = cfg.obs_bias
        self._qpos_bias = np.zeros(len(JOINT_NAMES))
        self._marker_pos_bias = np.zeros((N_MARKERS, 3))
        self._marker_rot_bias = np.zeros((N_MARKERS, 3))
        self._live_bias = np.zeros(3)
        self._precise_bias = np.zeros(3)
        # A table-board calibration error shifts all camera-derived positions together.
        self._common_pos_bias = np.zeros(3)
        self.bps_config = cfg.bps_config or load_bps_config()
        cloud_config = cfg.synthetic_cloud or clean_synthetic_cloud_config()
        self._bps_generator = SyntheticBPSGenerator(self.bps_config, cloud_config)
        self._live_surface_count = CUBE_SURFACE_UNIT_POINTS.shape[0]
        self._combined_surface_unit_points = np.concatenate(
            (CUBE_SURFACE_UNIT_POINTS, self._bps_generator.unit_points))
        self._combined_surface_unit_normals = np.concatenate(
            (CUBE_SURFACE_UNIT_NORMALS, self._bps_generator.unit_normals))

        # BPS and controller state are current-only, outside history.
        self.state_dim = state_dim_for(self.prev_actions_n, self.marker_include_rot)
        self.obs_dim = obs_dim_for(self.prev_actions_n, self.marker_include_rot,
                                   cfg.history_taps)
        self._history = ObsHistory(cfg.history_taps, self.state_dim)

        self.marker_site_ids = []
        for name in MARKER_SITE_NAMES:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            assert sid >= 0, f"Marker site '{name}' not found in XML"
            self.marker_site_ids.append(sid)
        # Full pinhole cameras (world pose + per-unit calibrated intrinsics):
        # tag_cam (main) gates the arm markers' FOV/angle visibility and,
        # together with tag_cam_aux, drives the dual-view cube channels
        # (cube_visible_surface per camera, main first).
        self.tag_cam = tag_cam_model(self.model, self.data)
        self.tag_cam_pos = self.tag_cam.pos
        self.tag_cam_aux = tag_cam_model(self.model, self.data,
                                         TAG_CAM_AUX_NAME, "aux")
        self.cube_cams = (self.tag_cam, self.tag_cam_aux)
        # Camera geometry for the anisotropic (camera-frame) marker noise: focal
        # length from the solved intrinsics and each obs tag's printed edge length,
        # both the same calibration the real solvePnP pipeline uses (src/observations/marker_noise.py,
        # real/marker_spec.py). All arm tags happen to be 20 mm, but map through
        # marker_spec so the obs slots stay the single source of truth.
        self._focal_px = self.tag_cam.intr.focal_px
        site_to_tag = {site: tag for tag, site in ARM_TAG_TO_SITE.items()}
        self._marker_tag_sizes = np.array(
            [TAG_SIZE_MM[site_to_tag[name]] / 1000.0 for name in MARKER_SITE_NAMES])

        self.cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        assert self.cube_geom_id >= 0, "Cube geom 'cube_geom' not found in XML"
        self.cube_body_id = int(self.model.geom_bodyid[self.cube_geom_id])
        self.cube_tag_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                                  CUBE_TAG_SITE_NAME)
        assert self.cube_tag_site_id >= 0, \
            f"Cube tag site '{CUBE_TAG_SITE_NAME}' not found in XML"

        self.fixed_jaw_geom_ids = set()
        self.moving_jaw_geom_ids = set()
        for name in FIXED_JAW_NAMES:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert gid >= 0, f"Gripper geom '{name}' not found in XML"
            self.fixed_jaw_geom_ids.add(gid)
        for name in MOVING_JAW_NAMES:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert gid >= 0, f"Gripper geom '{name}' not found in XML"
            self.moving_jaw_geom_ids.add(gid)
        self.gripper_geom_ids = self.fixed_jaw_geom_ids | self.moving_jaw_geom_ids

        cube_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
        self.cube_qpos_idx = self.model.jnt_qposadr[cube_joint_id]
        self.cube_dofadr = self.model.jnt_dofadr[cube_joint_id]
        # Sponge box half extents. The nominal value is the XML box; the actual
        # per-episode extents (self.cube_half_extents) are resampled each reset
        # when cube_size_jitter > 0 (DR sponge resize). The per-episode resting
        # half-height (depends on which face it stands on) is set in reset() as
        # self.cube_rest_half_z.
        self.cube_nominal_half_extents = self.model.geom_size[self.cube_geom_id].copy()
        self.cube_half_extents = self.cube_nominal_half_extents.copy()
        # Half-extent jitter: each full side length varies +/- cube_size_jitter,
        # i.e. each half-extent varies +/- cube_size_jitter/2. See conf/dr/*.yaml.
        self.cube_size_half_jitter = float(cfg.cube_size_jitter) / 2.0

        self.target_height = float(env_cfg["target_height"])
        self.cube_low = np.array(env_cfg["cube_low"])
        self.cube_high = np.array(env_cfg["cube_high"])
        self.cube_smallest_face_only = bool(env_cfg["cube_smallest_face_only"])
        self.cube_no_flat_spawns = bool(env_cfg["cube_no_flat_spawns"])
        # Marker/cube obs come from simulated camera frames (src/observations/camera_sim.py);
        # qpos/qvel are encoder-path and stay fresh. _cam_frame is the frame the
        # policy currently sees; _prev_qpos_obs feeds the differenced qvel obs.
        if self.cam_latency is None:
            self._camera = CameraSim.synchronous(self._step_dt,
                                                 self.model.opt.timestep)
        else:
            self._camera = CameraSim(
                frame_s=float(self.cam_latency["frame_ms"]) * 1e-3,
                object_frame_s=(
                    float(self.cam_latency["object_frame_ms"]) * 1e-3),
                marker_delay_range_s=(
                    float(self.cam_latency["marker_delay_ms"][0]) * 1e-3,
                    float(self.cam_latency["marker_delay_ms"][1]) * 1e-3),
                live_delay_range_s=(
                    float(self.cam_latency["live_delay_ms"][0]) * 1e-3,
                    float(self.cam_latency["live_delay_ms"][1]) * 1e-3),
                bps_delay_range_s=(
                    float(self.cam_latency["bps_delay_ms"][0]) * 1e-3,
                    float(self.cam_latency["bps_delay_ms"][1]) * 1e-3),
                jitter_s=float(self.cam_latency["jitter_ms"]) * 1e-3,
                control_dt=self._step_dt, substep_s=self.model.opt.timestep)
        self._cam_frame: CamFrame | None = None
        self._live_detected = False
        # Hold-last-pose marker state: the obs serves each tag's most recent
        # detection plus its age; a last-capture time of -inf means never seen
        # this episode (zero pose, age pinned at MARKER_AGE_CAP_S).
        self._held_marker_pos = np.zeros((N_MARKERS, 3))
        self._held_marker_rot = np.zeros((N_MARKERS, 3))
        self._marker_last_capture_t = np.full(N_MARKERS, -np.inf)
        # The live driver owns the shared hold/age/static gate. BPSObsState owns
        # the one current/held dense-surface block outside observation history.
        self._obj = ObjectChannelDriver()
        # Capture-time twin of the real ObjectSource static gate. It decides
        # whether a selected frame starts dense work; the delivery-time driver
        # above still owns the policy-facing live state and precise eligibility.
        self._capture_obj = ObjectChannelDriver()
        self._bps_state = BPSObsState()
        # Dense processing starts from a live frame only when that frame passes
        # the static/visibility gate. Its result arrives later on the BPS stream.
        self._bps_eligible_capture_times: set[float] = set()
        self._episode_start_t = 0.0
        self._prev_qpos_obs = None

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)

    def _get_ee_pos(self):
        return self.data.site_xpos[self.ee_site_id].copy()

    def _get_joint_pos(self):
        return self.data.qpos[self.joint_qposadr].copy()

    def _has_arm_collision(self):
        """Check if any arm/gripper geom has a contact (with environment or itself)."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in self.arm_geom_ids or c.geom2 in self.arm_geom_ids:
                return True
        return False

    def _arm_floor_contact_force(self):
        """Sum of normal contact force magnitudes (N) between any arm geom and the floor."""
        total = 0.0
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 == self.floor_geom_id and g2 in self.arm_geom_ids) or \
                    (g2 == self.floor_geom_id and g1 in self.arm_geom_ids):
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                total += abs(wrench[0])
        return total

    def _write_arm_pose(self, qpos):
        """Write an arm pose plus the matching ctrl and actuator activation
        state (dyntype='filter' actuators drive toward act, so leaving it stale
        would snap the arm on the first step), then forward the model."""
        self.data.qpos[self.joint_qposadr] = qpos
        self.data.ctrl[:self.n_joints] = qpos
        if self.model.na > 0:
            self.data.act[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    def _reset_control(self, qpos):
        """Start each episode's profile and previous-command limit at the arm pose."""
        self._servo_profile.reset(qpos)
        self._ctrl_target = qpos.copy()
        self._target_limiter.reset(qpos)

    def _controller_obs(self, qpos):
        return controller_state(qpos, self._ctrl_target,
                                self._servo_profile.pos, self._servo_profile.vel)

    def _apply_action(self, action):
        """Advance the shared rollout controller, then run the physical plant."""
        action, self._ctrl_target, setpoints = self._target_limiter.policy_tick(
            self._ctrl_target, action, self._prev_actions,
            self._servo_profile, self.n_substeps)
        for ctrl in setpoints:
            self.data.ctrl[:self.n_joints] = ctrl
            mujoco.mj_step(self.model, self.data)
            self._on_substep()
        return action

    def _render_human(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def _set_marker_render_colors(self, detected):
        """Tint each marker site green when detected this frame, red otherwise.
        Visual only (site rgba) — no effect on physics or observations."""
        set_marker_render_colors(self.model, self.marker_site_ids, detected)

    def _capture_camera_state(self, capture_object: bool = True,
                              gate_dense: bool = False,
                              capture_t: float | None = None):
        """CamState snapshot of the current MjData — recorded per substep so
        CameraSim can capture frames at any past instant of the tick.

        Marker-only frames skip all sponge geometry. Object frames batch live
        and dense samples into one visibility pass when the capture-time static
        gate can start a dense job. Direct callers get an unconditional object
        capture; scheduled callers pass ``gate_dense=True`` and ``capture_t``.
        """
        if gate_dense and capture_t is None:
            raise ValueError("capture_t is required when gate_dense is true")
        marker_pos, marker_rot = marker_world_poses(self.data, self.marker_site_ids)
        vis_frac = np.zeros(2)
        vis_centroid = np.zeros((2, 3))
        seen = np.zeros(2, dtype=bool)
        cube_center = self.data.geom_xpos[self.cube_geom_id].copy()
        if not capture_object:
            return CamState(
                marker_pos=marker_pos, marker_rot=marker_rot,
                marker_normal=marker_world_normals(
                    self.data, self.marker_site_ids),
                cube_center=cube_center,
                cube_vis_frac=vis_frac, cube_vis_centroid=vis_centroid,
                cube_seen=seen, live_detected=False, bps_measurement=None)

        dense_candidate = (
            not gate_dense
            or self.marker_always_visible
            or self._capture_obj.static_now()
        )
        dense_visible = dense_candidate and not \
            self._bps_generator.whole_view_lost(self.np_random)
        if dense_visible:
            points, normals = transform_box_surface_points_world(
                self.data, self.cube_geom_id, self.cube_half_extents,
                self._combined_surface_unit_points,
                self._combined_surface_unit_normals)
        else:
            points, normals = cube_surface_points_world(
                self.data, self.cube_geom_id, self.cube_half_extents)

        live_points = points[:self._live_surface_count]
        live_normals = normals[:self._live_surface_count]
        dense_masks = []
        for i, cam in enumerate(self.cube_cams):
            visible, _ = visible_surface_mask(
                self.model, self.data, cam, self.cube_body_id, points, normals)
            live_visible = visible[:self._live_surface_count]
            live_facing = int(np.count_nonzero(np.einsum(
                "ij,ij->i", live_normals, cam.pos - live_points) > 0.0))
            frac, centroid = visible_surface_summary(
                live_points, live_visible, live_facing)
            vis_frac[i] = frac
            if centroid is not None:
                vis_centroid[i] = centroid
                seen[i] = True
            if dense_visible:
                dense_masks.append(visible[self._live_surface_count:])

        if self.marker_always_visible:
            live_detected = True
        else:
            if self.marker_dropout is None:
                p_near = p_far = 0.0
            else:
                p_near = self.marker_dropout["near"]
                p_far = self.marker_dropout["far"]
            if not seen.all():
                live_prob = 1.0
            elif vis_frac.min() < VISIBLE_FRACTION_MIN:
                live_prob = p_near
            else:
                live_prob = p_far
            live_detected = bool(self.np_random.random() >= live_prob)

        live_gate = (cube_center if self.marker_always_visible
                     else vis_centroid.mean(axis=0))
        dense_eligible = True
        if gate_dense:
            if live_detected:
                self._capture_obj.ingest_live(
                    capture_t, live_gate, gate_point=live_gate)
            dense_eligible = (
                self.marker_always_visible
                or (live_detected and self._capture_obj.gate_open(vis_frac))
            )

        bps_capture = None
        if dense_visible and dense_eligible:
            dense_points = points[self._live_surface_count:]
            bps_capture = self._bps_generator.capture_visible(
                dense_points, tuple(dense_masks), self.np_random)
        return CamState(marker_pos=marker_pos, marker_rot=marker_rot,
                        marker_normal=marker_world_normals(self.data, self.marker_site_ids),
                        cube_center=cube_center,
                        cube_vis_frac=vis_frac, cube_vis_centroid=vis_centroid,
                        cube_seen=seen, live_detected=live_detected,
                        bps_measurement=(None if bps_capture is None
                                         else bps_capture.measurement))

    def _process_frame(self, state: CamState,
                       capture_object: bool = True) -> CamFrame:
        """One simulated detection of a captured world state: roll the per-frame
        dropout (geometric visibility + DR), apply bias and per-frame noise.
        Runs exactly once per frame, at capture time — a real frame is detected
        once, so consuming it twice re-reads the same values. Undetected
        markers keep garbage pose entries and an undetected live channel a
        garbage centroid; only the detected flags gate what _ingest_frame
        folds into the held obs state."""
        if self.marker_always_visible:
            detected = np.ones(N_MARKERS, dtype=bool)
        else:
            if self.marker_dropout is None:
                p_near = p_far = 0.0
            else:
                p_near = self.marker_dropout["near"]
                p_far = self.marker_dropout["far"]
            prob = marker_dropout_prob(state.marker_pos, state.marker_normal,
                                       self.tag_cam, p_near, p_far)
            detected = self.np_random.random(N_MARKERS) >= prob
        live_detected = bool(capture_object and state.live_detected)

        marker_pos = state.marker_pos.copy()
        marker_rot = state.marker_rot.copy()
        # Visible surfaces shift the observed centroid toward the cameras.
        live_meas = (state.cube_vis_centroid.mean(axis=0)
                     if capture_object else np.zeros(3))
        bps_measurement = state.bps_measurement if capture_object else None
        live_err = np.zeros(3)
        if self.obs_bias is not None:
            # _common_pos_bias hits the arm markers and both cube channels
            # (shared camera re-anchor error); the per-channel biases stay
            # independent.
            marker_pos = marker_pos + self._marker_pos_bias + self._common_pos_bias
            marker_rot = marker_rot + self._marker_rot_bias
            if capture_object:
                live_err = live_err + self._live_bias + self._common_pos_bias
            if bps_measurement is not None:
                bps_measurement = BPSMeasurement(
                    distances=bps_measurement.distances,
                    center_base=(bps_measurement.center_base + self._precise_bias
                                 + self._common_pos_bias),
                    valid_fraction=bps_measurement.valid_fraction,
                )
        if self.obs_noise is not None:
            rng = self.np_random
            px = self.obs_noise["tag_px_noise"]
            depth_factor = self.obs_noise["tag_depth_factor"]
            # Per-tag anisotropic position noise: small in the image plane, large
            # along each tag's own camera ray (solvePnP range from apparent size).
            # The ray uses the TRUE pose (state.*), so its depth axis is the real
            # line of sight rather than a circular function of the noise.
            for i in range(N_MARKERS):
                marker_pos[i] += anisotropic_pos_noise(
                    rng, state.marker_pos[i], self.tag_cam_pos,
                    self._marker_tag_sizes[i], self._focal_px, px, depth_factor)
            marker_rot = marker_rot + rng.normal(0, self.obs_noise["marker_rot_sigma"],
                                                 size=marker_rot.shape)
            if capture_object:
                live_err = live_err + rng.normal(
                    0, self.obs_noise["live_sigma"], size=3)
            if bps_measurement is not None:
                bps_measurement = BPSMeasurement(
                    distances=bps_measurement.distances,
                    center_base=(bps_measurement.center_base + rng.normal(
                        0, self.obs_noise["precise_sigma"], size=3)),
                    valid_fraction=bps_measurement.valid_fraction,
                )
        if self.marker_always_visible and capture_object:
            # Easy-mode crutch: the live channel reads the (noisy) true center,
            # sidestepping the visible-surface bias and any occlusion.
            live_meas = state.cube_center
        live = live_meas + live_err
        return CamFrame(marker_pos=marker_pos, marker_rot=marker_rot,
                        detected=detected, live=live,
                        # The static gate judges the PRE-noise measurement:
                        # the injected live_sigma covers in-motion/sync error,
                        # not the sub-mm jitter a real static track shows —
                        # gating on the noisy value would (wrongly) never pass
                        # under DR while the real gate passes routinely.
                        live_gate=live_meas,
                        live_detected=live_detected,
                        vis_frac=state.cube_vis_frac.copy(),
                        bps_measurement=bps_measurement)

    def _ingest_marker_frame(self, capture_t: float, frame: CamFrame) -> None:
        """Publish the AprilTag result for one captured frame."""
        self._cam_frame = frame
        det = frame.detected
        self._held_marker_pos[det] = frame.marker_pos[det]
        self._held_marker_rot[det] = frame.marker_rot[det]
        self._marker_last_capture_t[det] = capture_t
        self._set_marker_render_colors(det)

    def _ingest_live_frame(self, capture_t: float, frame: CamFrame) -> None:
        """Publish the dual-SAM centroid and decide whether dense work starts."""
        eligible = False
        if frame.live_detected:
            self._obj.ingest_live(capture_t, frame.live, gate_point=frame.live_gate)
            eligible = self.marker_always_visible or self._obj.gate_open(frame.vis_frac)
        elif self.marker_always_visible:
            # Crutch with undetectable live geometry still serves noisy GT.
            self._obj.state.ingest_live(capture_t, frame.live)
            eligible = True
        if eligible:
            self._bps_eligible_capture_times.add(capture_t)

        self._live_detected = frame.live_detected
        # Live-channel indicator on the legacy tag site: green while both
        # cameras measure the object, red while the live channel is stale.
        # Visual only — never read by obs.
        self.model.site_rgba[self.cube_tag_site_id] = \
            MARKER_VISIBLE_RGBA if frame.live_detected else MARKER_HIDDEN_RGBA

    def _ingest_bps_frame(self, capture_t: float, frame: CamFrame) -> None:
        """Publish dense stereo if its earlier live result opened the gate."""
        eligible = capture_t in self._bps_eligible_capture_times
        # Marker/live consume every camera frame, while the bounded dense
        # worker selects only a subset. Once a selected result arrives, older
        # eligibility records can never produce a BPS delivery.
        self._bps_eligible_capture_times = {
            eligible_t for eligible_t in self._bps_eligible_capture_times
            if eligible_t > capture_t
        }
        # Reset reconstructs already-in-flight frames from the static
        # pre-episode scene. Their live-stage gate ran before episode time, so
        # evaluate it against the seeded static history when the result lands.
        if capture_t <= self._episode_start_t and frame.live_detected:
            eligible = self._obj.gate_open(frame.vis_frac)
        if self.marker_always_visible or eligible:
            self._bps_state.ingest(capture_t, frame.bps_measurement)

    def _ingest_frame(self, capture_t, frame: CamFrame):
        """Synchronously publish all modalities; used by direct contract tests."""
        self._ingest_marker_frame(capture_t, frame)
        self._ingest_live_frame(capture_t, frame)
        self._ingest_bps_frame(capture_t, frame)

    def _get_cube_pos(self):
        return self.data.qpos[self.cube_qpos_idx:self.cube_qpos_idx + 3].copy()

    def _encoder_obs(self):
        """Read the encoders once per tick for both state and controller offsets."""
        qpos = self.data.qpos[self.joint_qposadr].copy()
        if self.obs_bias is not None:
            qpos = qpos + self._qpos_bias
        if self.obs_noise is not None:
            qpos = qpos + self.np_random.normal(0, self.obs_noise["qpos_sigma"],
                                                size=qpos.shape)
        # Real qvel is the backward difference of consecutive encoder reads over
        # the control tick, so the obs inherits its half-tick lag, smoothing, and
        # noise (sqrt(2)*qpos_sigma/dt) from qpos. Zero on the first obs after
        # reset — ArmLoop.boot does the same.
        if self._prev_qpos_obs is None:
            qvel = np.zeros_like(qpos)
        else:
            qvel = (qpos - self._prev_qpos_obs) / self._step_dt
        self._prev_qpos_obs = qpos
        return qpos, qvel

    def _tag_obs(self):
        held_pos = self._held_marker_pos
        held_rot = self._held_marker_rot
        if self.marker_include_rot:
            # hstack interleaves per marker: [pos_finger, rot_finger, pos_wrist, rot_wrist]
            markers = np.hstack([held_pos, held_rot]).flatten()
        else:
            # positions only: [pos_finger, pos_wrist]
            markers = held_pos.flatten()
        # Clip below at 0: the frame schedule's float slack (CameraSim._EPS)
        # can put a capture an epsilon after the obs instant.
        marker_age = np.clip(self.data.time - self._marker_last_capture_t, 0.0, MARKER_AGE_CAP_S)
        return markers, marker_age

    def _observed_ee_pos(self, qpos):
        """FK from this observation's joint read, matching real camera rollout.

        The scratch data never advances physics: unobserved passive joints stay
        at model defaults. Kinematics alone updates the EE site without contact
        solving or mutating the physical state used by rewards and cameras.
        """
        self._obs_fk_data.qpos[self.joint_qposadr] = qpos
        mujoco.mj_kinematics(self.model, self._obs_fk_data)
        return self._obs_fk_data.site_xpos[self.ee_site_id].copy()

    def _serve_obs(self, reset: bool):
        """Use one encoder read for state, end-effector FK and controller offsets."""
        qpos, qvel = self._encoder_obs()
        markers, marker_age = self._tag_obs()
        live, live_age = self._obj.serve(self.data.time)
        state = np.concatenate([
            qpos, qvel, markers, marker_age, live, [live_age],
            self._prev_actions.flatten(),
            ee_object_delta(self._observed_ee_pos(qpos), live),
        ]).astype(np.float32)

        tapped = self._history.reset(state) if reset else self._history.push(state)
        return np.concatenate([
            tapped,
            self._bps_state.serve(self.data.time).flat(),
            self._controller_obs(qpos),
        ]).astype(np.float32)

    def _has_opposed_gripper_contact(self):
        """Whether both jaws carry load on opposite faces of the sponge.

        Two jaws touching adjacent faces at one corner is not a force-closure
        pinch, even though the sponge's high friction can make it lift in sim.
        MuJoCo's contact normal points from geom1 to geom2; orient it outward
        from the cube, transform it into the cube frame, and compare the
        dominant load-bearing face for each jaw.
        """
        fixed_normals = []
        fixed_forces = []
        moving_normals = []
        moving_forces = []
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 == self.cube_geom_id:
                other = contact.geom2
                cube_normal = contact.frame[:3]
            elif contact.geom2 == self.cube_geom_id:
                other = contact.geom1
                cube_normal = -contact.frame[:3]
            else:
                continue
            if other not in self.gripper_geom_ids:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            normal_force = abs(float(wrench[0]))
            if other in self.fixed_jaw_geom_ids:
                fixed_normals.append(cube_normal.copy())
                fixed_forces.append(normal_force)
            else:
                moving_normals.append(cube_normal.copy())
                moving_forces.append(normal_force)

        cube_rotation = self.data.geom_xmat[self.cube_geom_id].reshape(3, 3)
        fixed_face = _dominant_loaded_cube_face(
            cube_rotation, fixed_normals, fixed_forces)
        moving_face = _dominant_loaded_cube_face(
            cube_rotation, moving_normals, moving_forces)
        return _cube_faces_opposed(fixed_face, moving_face)

    def _detect_grasp(self):
        """Grasp = cube close to EE + load-bearing opposing jaw contact.

        Wide sponge grasps can hold the jaws open, so joint angle is not a
        grasp criterion.
        """
        ee_pos = self._get_ee_pos()
        cube_pos = self._get_cube_pos()
        dist = np.linalg.norm(ee_pos - cube_pos)
        return (dist < GRASP_MAX_DISTANCE_M
                and self._has_opposed_gripper_contact())

    def _sample_cube_pos(self):
        """Return random cube xy position. Override for rejection sampling."""
        return self.np_random.uniform(self.cube_low, self.cube_high)

    def _cube_arm_contact(self):
        """Any contact between the cube and an arm/gripper geom."""
        arm_ids = self.arm_geom_ids | self.gripper_geom_ids
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.cube_geom_id and c.geom2 in arm_ids:
                return True
            if c.geom2 == self.cube_geom_id and c.geom1 in arm_ids:
                return True
        return False

    def _sample_collision_free_arm_pose(self):
        """Sample random arm position, rejecting arm-environment collisions."""
        attempt = 0
        while True:
            joint_pos = self.np_random.uniform(self.joint_low, self.joint_high)
            self._write_arm_pose(joint_pos)
            if not self._has_arm_collision():
                return joint_pos
            attempt += 1
            if attempt % 10 == 0:
                print(f"WARNING: {attempt} arm position samples rejected (collision)")

    def _sample_visible_cube_spawn(self, max_attempts):
        """Sample the cube spawn pose, rejecting any the two cameras cannot
        comfortably see — matching the real protocol of placing the sponge in
        both cameras' clear view. Requires the arm (and any task scenery)
        already placed: a candidate must reach at least VISIBLE_FRACTION_MIN
        visible surface in BOTH views (so the live channel detects immediately
        and the boot precise refresh can fire) and not touch the arm. Writes
        the accepted pose into qpos (data left forwarded) and returns
        (cube_pos, cube_quat). Returns None when no candidate passes within
        max_attempts."""
        for _ in range(max_attempts):
            cube_xy = self._sample_cube_pos()
            cube_quat, self.cube_rest_half_z = sample_cube_orientation(
                self.np_random, self.cube_half_extents,
                smallest_face_only=self.cube_smallest_face_only,
                no_flat_spawns=self.cube_no_flat_spawns)
            cube_pos = np.array([cube_xy[0], cube_xy[1], self.cube_rest_half_z])
            self.data.qpos[self.cube_qpos_idx:self.cube_qpos_idx + 3] = cube_pos
            self.data.qpos[self.cube_qpos_idx + 3:self.cube_qpos_idx + 7] = cube_quat
            mujoco.mj_forward(self.model, self.data)
            points, normals = cube_surface_points_world(
                self.data, self.cube_geom_id, self.cube_half_extents)
            if any(cube_visible_surface(self.model, self.data, cam,
                                        self.cube_body_id, points, normals)[0]
                   < VISIBLE_FRACTION_MIN for cam in self.cube_cams):
                continue
            if self._cube_arm_contact():
                continue
            return cube_pos, cube_quat
        return None

    def _set_cube_half_extents(self, half):
        """Resize the sponge box: write the geom half-extents and slide the
        cube_tag site back onto the (now moved) top face — the tag is glued to
        the center of the largest face, so its z offset equals the z half-extent.
        Keeps self.cube_half_extents in sync for the orientation/rest-height
        sampling that reads it."""
        self.model.geom_size[self.cube_geom_id] = half
        self.model.site_pos[self.cube_tag_site_id][2] = half[2]
        self.cube_half_extents = np.asarray(half, dtype=np.float64).copy()

    def _sample_cube_half_extents(self):
        """Per-episode sponge half-extents (DR resize): each axis jittered by a
        uniform +/- cube_size_half_jitter around the nominal box, reject-sampling
        any draw that breaks the strict hx > hy > hz face ordering that
        sample_cube_orientation and the tag-on-largest-face convention require."""
        nominal = self.cube_nominal_half_extents
        if self.cube_size_half_jitter == 0.0:
            return nominal.copy()
        j = self.cube_size_half_jitter
        while True:
            half = nominal + self.np_random.uniform(-j, j, size=3)
            if half[0] > half[1] > half[2]:
                return half

    def reset(self, *, seed=None, options=None):
        """Pin the arm with qpos or the sponge with cube_pos and cube_quat.

        Pinned objects use the nominal size and skip visibility rejection.
        """
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._prev_qpos_obs = None
        self._prev_actions[:] = 0.0

        options = options or {}
        assert ("cube_pos" in options) == ("cube_quat" in options), \
            "cube_pos and cube_quat must be overridden together"

        cube_pinned = "cube_pos" in options
        qpos_pinned = "qpos" in options

        # Sponge-size DR: resample the box extents before any orientation/spawn
        # sampling reads self.cube_half_extents. Skipped when the cube pose is
        # pinned (e.g. sysid replay), which must use the modeled nominal sponge.
        self._set_cube_half_extents(
            self.cube_nominal_half_extents if cube_pinned
            else self._sample_cube_half_extents())

        if cube_pinned:
            cube_pos = np.asarray(options["cube_pos"], dtype=np.float64)
            cube_quat = np.asarray(options["cube_quat"], dtype=np.float64)
            # Spawn height = resting half height (cube spawns at rest).
            self.cube_rest_half_z = float(cube_pos[2])
            self.data.qpos[self.cube_qpos_idx:self.cube_qpos_idx + 3] = cube_pos
            self.data.qpos[self.cube_qpos_idx + 3:self.cube_qpos_idx + 7] = cube_quat
            if qpos_pinned:
                joint_pos = np.asarray(options["qpos"], dtype=np.float64)
                self._write_arm_pose(joint_pos)
            else:
                joint_pos = self._sample_collision_free_arm_pose()
        elif qpos_pinned:
            # Park the cube out of reach while setting the pinned arm pose.
            self.data.qpos[self.cube_qpos_idx:self.cube_qpos_idx + 3] = (1.0, 1.0, 0.05)
            joint_pos = np.asarray(options["qpos"], dtype=np.float64)
            self._write_arm_pose(joint_pos)
            sampled = self._sample_visible_cube_spawn(max_attempts=100)
            if sampled is None:
                raise AssertionError(
                    "no camera-visible cube spawn found in 100 attempts; "
                    "check the spawn box against the tag camera")
            cube_pos, cube_quat = sampled
        else:
            # If the sampled arm fully blocks camera-tag visibility, restart the
            # reset sampling from scratch with a new scene/arm realization.
            for reset_attempt in range(100):
                self.data.qpos[self.cube_qpos_idx:self.cube_qpos_idx + 3] = (1.0, 1.0, 0.05)
                joint_pos = self._sample_collision_free_arm_pose()
                sampled = self._sample_visible_cube_spawn(max_attempts=100)
                if sampled is not None:
                    cube_pos, cube_quat = sampled
                    break
                if (reset_attempt + 1) % 10 == 0:
                    print(
                        "WARNING: "
                        f"{reset_attempt + 1} reset resamples rejected "
                        "(no visible cube spawn for sampled arm pose)"
                    )
            else:
                raise AssertionError(
                    "no camera-visible cube spawn found after 200 reset resamples "
                    "(100 cube attempts each); check the spawn box and tag camera")

        self._reset_control(joint_pos)
        self.step_count = 0
        self._markers_hidden_total = 0
        self._live_hidden_total = 0
        self._precise_age_sum = 0.0
        self._motion_prev_cube_xy = cube_pos[:2].copy()
        self._table_slide_distance = 0.0
        self._episode_table_slide_distance = 0.0

        # Sample obs biases AFTER physics randomization so toggling obs_bias does
        # not change the distribution of cube/arm initial states for a given seed.
        if self.obs_bias is not None:
            rng = self.np_random
            self._qpos_bias = rng.normal(0, self.obs_bias["qpos_sigma"], size=self.n_joints)
            self._marker_pos_bias = rng.normal(0, self.obs_bias["marker_pos_sigma"],
                                               size=(N_MARKERS, 3))
            self._marker_rot_bias = rng.normal(0, self.obs_bias["marker_rot_sigma"],
                                               size=(N_MARKERS, 3))
            self._live_bias = rng.normal(0, self.obs_bias["live_sigma"], size=3)
            self._precise_bias = rng.normal(0, self.obs_bias["precise_sigma"], size=3)
            # Shared across all camera-derived positions (see _common_pos_bias
            # init): one draw the whole episode, added to every marker and both
            # cube channels in _process_frame.
            self._common_pos_bias = rng.normal(0, self.obs_bias["marker_common_sigma"], size=3)

        self._held_marker_pos[:] = 0.0
        self._held_marker_rot[:] = 0.0
        self._marker_last_capture_t[:] = -np.inf
        self._obj = ObjectChannelDriver()
        self._capture_obj = ObjectChannelDriver()
        self._bps_state = BPSObsState()
        self._bps_eligible_capture_times.clear()
        self._episode_start_t = self.data.time
        reset_state = self._capture_camera_state()
        if reset_state.live_detected:
            capture_gate = (reset_state.cube_center
                            if self.marker_always_visible
                            else reset_state.cube_vis_centroid.mean(axis=0))
            self._capture_obj.seed_static(
                self.data.time - STATIC_DWELL_S, capture_gate)
            self._capture_obj.ingest_live(
                self.data.time, capture_gate, gate_point=capture_gate)
        deliveries = self._camera.reset(
            self.np_random, self.data.time, reset_state, reset_state,
            self._process_frame)
        marker_capture_t, marker_frame = deliveries.marker[0]
        live_capture_t, live_frame = deliveries.live[0]
        bps_capture_t, bps_frame = deliveries.bps[0]
        self._ingest_marker_frame(marker_capture_t, marker_frame)
        # The pre-episode world is static (the CameraSim reset contract), so
        # the boot detection proves a full static dwell: seed the static-gate
        # history one dwell back with the same measurement, letting the boot
        # frame refresh the precise channel immediately — the real rollout's
        # settle-before-start warmup does the same thing physically.
        if live_frame.live_detected:
            self._obj.seed_static(
                live_capture_t - STATIC_DWELL_S, live_frame.live_gate)
        self._ingest_live_frame(live_capture_t, live_frame)
        self._ingest_bps_frame(bps_capture_t, bps_frame)

        return self._serve_obs(reset=True), {}

    def _cube_has_table_contact(self):
        """Active cube-floor contact, not arm-floor contact or a height proxy."""
        for contact in self.data.contact:
            if ((contact.geom1 == self.cube_geom_id and contact.geom2 == self.floor_geom_id)
                    or (contact.geom2 == self.cube_geom_id and contact.geom1 == self.floor_geom_id)):
                if contact.efc_address >= 0 and contact.dist <= 0.0:
                    return True
        return False

    def _record_table_motion(self):
        cube_xy = self._get_cube_pos()[:2]
        if self._cube_has_table_contact():
            distance = float(np.linalg.norm(cube_xy - self._motion_prev_cube_xy))
            self._table_slide_distance += distance
        self._motion_prev_cube_xy = cube_xy.copy()

    def _on_substep(self):
        self._record_table_motion()
        # Snapshotting resolves occlusion against both cameras (raycasts, the
        # dominant cost of a substep), so only do it for the substeps the frame
        # schedule will actually capture from.
        if self._camera.needs_state(self.data.time, self.np_random):
            self._camera.record(
                self.data.time,
                self._capture_camera_state(
                    capture_object=self._camera.record_object,
                    gate_dense=self._camera.record_object,
                    capture_t=self._camera.record_capture_t))

    def step(self, action):
        self.step_count += 1
        self._apply_action(action)

        ee_pos = self._get_ee_pos()
        cube_pos = self._get_cube_pos()
        ee_cube_dist = np.linalg.norm(ee_pos - cube_pos)
        grasped = self._detect_grasp()
        terminated = bool(grasped and cube_pos[2] >= self.target_height)
        info = dict(ee_cube_dist=ee_cube_dist, grasped=grasped, cube_height=cube_pos[2],
                    lift_success=terminated, table_slide_distance_m=self._table_slide_distance)
        self._episode_table_slide_distance += self._table_slide_distance
        self._table_slide_distance = 0.0

        # Advance every camera-derived stream to this observation instant.
        # Marker/live reuse every capture/noise sample; BPS receives the
        # separately bounded dense-worker subset after its longer delay.
        deliveries = self._camera.observe(self.data.time, self._process_frame)
        for capture_t, frame in deliveries.marker:
            self._ingest_marker_frame(capture_t, frame)
        for capture_t, frame in deliveries.live:
            self._ingest_live_frame(capture_t, frame)
        for capture_t, frame in deliveries.bps:
            self._ingest_bps_frame(capture_t, frame)
        self._markers_hidden_total += N_MARKERS - int(self._cam_frame.detected.sum())
        self._live_hidden_total += not self._live_detected
        self._precise_age_sum += self._bps_state.serve(self.data.time).age_s

        truncated = self.step_count >= self.max_steps
        if terminated or truncated:
            # Fraction of marker-steps hidden from the camera (0 = always visible).
            info["marker_hidden_ratio"] = \
                self._markers_hidden_total / (self.step_count * N_MARKERS)
            # Fraction of steps the live channel had no both-view measurement,
            # and the mean served precise-channel age — the two health signals
            # of the live-plus-BPS cube observation.
            info["live_hidden_ratio"] = self._live_hidden_total / self.step_count
            info["precise_age_mean"] = self._precise_age_sum / self.step_count
            info["episode_table_slide_distance_m"] = self._episode_table_slide_distance

        if self.render_mode == "human":
            self._render_human()

        return self._serve_obs(reset=False), float(terminated), terminated, truncated, info
