"""Vectorized 2D continuous Mini-Workbench environment.

Provides crisp, state-changing interactive primitives in a fully observable
2D workspace (continuous action space ``(dx, dy, grip_cmd) in [-1, 1]^3``):

- **Switch A** (top-left): edge-triggered binary toggle; optionally unlocks Drawer.
- **Drawer** (top-right): continuous slide ``d in [0, 1]`` operated by grasping
  and pulling its handle; hides Switch B and (optionally) the Block when closed.
- **Hidden Switch B** (inside drawer): occluded and inaccessible until drawer opens.
- **Block** (movable object): graspable continuous object; can spawn on the open
  tabletop (Stage 1) or hidden inside the drawer (Stage 2).
- **Goal Tray** (bottom-left): drop zone requiring the block to be released inside.
- **Button C** (mid-left) & **Slider** (bottom-right): reversible state-changing
  distractors (valid atomic skills in Stage 1; curiosity traps in Stage 2).

All physics run in vectorized NumPy arrays across ``num_envs`` parallel worlds.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# Holding codes
HOLD_NONE = 0
HOLD_HANDLE = 1
HOLD_BLOCK = 2
HOLD_SLIDER = 3

# Atomic skill definitions (Stage 1 multi-task pretraining)
ATOMIC_SKILLS: tuple[str, ...] = (
    "flip_switch_a",
    "open_drawer",
    "close_drawer",
    "flip_switch_b",
    "pick_block",
    "place_in_tray",
    "toggle_button_c",
    "slide_bar",
)
SKILL_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ATOMIC_SKILLS)}
NUM_SKILLS = len(ATOMIC_SKILLS)

# Unseen Stage 2 sparse compositional tasks (terminal success reward only)
COMPOSITIONAL_TASKS: tuple[str, ...] = (
    "open_and_flip",           # 2-step: open_drawer -> flip_switch_b
    "unlock_open_flip",        # 3-step: flip_switch_a -> open_drawer -> flip_switch_b
    "unlock_open_pick_place",  # 4-step: flip_switch_a -> open_drawer -> pick_block -> place_in_tray
    "double_lock_pick_place",  # 5-step: flip_switch_a -> slide_bar -> open_drawer -> pick_block -> place_in_tray
)

OBS_DIM = 31
ACT_DIM = 3

# Nominal (fixed-layout) workbench geometry (tabletop coordinates in [-1, 1]^2)
SW_A_POS = np.array([-0.68, 0.58], dtype=np.float32)
BUTTON_C_POS = np.array([-0.68, -0.02], dtype=np.float32)
TRAY_CENTER = np.array([-0.58, -0.60], dtype=np.float32)
TRAY_HALF_SIZE = np.array([0.17, 0.14], dtype=np.float32)

DRAWER_X = 0.45
DRAWER_HANDLE_Y_CLOSED = 0.54
DRAWER_SLIDE_LEN = 0.40
DRAWER_INTERIOR_Y_OFFSET = 0.19  # behind handle into cavity
SW_B_DX = -0.11
BLOCK_DRAWER_DX = 0.10

SLIDER_X_MIN = 0.22
SLIDER_X_MAX = 0.68
SLIDER_HALF_SPAN = 0.22
SLIDER_Y = -0.60

# Collision-free per-zone sampling ranges when randomize_layout=True
SW_A_RANGE_X = (-0.82, -0.35)
SW_A_RANGE_Y = (0.35, 0.80)
BTN_C_RANGE_X = (-0.82, -0.35)
BTN_C_RANGE_Y = (-0.18, 0.14)
TRAY_RANGE_X = (-0.76, -0.28)
TRAY_RANGE_Y = (-0.78, -0.44)
DRAWER_RANGE_X = (0.16, 0.68)
DRAWER_RANGE_Y = (0.38, 0.68)
SLIDER_RANGE_CX = (0.22, 0.64)
SLIDER_RANGE_Y = (-0.80, -0.38)

MAX_SPEED = 0.14
GRIP_RATE = 0.60
INTERACT_RADIUS = 0.14
GRIP_CLOSE_THRESH = 0.60
GRIP_RELEASE_THRESH = 0.40
DRAWER_VISIBLE_THRESH = 0.55
DRAWER_OPEN_THRESH = 0.72
DRAWER_CLOSED_THRESH = 0.15
DRAWER_LOCKED_MAX = 0.06
SLIDER_TARGET_THRESH = 0.75


@dataclass(frozen=True)
class EnvStateSnapshot:
    """Exact copy of physical environment state for one or more parallel envs.

    Direct 2D analogue of snapshotting ``(qpos, qvel)`` in MuJoCo Warp so a
    Go-Explore-style archive can reset training worlds to previously visited
    high-novelty states without any task-specific milestones.
    """

    sw_a_pos: np.ndarray
    btn_c_pos: np.ndarray
    tray_center: np.ndarray
    drawer_x: np.ndarray
    drawer_handle_y0: np.ndarray
    slider_x_min: np.ndarray
    slider_x_max: np.ndarray
    slider_y: np.ndarray
    ee_pos: np.ndarray
    grip: np.ndarray
    holding: np.ndarray
    sw_a: np.ndarray
    sw_b: np.ndarray
    button_c: np.ndarray
    button_c_init: np.ndarray
    drawer_pos: np.ndarray
    slider_pos: np.ndarray
    block_pos: np.ndarray
    block_in_drawer: np.ndarray
    lock_obs_override: np.ndarray
    prev_sw_a_eng: np.ndarray
    prev_sw_b_eng: np.ndarray
    prev_btn_c_eng: np.ndarray
    step_count: np.ndarray
    prev_dist_metric: np.ndarray
    ever_unlocked: np.ndarray
    ever_opened: np.ndarray
    ever_picked: np.ndarray

    def take_one(self, idx: int) -> EnvStateSnapshot:
        """Extract a single-env slice (leading dim 1) from a batched snapshot."""
        sl = slice(idx, idx + 1)
        return EnvStateSnapshot(
            sw_a_pos=self.sw_a_pos[sl].copy(),
            btn_c_pos=self.btn_c_pos[sl].copy(),
            tray_center=self.tray_center[sl].copy(),
            drawer_x=self.drawer_x[sl].copy(),
            drawer_handle_y0=self.drawer_handle_y0[sl].copy(),
            slider_x_min=self.slider_x_min[sl].copy(),
            slider_x_max=self.slider_x_max[sl].copy(),
            slider_y=self.slider_y[sl].copy(),
            ee_pos=self.ee_pos[sl].copy(),
            grip=self.grip[sl].copy(),
            holding=self.holding[sl].copy(),
            sw_a=self.sw_a[sl].copy(),
            sw_b=self.sw_b[sl].copy(),
            button_c=self.button_c[sl].copy(),
            button_c_init=self.button_c_init[sl].copy(),
            drawer_pos=self.drawer_pos[sl].copy(),
            slider_pos=self.slider_pos[sl].copy(),
            block_pos=self.block_pos[sl].copy(),
            block_in_drawer=self.block_in_drawer[sl].copy(),
            lock_obs_override=self.lock_obs_override[sl].copy(),
            prev_sw_a_eng=self.prev_sw_a_eng[sl].copy(),
            prev_sw_b_eng=self.prev_sw_b_eng[sl].copy(),
            prev_btn_c_eng=self.prev_btn_c_eng[sl].copy(),
            step_count=self.step_count[sl].copy(),
            prev_dist_metric=self.prev_dist_metric[sl].copy(),
            ever_unlocked=self.ever_unlocked[sl].copy(),
            ever_opened=self.ever_opened[sl].copy(),
            ever_picked=self.ever_picked[sl].copy(),
        )


@dataclass(frozen=True)
class TaskSpec:
    """Configuration for a Stage 1 atomic task or Stage 2 compositional task."""

    name: str
    is_compositional: bool
    max_steps: int
    drawer_locked_by_switch_a: bool
    block_starts_in_drawer: bool
    drawer_also_locked_by_slider: bool = False
    drawer_starts_open: bool = False
    start_holding_block: bool = False


TASK_SPECS: dict[str, TaskSpec] = {
    # Stage 1 atomic tasks (28 ticks, maintain goal state so macro-steps compose cleanly)
    "flip_switch_a": TaskSpec(
        name="flip_switch_a",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
    ),
    "open_drawer": TaskSpec(
        name="open_drawer",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
        drawer_starts_open=False,
    ),
    "close_drawer": TaskSpec(
        name="close_drawer",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
        drawer_starts_open=True,
    ),
    "flip_switch_b": TaskSpec(
        name="flip_switch_b",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
        drawer_starts_open=True,
    ),
    "pick_block": TaskSpec(
        name="pick_block",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
        drawer_starts_open=True,
    ),
    "place_in_tray": TaskSpec(
        name="place_in_tray",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
        start_holding_block=True,
    ),
    "toggle_button_c": TaskSpec(
        name="toggle_button_c",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
    ),
    "slide_bar": TaskSpec(
        name="slide_bar",
        is_compositional=False,
        max_steps=28,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
    ),
    # Stage 2 unseen sparse compositional chains (terminal reward ONLY)
    "open_and_flip": TaskSpec(
        name="open_and_flip",
        is_compositional=True,
        max_steps=80,
        drawer_locked_by_switch_a=False,
        block_starts_in_drawer=False,
        drawer_starts_open=False,
    ),
    "unlock_open_flip": TaskSpec(
        name="unlock_open_flip",
        is_compositional=True,
        max_steps=80,
        drawer_locked_by_switch_a=True,
        block_starts_in_drawer=False,
        drawer_starts_open=False,
    ),
    "unlock_open_pick_place": TaskSpec(
        name="unlock_open_pick_place",
        is_compositional=True,
        max_steps=96,
        drawer_locked_by_switch_a=True,
        block_starts_in_drawer=True,
        drawer_starts_open=False,
    ),
    "double_lock_pick_place": TaskSpec(
        name="double_lock_pick_place",
        is_compositional=True,
        max_steps=112,
        drawer_locked_by_switch_a=True,
        drawer_also_locked_by_slider=True,
        block_starts_in_drawer=True,
        drawer_starts_open=False,
    ),
}


class MiniWorkbenchEnv:
    """Fast vectorized 2D continuous workbench environment."""

    def __init__(
        self,
        num_envs: int,
        task_name: str,
        seed: int = 0,
        max_steps: int | None = None,
        randomize_layout: bool = False,
    ) -> None:
        if task_name not in TASK_SPECS:
            raise ValueError(f"Unknown task {task_name!r}; expected one of {sorted(TASK_SPECS)}")
        self.num_envs = int(num_envs)
        self.spec = TASK_SPECS[task_name]
        self.max_steps = int(max_steps) if max_steps is not None else self.spec.max_steps
        self.randomize_layout = bool(randomize_layout)
        self.rng = np.random.default_rng(seed)

        # Allocate vectorized state buffers
        n = self.num_envs
        # Per-env fixture coordinates (fixed to nominal constants unless randomize_layout=True)
        self.sw_a_pos = np.broadcast_to(SW_A_POS, (n, 2)).copy()
        self.btn_c_pos = np.broadcast_to(BUTTON_C_POS, (n, 2)).copy()
        self.tray_center = np.broadcast_to(TRAY_CENTER, (n, 2)).copy()
        self.drawer_x = np.full(n, DRAWER_X, dtype=np.float32)
        self.drawer_handle_y0 = np.full(n, DRAWER_HANDLE_Y_CLOSED, dtype=np.float32)
        self.slider_x_min = np.full(n, SLIDER_X_MIN, dtype=np.float32)
        self.slider_x_max = np.full(n, SLIDER_X_MAX, dtype=np.float32)
        self.slider_y = np.full(n, SLIDER_Y, dtype=np.float32)
        self.ee_pos = np.zeros((n, 2), dtype=np.float32)
        self.grip = np.zeros(n, dtype=np.float32)
        self.holding = np.zeros(n, dtype=np.int32)

        self.sw_a = np.zeros(n, dtype=np.float32)
        self.sw_b = np.zeros(n, dtype=np.float32)
        self.button_c = np.zeros(n, dtype=np.float32)
        self.button_c_init = np.zeros(n, dtype=np.float32)

        self.drawer_pos = np.zeros(n, dtype=np.float32)
        self.slider_pos = np.zeros(n, dtype=np.float32)

        self.block_pos = np.zeros((n, 2), dtype=np.float32)
        self.block_in_drawer = np.zeros(n, dtype=bool)
        # In Stage 1, randomize the observed lock flag on non-drawer skills so
        # atomic skills stay invariant to locked/unlocked states in Stage 2.
        self.lock_obs_override = np.ones(n, dtype=bool)

        # Rising-edge engagement latches for switches/button
        self.prev_sw_a_eng = np.zeros(n, dtype=bool)
        self.prev_sw_b_eng = np.zeros(n, dtype=bool)
        self.prev_btn_c_eng = np.zeros(n, dtype=bool)

        self.step_count = np.zeros(n, dtype=np.int32)
        self.prev_dist_metric = np.zeros(n, dtype=np.float32)

        # Diagnostic milestone flags (NEVER passed to policy or reward)
        self.ever_unlocked = np.zeros(n, dtype=bool)
        self.ever_opened = np.zeros(n, dtype=bool)
        self.ever_picked = np.zeros(n, dtype=bool)

        self.reset()

    def _handle_pos(self) -> np.ndarray:
        out = np.empty((self.num_envs, 2), dtype=np.float32)
        out[:, 0] = self.drawer_x
        out[:, 1] = self.drawer_handle_y0 - DRAWER_SLIDE_LEN * self.drawer_pos
        return out

    def _sw_b_pos(self) -> np.ndarray:
        out = np.empty((self.num_envs, 2), dtype=np.float32)
        out[:, 0] = self.drawer_x + SW_B_DX
        out[:, 1] = (
            self.drawer_handle_y0
            + DRAWER_INTERIOR_Y_OFFSET
            - DRAWER_SLIDE_LEN * self.drawer_pos
        )
        return out

    def _drawer_block_home(self) -> np.ndarray:
        out = np.empty((self.num_envs, 2), dtype=np.float32)
        out[:, 0] = self.drawer_x + BLOCK_DRAWER_DX
        out[:, 1] = (
            self.drawer_handle_y0
            + DRAWER_INTERIOR_Y_OFFSET
            - DRAWER_SLIDE_LEN * self.drawer_pos
        )
        return out

    def _slider_pos_xy(self) -> np.ndarray:
        out = np.empty((self.num_envs, 2), dtype=np.float32)
        out[:, 0] = self.slider_x_min + (self.slider_x_max - self.slider_x_min) * self.slider_pos
        out[:, 1] = self.slider_y
        return out

    def _drawer_unlocked(self) -> np.ndarray:
        if self.spec.drawer_locked_by_switch_a:
            unlocked = self.sw_a > 0.5
            if self.spec.drawer_also_locked_by_slider:
                unlocked = unlocked & (self.slider_pos >= SLIDER_TARGET_THRESH)
            return unlocked
        if not self.spec.is_compositional and self.spec.name not in ("open_drawer", "close_drawer"):
            return self.lock_obs_override
        return np.ones(self.num_envs, dtype=bool)

    def _block_visible(self) -> np.ndarray:
        return (~self.block_in_drawer) | (self.drawer_pos >= DRAWER_VISIBLE_THRESH)

    def _block_in_tray(self) -> np.ndarray:
        dx = np.abs(self.block_pos[:, 0] - self.tray_center[:, 0])
        dy = np.abs(self.block_pos[:, 1] - self.tray_center[:, 1])
        return (
            (dx <= TRAY_HALF_SIZE[0])
            & (dy <= TRAY_HALF_SIZE[1])
            & (self.holding != HOLD_BLOCK)
            & self._block_visible()
        )

    def reset(self, env_ids: np.ndarray | None = None) -> np.ndarray:
        if env_ids is None:
            idx = np.arange(self.num_envs, dtype=np.int32)
        else:
            idx = np.asarray(env_ids, dtype=np.int32)
            if idx.size == 0:
                return self.get_obs()
        k = idx.size

        # Sample per-episode fixture mounts if randomize_layout=True
        if self.randomize_layout:
            self.sw_a_pos[idx, 0] = self.rng.uniform(*SW_A_RANGE_X, size=k).astype(np.float32)
            self.sw_a_pos[idx, 1] = self.rng.uniform(*SW_A_RANGE_Y, size=k).astype(np.float32)
            self.btn_c_pos[idx, 0] = self.rng.uniform(*BTN_C_RANGE_X, size=k).astype(np.float32)
            self.btn_c_pos[idx, 1] = self.rng.uniform(*BTN_C_RANGE_Y, size=k).astype(np.float32)
            self.tray_center[idx, 0] = self.rng.uniform(*TRAY_RANGE_X, size=k).astype(np.float32)
            self.tray_center[idx, 1] = self.rng.uniform(*TRAY_RANGE_Y, size=k).astype(np.float32)
            self.drawer_x[idx] = self.rng.uniform(*DRAWER_RANGE_X, size=k).astype(np.float32)
            self.drawer_handle_y0[idx] = self.rng.uniform(*DRAWER_RANGE_Y, size=k).astype(np.float32)
            sl_cx = self.rng.uniform(*SLIDER_RANGE_CX, size=k).astype(np.float32)
            self.slider_x_min[idx] = sl_cx - SLIDER_HALF_SPAN
            self.slider_x_max[idx] = sl_cx + SLIDER_HALF_SPAN
            self.slider_y[idx] = self.rng.uniform(*SLIDER_RANGE_Y, size=k).astype(np.float32)
        else:
            self.sw_a_pos[idx] = SW_A_POS
            self.btn_c_pos[idx] = BUTTON_C_POS
            self.tray_center[idx] = TRAY_CENTER
            self.drawer_x[idx] = DRAWER_X
            self.drawer_handle_y0[idx] = DRAWER_HANDLE_Y_CLOSED
            self.slider_x_min[idx] = SLIDER_X_MIN
            self.slider_x_max[idx] = SLIDER_X_MAX
            self.slider_y[idx] = SLIDER_Y

        # Randomize end-effector start: central in Stage 2, full workspace in Stage 1
        # so atomic skills handle arbitrary inter-skill handoff poses seamlessly.
        if self.spec.is_compositional:
            self.ee_pos[idx, 0] = self.rng.uniform(-0.45, 0.35, size=k).astype(np.float32)
            self.ee_pos[idx, 1] = self.rng.uniform(-0.35, 0.35, size=k).astype(np.float32)
            self.grip[idx] = 0.0
        else:
            self.ee_pos[idx, 0] = self.rng.uniform(-0.85, 0.85, size=k).astype(np.float32)
            self.ee_pos[idx, 1] = self.rng.uniform(-0.85, 0.85, size=k).astype(np.float32)
            self.grip[idx] = self.rng.choice([0.0, 1.0], size=k).astype(np.float32)
        self.holding[idx] = HOLD_NONE

        self.sw_a[idx] = 0.0
        self.sw_b[idx] = 0.0
        if self.spec.name == "toggle_button_c":
            init_btn = self.rng.choice([0.0, 1.0], size=k).astype(np.float32)
            self.button_c[idx] = init_btn
            self.button_c_init[idx] = init_btn
        else:
            self.button_c[idx] = 0.0
            self.button_c_init[idx] = 0.0

        if self.spec.drawer_starts_open:
            self.drawer_pos[idx] = self.rng.uniform(0.78, 1.0, size=k).astype(np.float32)
        elif self.spec.name == "open_drawer":
            self.drawer_pos[idx] = self.rng.uniform(0.0, 0.30, size=k).astype(np.float32)
        else:
            self.drawer_pos[idx] = 0.0

        # Slider starts on left side
        self.slider_pos[idx] = self.rng.uniform(0.0, 0.15, size=k).astype(np.float32)

        # Block placement
        if self.spec.block_starts_in_drawer:
            self.block_in_drawer[idx] = True
            self.block_pos[idx] = self._drawer_block_home()[idx]
        elif self.spec.name == "pick_block":
            # Practice picking from BOTH tabletop (50%) and open drawer interior (50%)
            # so pick_block handles both randomized tabletop and randomized open-drawer starts.
            in_drw = self.rng.random(k) < 0.50
            self.block_in_drawer[idx] = in_drw
            table_xy = np.stack(
                [
                    self.rng.uniform(-0.35, 0.35, size=k),
                    self.rng.uniform(-0.45, 0.30, size=k),
                ],
                axis=-1,
            ).astype(np.float32)
            drawer_xy = self._drawer_block_home()[idx]
            self.block_pos[idx] = np.where(in_drw[:, None], drawer_xy, table_xy)
        else:
            self.block_in_drawer[idx] = False
            self.block_pos[idx, 0] = self.rng.uniform(-0.25, 0.15, size=k).astype(np.float32)
            self.block_pos[idx, 1] = self.rng.uniform(-0.30, 0.15, size=k).astype(np.float32)

        if self.spec.start_holding_block:
            # Start holding the block across the full reachable workspace (including open drawer)
            self.ee_pos[idx, 0] = self.rng.uniform(-0.75, 0.75, size=k).astype(np.float32)
            self.ee_pos[idx, 1] = self.rng.uniform(-0.35, 0.70, size=k).astype(np.float32)
            self.grip[idx] = 1.0
            self.holding[idx] = HOLD_BLOCK
            self.block_in_drawer[idx] = False
            self.block_pos[idx] = self.ee_pos[idx]

        # During Stage 1, randomize unrelated fixtures and initial holds so atomic
        # skills cleanly release prior fixtures and compose seamlessly in Stage 2.
        self.lock_obs_override[idx] = True
        if not self.spec.is_compositional:
            if self.spec.name not in ("open_drawer", "close_drawer"):
                self.lock_obs_override[idx] = self.rng.random(k) < 0.5
            if self.spec.name != "flip_switch_a":
                self.sw_a[idx] = self.rng.choice([0.0, 1.0], size=k).astype(np.float32)
            if self.spec.name != "toggle_button_c":
                self.button_c[idx] = self.rng.choice([0.0, 1.0], size=k).astype(np.float32)
            if self.spec.name != "slide_bar":
                self.slider_pos[idx] = self.rng.uniform(0.0, 1.0, size=k).astype(np.float32)
            if self.spec.name not in ("open_drawer", "close_drawer", "flip_switch_b", "pick_block"):
                self.drawer_pos[idx] = self.rng.choice([0.0, 0.9], size=k).astype(np.float32)
            if self.spec.name != "flip_switch_b":
                self.sw_b[idx] = self.rng.choice([0.0, 1.0], size=k).astype(np.float32)
            # Also practice with block hidden inside closed drawer on non-block skills
            if self.spec.name not in ("pick_block", "place_in_tray"):
                hide_blk = self.rng.random(k) < 0.5
                hi_blk = idx[hide_blk]
                if hi_blk.size > 0:
                    self.block_in_drawer[hi_blk] = True
                    self.block_pos[hi_blk] = self._drawer_block_home()[hi_blk]

            if self.spec.name != "place_in_tray":
                u = self.rng.random(k)
                # 25%: start holding handle (e.g., right after open_drawer)
                h_handle = u < 0.25
                if np.any(h_handle):
                    hi = idx[h_handle]
                    self.holding[hi] = HOLD_HANDLE
                    self.grip[hi] = 1.0
                    self.ee_pos[hi] = self._handle_pos()[hi]
                # 15%: start holding slider (e.g., right after slide_bar)
                h_slider = (u >= 0.25) & (u < 0.40)
                if np.any(h_slider):
                    si = idx[h_slider]
                    self.holding[si] = HOLD_SLIDER
                    self.grip[si] = 1.0
                    self.ee_pos[si] = self._slider_pos_xy()[si]
                # 15%: start holding block (for non-pick skills)
                if self.spec.name != "pick_block":
                    h_blk = (u >= 0.40) & (u < 0.55)
                    if np.any(h_blk):
                        bi = idx[h_blk]
                        self.holding[bi] = HOLD_BLOCK
                        self.grip[bi] = 1.0
                        self.block_in_drawer[bi] = False
                        self.block_pos[bi] = self.ee_pos[bi]

        self.prev_sw_a_eng[idx] = False
        self.prev_sw_b_eng[idx] = False
        self.prev_btn_c_eng[idx] = False
        self.step_count[idx] = 0
        self.ever_unlocked[idx] = self._drawer_unlocked()[idx]
        self.ever_opened[idx] = self.drawer_pos[idx] >= DRAWER_OPEN_THRESH
        self.ever_picked[idx] = self.holding[idx] == HOLD_BLOCK
        self.prev_dist_metric[idx] = self._shaping_metric()[idx]
        return self.get_obs()

    def snapshot_states(self, env_ids: np.ndarray | None = None) -> EnvStateSnapshot:
        """Capture an exact copy of physical state for ``env_ids`` (default: all)."""
        if env_ids is None:
            idx = np.arange(self.num_envs, dtype=np.int32)
        else:
            idx = np.asarray(env_ids, dtype=np.int32)
        return EnvStateSnapshot(
            sw_a_pos=self.sw_a_pos[idx].copy(),
            btn_c_pos=self.btn_c_pos[idx].copy(),
            tray_center=self.tray_center[idx].copy(),
            drawer_x=self.drawer_x[idx].copy(),
            drawer_handle_y0=self.drawer_handle_y0[idx].copy(),
            slider_x_min=self.slider_x_min[idx].copy(),
            slider_x_max=self.slider_x_max[idx].copy(),
            slider_y=self.slider_y[idx].copy(),
            ee_pos=self.ee_pos[idx].copy(),
            grip=self.grip[idx].copy(),
            holding=self.holding[idx].copy(),
            sw_a=self.sw_a[idx].copy(),
            sw_b=self.sw_b[idx].copy(),
            button_c=self.button_c[idx].copy(),
            button_c_init=self.button_c_init[idx].copy(),
            drawer_pos=self.drawer_pos[idx].copy(),
            slider_pos=self.slider_pos[idx].copy(),
            block_pos=self.block_pos[idx].copy(),
            block_in_drawer=self.block_in_drawer[idx].copy(),
            lock_obs_override=self.lock_obs_override[idx].copy(),
            prev_sw_a_eng=self.prev_sw_a_eng[idx].copy(),
            prev_sw_b_eng=self.prev_sw_b_eng[idx].copy(),
            prev_btn_c_eng=self.prev_btn_c_eng[idx].copy(),
            step_count=self.step_count[idx].copy(),
            prev_dist_metric=self.prev_dist_metric[idx].copy(),
            ever_unlocked=self.ever_unlocked[idx].copy(),
            ever_opened=self.ever_opened[idx].copy(),
            ever_picked=self.ever_picked[idx].copy(),
        )

    def restore_states(
        self,
        env_ids: np.ndarray,
        snapshots: list[EnvStateSnapshot] | EnvStateSnapshot,
        reset_step_count: bool = True,
    ) -> np.ndarray:
        """Restore physical state for ``env_ids`` from one batched or per-env snapshots."""
        idx = np.asarray(env_ids, dtype=np.int32)
        if idx.size == 0:
            return self.get_obs()
        if isinstance(snapshots, EnvStateSnapshot):
            snap = snapshots
            if snap.ee_pos.shape[0] != idx.size:
                raise ValueError(
                    f"Snapshot batch size {snap.ee_pos.shape[0]} != len(env_ids) {idx.size}"
                )
            self.sw_a_pos[idx] = snap.sw_a_pos
            self.btn_c_pos[idx] = snap.btn_c_pos
            self.tray_center[idx] = snap.tray_center
            self.drawer_x[idx] = snap.drawer_x
            self.drawer_handle_y0[idx] = snap.drawer_handle_y0
            self.slider_x_min[idx] = snap.slider_x_min
            self.slider_x_max[idx] = snap.slider_x_max
            self.slider_y[idx] = snap.slider_y
            self.ee_pos[idx] = snap.ee_pos
            self.grip[idx] = snap.grip
            self.holding[idx] = snap.holding
            self.sw_a[idx] = snap.sw_a
            self.sw_b[idx] = snap.sw_b
            self.button_c[idx] = snap.button_c
            self.button_c_init[idx] = snap.button_c_init
            self.drawer_pos[idx] = snap.drawer_pos
            self.slider_pos[idx] = snap.slider_pos
            self.block_pos[idx] = snap.block_pos
            self.block_in_drawer[idx] = snap.block_in_drawer
            self.lock_obs_override[idx] = snap.lock_obs_override
            self.prev_sw_a_eng[idx] = snap.prev_sw_a_eng
            self.prev_sw_b_eng[idx] = snap.prev_sw_b_eng
            self.prev_btn_c_eng[idx] = snap.prev_btn_c_eng
            self.step_count[idx] = 0 if reset_step_count else snap.step_count
            self.prev_dist_metric[idx] = snap.prev_dist_metric
            self.ever_unlocked[idx] = snap.ever_unlocked
            self.ever_opened[idx] = snap.ever_opened
            self.ever_picked[idx] = snap.ever_picked
        else:
            if len(snapshots) != idx.size:
                raise ValueError(f"Expected {idx.size} snapshots, got {len(snapshots)}")
            for env_i, snap in zip(idx, snapshots):
                self.sw_a_pos[env_i] = snap.sw_a_pos[0]
                self.btn_c_pos[env_i] = snap.btn_c_pos[0]
                self.tray_center[env_i] = snap.tray_center[0]
                self.drawer_x[env_i] = snap.drawer_x[0]
                self.drawer_handle_y0[env_i] = snap.drawer_handle_y0[0]
                self.slider_x_min[env_i] = snap.slider_x_min[0]
                self.slider_x_max[env_i] = snap.slider_x_max[0]
                self.slider_y[env_i] = snap.slider_y[0]
                self.ee_pos[env_i] = snap.ee_pos[0]
                self.grip[env_i] = snap.grip[0]
                self.holding[env_i] = snap.holding[0]
                self.sw_a[env_i] = snap.sw_a[0]
                self.sw_b[env_i] = snap.sw_b[0]
                self.button_c[env_i] = snap.button_c[0]
                self.button_c_init[env_i] = snap.button_c_init[0]
                self.drawer_pos[env_i] = snap.drawer_pos[0]
                self.slider_pos[env_i] = snap.slider_pos[0]
                self.block_pos[env_i] = snap.block_pos[0]
                self.block_in_drawer[env_i] = snap.block_in_drawer[0]
                self.lock_obs_override[env_i] = snap.lock_obs_override[0]
                self.prev_sw_a_eng[env_i] = snap.prev_sw_a_eng[0]
                self.prev_sw_b_eng[env_i] = snap.prev_sw_b_eng[0]
                self.prev_btn_c_eng[env_i] = snap.prev_btn_c_eng[0]
                self.step_count[env_i] = 0 if reset_step_count else snap.step_count[0]
                self.prev_dist_metric[env_i] = snap.prev_dist_metric[0]
                self.ever_unlocked[env_i] = snap.ever_unlocked[0]
                self.ever_opened[env_i] = snap.ever_opened[0]
                self.ever_picked[env_i] = snap.ever_picked[0]
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        obs = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        obs[:, 0:2] = self.ee_pos
        obs[:, 2] = self.grip
        obs[:, 3] = (self.holding == HOLD_NONE).astype(np.float32)
        obs[:, 4] = (self.holding == HOLD_HANDLE).astype(np.float32)
        obs[:, 5] = (self.holding == HOLD_BLOCK).astype(np.float32)
        obs[:, 6] = (self.holding == HOLD_SLIDER).astype(np.float32)

        obs[:, 7] = self.sw_a
        obs[:, 8] = self.drawer_pos
        obs[:, 9] = self._drawer_unlocked().astype(np.float32)
        obs[:, 10] = (self.drawer_pos >= DRAWER_OPEN_THRESH).astype(np.float32)

        sw_b_vis = (self.drawer_pos >= DRAWER_VISIBLE_THRESH).astype(np.float32)
        sw_b_xy = self._sw_b_pos()
        obs[:, 11] = sw_b_vis
        obs[:, 12] = sw_b_xy[:, 0] * sw_b_vis
        obs[:, 13] = sw_b_xy[:, 1] * sw_b_vis
        obs[:, 14] = self.sw_b * sw_b_vis

        blk_vis = self._block_visible().astype(np.float32)
        obs[:, 15] = blk_vis
        obs[:, 16] = self.block_pos[:, 0] * blk_vis
        obs[:, 17] = self.block_pos[:, 1] * blk_vis
        obs[:, 18] = self._block_in_tray().astype(np.float32)

        obs[:, 19] = self.button_c
        obs[:, 20] = self.slider_pos

        handle_xy = self._handle_pos()
        slider_xy = self._slider_pos_xy()
        obs[:, 21:23] = handle_xy
        obs[:, 23:25] = slider_xy
        obs[:, 25:27] = self.sw_a_pos
        obs[:, 27:29] = self.btn_c_pos
        obs[:, 29:31] = self.tray_center
        return obs

    def _shaping_metric(self) -> np.ndarray:
        """Dense potential used ONLY for Stage 1 atomic skill pretraining."""
        name = self.spec.name
        if name == "flip_switch_a":
            return -np.linalg.norm(self.ee_pos - self.sw_a_pos, axis=-1)
        if name == "toggle_button_c":
            return -np.linalg.norm(self.ee_pos - self.btn_c_pos, axis=-1)
        if name == "flip_switch_b":
            return -np.linalg.norm(self.ee_pos - self._sw_b_pos(), axis=-1)
        if name == "open_drawer":
            d_handle = np.linalg.norm(self.ee_pos - self._handle_pos(), axis=-1)
            return -d_handle + 2.5 * self.drawer_pos
        if name == "close_drawer":
            d_handle = np.linalg.norm(self.ee_pos - self._handle_pos(), axis=-1)
            return -d_handle - 2.5 * self.drawer_pos
        if name == "slide_bar":
            d_slider = np.linalg.norm(self.ee_pos - self._slider_pos_xy(), axis=-1)
            return -d_slider + 2.5 * self.slider_pos
        if name == "pick_block":
            d_blk = np.linalg.norm(self.ee_pos - self.block_pos, axis=-1)
            return -d_blk + 0.8 * (self.holding == HOLD_BLOCK).astype(np.float32)
        if name == "place_in_tray":
            d_tray = np.linalg.norm(self.block_pos - self.tray_center, axis=-1)
            return -1.5 * d_tray
        return np.zeros(self.num_envs, dtype=np.float32)

    def _check_success(self) -> np.ndarray:
        name = self.spec.name
        if name == "flip_switch_a":
            return self.sw_a > 0.5
        if name == "open_drawer":
            return self.drawer_pos >= DRAWER_OPEN_THRESH
        if name == "close_drawer":
            return self.drawer_pos <= DRAWER_CLOSED_THRESH
        if name == "flip_switch_b":
            return (self.drawer_pos >= DRAWER_OPEN_THRESH) & (self.sw_b > 0.5)
        if name == "pick_block":
            return self.holding == HOLD_BLOCK
        if name == "place_in_tray":
            return self._block_in_tray()
        if name == "toggle_button_c":
            return np.abs(self.button_c - self.button_c_init) > 0.5
        if name == "slide_bar":
            return (self.slider_pos >= SLIDER_TARGET_THRESH) & (self.holding != HOLD_SLIDER)
        # Stage 2 unseen compositional tasks
        if name == "open_and_flip":
            return (self.drawer_pos >= DRAWER_OPEN_THRESH) & (self.sw_b > 0.5)
        if name == "unlock_open_flip":
            return (self.sw_a > 0.5) & (self.drawer_pos >= DRAWER_OPEN_THRESH) & (self.sw_b > 0.5)
        if name in ("unlock_open_pick_place", "double_lock_pick_place"):
            return self._block_in_tray()
        raise ValueError(f"Unhandled task {name!r}")

    def step(
        self, actions: np.ndarray, auto_reset: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, ACT_DIM):
            raise ValueError(f"Expected actions shape {(self.num_envs, ACT_DIM)}, got {actions.shape}")
        actions = np.clip(actions, -1.0, 1.0)

        prev_grip = self.grip.copy()
        self.ee_pos = np.clip(self.ee_pos + MAX_SPEED * actions[:, :2], -1.0, 1.0)
        self.grip = np.clip(self.grip + GRIP_RATE * actions[:, 2], 0.0, 1.0)

        # 1. Release if gripper opened below release threshold
        releasing = (self.holding != HOLD_NONE) & (self.grip < GRIP_RELEASE_THRESH)
        released_block = releasing & (self.holding == HOLD_BLOCK)
        self.holding[releasing] = HOLD_NONE
        if np.any(released_block):
            # Keep block where released; no longer tied to drawer cavity
            self.block_in_drawer[released_block] = False

        # 2. Grasp transition: must transition from open (< thresh) to closed (>= thresh)
        closing_edge = (
            (self.holding == HOLD_NONE)
            & (prev_grip < GRIP_CLOSE_THRESH)
            & (self.grip >= GRIP_CLOSE_THRESH)
        )
        if np.any(closing_edge):
            handle_xy = self._handle_pos()
            slider_xy = self._slider_pos_xy()
            d_handle = np.linalg.norm(self.ee_pos - handle_xy, axis=-1)
            d_block = np.linalg.norm(self.ee_pos - self.block_pos, axis=-1)
            d_slider = np.linalg.norm(self.ee_pos - slider_xy, axis=-1)

            can_block = closing_edge & self._block_visible() & (d_block <= INTERACT_RADIUS)
            # Only allow grasping block inside drawer once drawer is open enough
            in_closed_drawer = self.block_in_drawer & (self.drawer_pos < DRAWER_OPEN_THRESH - 0.07)
            can_block = can_block & (~in_closed_drawer)
            can_handle = closing_edge & (~can_block) & (d_handle <= INTERACT_RADIUS)
            can_slider = closing_edge & (~can_block) & (~can_handle) & (d_slider <= INTERACT_RADIUS)

            self.holding[can_block] = HOLD_BLOCK
            self.block_in_drawer[can_block] = False
            self.holding[can_handle] = HOLD_HANDLE
            self.holding[can_slider] = HOLD_SLIDER

        # 3. Update held object / drawer / slider kinematics
        held_handle = self.holding == HOLD_HANDLE
        if np.any(held_handle):
            unlocked = self._drawer_unlocked()
            max_d = np.where(unlocked, 1.0, DRAWER_LOCKED_MAX).astype(np.float32)
            target_d = (self.drawer_handle_y0 - self.ee_pos[:, 1]) / DRAWER_SLIDE_LEN
            new_d = np.clip(target_d, 0.0, max_d)
            self.drawer_pos[held_handle] = new_d[held_handle]
            # Keep end-effector coupled to handle along constraint
            h_xy = self._handle_pos()
            self.ee_pos[held_handle] = h_xy[held_handle]

        # If block still rests inside drawer cavity, slide it with the drawer
        if np.any(self.block_in_drawer):
            self.block_pos[self.block_in_drawer] = self._drawer_block_home()[self.block_in_drawer]

        held_block = self.holding == HOLD_BLOCK
        if np.any(held_block):
            self.block_pos[held_block] = self.ee_pos[held_block]

        held_slider = self.holding == HOLD_SLIDER
        if np.any(held_slider):
            target_u = (self.ee_pos[:, 0] - self.slider_x_min) / (self.slider_x_max - self.slider_x_min)
            self.slider_pos[held_slider] = np.clip(target_u[held_slider], 0.0, 1.0)
            s_xy = self._slider_pos_xy()
            self.ee_pos[held_slider] = s_xy[held_slider]

        # 4. Edge-triggered switches & button (require empty closed gripper in zone)
        empty_closed = (self.holding == HOLD_NONE) & (self.grip >= GRIP_CLOSE_THRESH)
        sw_a_eng = empty_closed & (np.linalg.norm(self.ee_pos - self.sw_a_pos, axis=-1) <= INTERACT_RADIUS)
        sw_a_flip = sw_a_eng & (~self.prev_sw_a_eng)
        self.sw_a[sw_a_flip] = 1.0 - self.sw_a[sw_a_flip]
        self.prev_sw_a_eng = sw_a_eng

        sw_b_accessible = self.drawer_pos >= (DRAWER_OPEN_THRESH - 0.07)
        sw_b_eng = (
            empty_closed
            & sw_b_accessible
            & (np.linalg.norm(self.ee_pos - self._sw_b_pos(), axis=-1) <= INTERACT_RADIUS)
        )
        sw_b_flip = sw_b_eng & (~self.prev_sw_b_eng)
        self.sw_b[sw_b_flip] = 1.0 - self.sw_b[sw_b_flip]
        self.prev_sw_b_eng = sw_b_eng

        btn_c_eng = empty_closed & (
            np.linalg.norm(self.ee_pos - self.btn_c_pos, axis=-1) <= INTERACT_RADIUS
        )
        btn_c_flip = btn_c_eng & (~self.prev_btn_c_eng)
        self.button_c[btn_c_flip] = 1.0 - self.button_c[btn_c_flip]
        self.prev_btn_c_eng = btn_c_eng

        # 5. Bookkeeping, rewards & termination
        self.step_count += 1
        self.ever_unlocked |= self._drawer_unlocked()
        self.ever_opened |= self.drawer_pos >= DRAWER_OPEN_THRESH
        self.ever_picked |= self.holding == HOLD_BLOCK

        success = self._check_success()
        timeout = self.step_count >= self.max_steps

        if self.spec.is_compositional:
            # STRICT terminal-success-only sparse reward! Zero shaping, zero milestones.
            done = success | timeout
            reward = success.astype(np.float32)
        else:
            # Stage 1: run full short episode (no early exit) so atomic skills learn to
            # reach AND stably maintain their goal state across a 16-tick Stage 2 macro-step.
            done = timeout
            curr_metric = self._shaping_metric()
            delta = curr_metric - self.prev_dist_metric
            self.prev_dist_metric = curr_metric
            reward = (0.4 * delta + 0.35 * success.astype(np.float32) - 0.005).astype(np.float32)

        info = {
            "success": success.copy(),
            "timeout": timeout.copy(),
            "ever_unlocked": self.ever_unlocked.copy(),
            "ever_opened": self.ever_opened.copy(),
            "ever_picked": self.ever_picked.copy(),
            "step_count": self.step_count.copy(),
        }

        if auto_reset and np.any(done):
            done_ids = np.nonzero(done)[0]
            self.reset(done_ids)

        return self.get_obs(), reward, done, info
