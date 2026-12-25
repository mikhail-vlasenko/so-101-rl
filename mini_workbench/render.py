"""Top-down matplotlib rendering helper for visual inspection of Mini-Workbench."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from mini_workbench.env import (
    BUTTON_C_POS,
    DRAWER_HANDLE_Y_CLOSED,
    DRAWER_SLIDE_LEN,
    DRAWER_VISIBLE_THRESH,
    DRAWER_X,
    HOLD_BLOCK,
    HOLD_HANDLE,
    HOLD_SLIDER,
    SLIDER_X_MAX,
    SLIDER_X_MIN,
    SLIDER_Y,
    SW_A_POS,
    TRAY_CENTER,
    TRAY_HALF_SIZE,
    MiniWorkbenchEnv,
)


def draw_workbench_state(ax: plt.Axes, env: MiniWorkbenchEnv, env_idx: int = 0, title: str = "") -> None:
    """Render a single workbench state onto a matplotlib axis."""
    ax.clear()
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.set_facecolor("#f6f7f9")
    ax.set_xticks([])
    ax.set_yticks([])

    # Goal tray
    tray_c = env.tray_center[env_idx]
    tray = Rectangle(
        (tray_c[0] - TRAY_HALF_SIZE[0], tray_c[1] - TRAY_HALF_SIZE[1]),
        2 * TRAY_HALF_SIZE[0],
        2 * TRAY_HALF_SIZE[1],
        facecolor="#d7f3e3",
        edgecolor="#2e8b57",
        linewidth=2.0,
        zorder=1,
    )
    ax.add_patch(tray)
    ax.text(tray_c[0], tray_c[1] - TRAY_HALF_SIZE[1] - 0.08, "Tray", ha="center", va="top", fontsize=8, color="#2e8b57")

    # Cabinet roof & sliding drawer
    d = float(env.drawer_pos[env_idx])
    unlocked = bool(env._drawer_unlocked()[env_idx])
    drw_x = float(env.drawer_x[env_idx])
    drw_y0 = float(env.drawer_handle_y0[env_idx])
    drawer_front_y = drw_y0 - DRAWER_SLIDE_LEN * d
    # Exposed drawer interior tray
    tray_d = Rectangle(
        (drw_x - 0.22, drawer_front_y),
        0.44,
        0.38,
        facecolor="#e7dcc8",
        edgecolor="#8c6d46",
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(tray_d)
    # Cabinet cover (occludes interior above y = drw_y0 + 0.02)
    cab = Rectangle(
        (drw_x - 0.25, drw_y0 + 0.02),
        0.50,
        0.36,
        facecolor="#4a5568",
        edgecolor="#1a202c",
        linewidth=2.0,
        zorder=5,
    )
    ax.add_patch(cab)
    lock_color = "#38a169" if unlocked else "#e53e3e"
    ax.add_patch(Circle((drw_x + 0.17, drw_y0 + 0.30), 0.04, facecolor=lock_color, edgecolor="#1a202c", zorder=6))
    ax.text(drw_x - 0.03, drw_y0 + 0.30, "UNLOCKED" if unlocked else "LOCKED", ha="center", va="center", fontsize=7, color="white", zorder=6)

    # Drawer handle
    handle_xy = env._handle_pos()[env_idx]
    ax.plot([handle_xy[0] - 0.08, handle_xy[0] + 0.08], [handle_xy[1], handle_xy[1]], color="#2d3748", linewidth=4.0, zorder=6)

    # Hidden Switch B (only visible when drawer open enough)
    if d >= DRAWER_VISIBLE_THRESH:
        sw_b_xy = env._sw_b_pos()[env_idx]
        sw_b_on = env.sw_b[env_idx] > 0.5
        ax.add_patch(
            Circle(
                (sw_b_xy[0], sw_b_xy[1]),
                0.065,
                facecolor="#ecc94b" if sw_b_on else "#a0aec0",
                edgecolor="#2d3748",
                linewidth=1.5,
                zorder=4,
            )
        )
        ax.text(sw_b_xy[0], sw_b_xy[1], "B", ha="center", va="center", fontsize=7, fontweight="bold", zorder=4)

    # Switch A
    sw_a_xy = env.sw_a_pos[env_idx]
    sw_a_on = env.sw_a[env_idx] > 0.5
    ax.add_patch(
        Circle(
            (sw_a_xy[0], sw_a_xy[1]),
            0.08,
            facecolor="#38a169" if sw_a_on else "#cbd5e0",
            edgecolor="#2d3748",
            linewidth=1.8,
            zorder=3,
        )
    )
    ax.text(sw_a_xy[0], sw_a_xy[1], "SwA", ha="center", va="center", fontsize=7, fontweight="bold", zorder=4)

    # Button C (distractor)
    btn_xy = env.btn_c_pos[env_idx]
    btn_on = env.button_c[env_idx] > 0.5
    ax.add_patch(
        Circle(
            (btn_xy[0], btn_xy[1]),
            0.075,
            facecolor="#805ad5" if btn_on else "#e2e8f0",
            edgecolor="#2d3748",
            linewidth=1.5,
            zorder=3,
        )
    )
    ax.text(btn_xy[0], btn_xy[1], "Btn", ha="center", va="center", fontsize=7, zorder=4)

    # Slider (distractor)
    sx0 = float(env.slider_x_min[env_idx])
    sx1 = float(env.slider_x_max[env_idx])
    sy = float(env.slider_y[env_idx])
    ax.plot([sx0, sx1], [sy, sy], color="#a0aec0", linewidth=5.0, solid_capstyle="round", zorder=2)
    sl_xy = env._slider_pos_xy()[env_idx]
    ax.add_patch(Rectangle((sl_xy[0] - 0.045, sl_xy[1] - 0.055), 0.09, 0.11, facecolor="#4299e1", edgecolor="#1a365d", linewidth=1.5, zorder=3))
    ax.text(0.5 * (sx0 + sx1), sy - 0.12, "Slider", ha="center", va="top", fontsize=8, color="#2b6cb0")

    # Block (only if visible)
    if bool(env._block_visible()[env_idx]):
        bx, by = env.block_pos[env_idx]
        ax.add_patch(Rectangle((bx - 0.055, by - 0.055), 0.11, 0.11, facecolor="#ed8936", edgecolor="#7b341e", linewidth=1.8, zorder=7))

    # End-effector
    ex, ey = env.ee_pos[env_idx]
    g = float(env.grip[env_idx])
    h = int(env.holding[env_idx])
    ee_color = {0: "#2b6cb0", HOLD_HANDLE: "#8c6d46", HOLD_BLOCK: "#dd6b20", HOLD_SLIDER: "#3182ce"}[h]
    radius = 0.075 - 0.025 * g
    ax.add_patch(Circle((ex, ey), radius, facecolor="none", edgecolor=ee_color, linewidth=2.5, zorder=8))
    ax.plot(ex, ey, marker="o", markersize=4, color=ee_color, zorder=8)

    if title:
        ax.set_title(title, fontsize=9)


def save_workbench_overview(out_path: str | Path) -> Path:
    """Save a 2-panel diagram of the Mini-Workbench (locked initial vs open state)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1), dpi=150)
    env = MiniWorkbenchEnv(num_envs=1, task_name="unlock_open_pick_place", seed=0)
    draw_workbench_state(axes[0], env, 0, title="Initial: Locked Drawer (Block & SwB Hidden)")
    env.sw_a[0] = 1.0
    env.drawer_pos[0] = 0.95
    env.block_pos[0] = env._drawer_block_home()[0]
    draw_workbench_state(axes[1], env, 0, title="Unlocked & Open: SwB + Block Revealed")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
