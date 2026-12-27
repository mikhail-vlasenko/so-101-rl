"""Observation side of the transfer desk. Coordinates are hand-relative in 100 mm."""

from __future__ import annotations

from collections import deque

import numpy as np

from .camera import PALETTE, SCALE, SEGMENTER, centers, render
from .desk import Desk
from .pixels import patches

PATCHES = ("table_patch", "decoy", "brick_patch")  # order matches the palette
SLOTS = 4
MOTOR = 8


class Delay:
    """Replay previous measurements. The previous command always stays current."""

    def __init__(self, camera: np.ndarray, feedback: np.ndarray, ticks: int = 1):
        self.camera = camera
        self.feedback = feedback
        self.frames = deque(maxlen=ticks)

    def apply(self, obs: np.ndarray, proprio: np.ndarray) -> None:
        # Copy only the raw measurements before replacing any rows. The first
        # observation fills missing pre-episode history.
        current = (obs.copy(), proprio[:, :4].copy())
        if self.frames:
            image, position = self.frames[0]
            obs[self.camera] = image[self.camera]
            proprio[self.feedback, :4] = position[self.feedback]
        self.frames.append(current)


def motor(env: Desk, previous: np.ndarray) -> np.ndarray:
    hand, jaw = env.hand, env.jaw
    if env.width_grip:
        # A coarsened measurement, with no rounding of the command history.
        hand = np.round(hand / 4) * 4
        jaw = np.round(jaw * 20) / 20
    return np.column_stack((hand / SCALE, jaw, previous)).astype("f")


def locations(env: Desk, color: bool) -> np.ndarray:
    trays = env.trays
    if color:
        trays = trays[env.row[:, None], env.layout.red[:, None] ^ np.arange(2)]
    return (np.concatenate((env.obj, trays), 1) - env.hand[:, None, :2]) / SCALE


class Sensor:
    """Frame-only, or hold last observed position in desk coordinates.

    Memory uses only reported hand pose to compensate for camera motion.
    The third channel decays with observation age. A blank frame has no
    visible sites. The controller never gets the intervention schedule.
    """

    def __init__(
        self,
        view: str,
        color: bool,
        memory: str,
        n: int,
        optics: str = "clean",
        zoom: float | np.ndarray = 1.0,
    ):
        self.view = view
        self.optics = optics
        self.zoom = zoom
        self.color = color
        self.memory = memory
        if view in ("full", "wrist", "cropped"):
            self.lookup = np.load(SEGMENTER)
        self.last = np.zeros((n, SLOTS, 3), "f")

    def capture(self, env: Desk, wrist: bool) -> tuple[np.ndarray, np.ndarray]:
        rgb, masks = render(env, wrist, self.color, self.zoom)
        if self.optics == "offset":
            # Two horizontal pixels of misregistration with edge replication.
            rgb = np.concatenate((np.repeat(rgb[:, :, :1], 2, 2), rgb[:, :, :-2]), 2)
        elif self.optics == "warm":
            rgb = np.clip(rgb * np.array([1.16, 0.93, 0.76], "f"), 0, 255).astype(np.uint8)
        elif self.optics in PATCHES:
            # Occlude the same 4x4 patch regardless of its color.
            rgb[:, 4:8, 5:9] = PALETTE[PATCHES.index(self.optics)]
        elif self.optics != "clean":
            raise ValueError(self.optics)
        return rgb, masks

    def observe(
        self,
        env: Desk,
        rng: np.random.Generator,
        blank: np.ndarray | None = None,
        hide_trays: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.view == "pixels":
            rgb, masks = self.capture(env, True)
            # Both identical trays share a single auxiliary label. Never split
            # them using the hand's ground-truth X or the requested side.
            if not self.color:
                masks[masks == 5] = 3
            self.labels = patches(masks)
            if blank is not None:
                rgb[blank] = 0
            return patches(rgb)
        if self.view in ("full", "wrist", "cropped"):
            wrist = self.view != "full"
            rgb, _ = self.capture(env, wrist)
            slots = centers(rgb, env.hand, self.lookup, wrist, self.color, self.zoom)
            if self.view == "cropped":
                slots[:, :, :2] = locations(env, self.color) * slots[:, :, 2:]
        else:
            points = locations(env, self.color)
            visible = np.ones((*points.shape[:2], 1), dtype="f")
            if self.view == "noisy":
                points += rng.normal(0, 0.04, points.shape)
                visible *= rng.random(visible.shape) > 0.15
            elif self.view != "exact":
                raise ValueError(self.view)
            slots = np.concatenate((points * visible, visible), -1)
        if blank is not None:
            slots[blank] = 0
        if hide_trays is not None:
            slots[hide_trays, 2:] = 0
        if self.memory in ("map", "trays"):
            seen = slots[:, :, 2] > 0
            origin = env.hand[:, None, :2] / SCALE
            self.last[:, :, 2] *= 0.95
            self.last[seen] = slots[seen]
            self.last[:, :, :2] += origin * seen[:, :, None]
            start = 2 if self.memory == "trays" else 0
            slots[:, start:, :2] = (self.last[:, start:, :2] - origin) * (
                self.last[:, start:, 2:] > 0
            )
            slots[:, start:, 2] = self.last[:, start:, 2]
        return slots
