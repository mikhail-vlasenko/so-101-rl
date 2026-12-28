"""Continuous setpoint desk with one or two contact opportunities per trial.

The hand can reach anywhere in the plane in one move. A positive jaw command
closes at the endpoint, a negative one touches, presses or releases. A press
opens both transparent compartments. A miss, wrong contact or premature
release ends the trial. This makes the second observation deterministic given
first success. Only successful trajectories can earn the second reward.

The controller sees a set of landmarks, their positions, the lid and whether
the fingers are carrying something. Scoring and stage count stay private.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from mini_workbench.language_goals import ATOMIC, COLORS, COVERED, GOALS, MARKS, SHAPES

N_ITEMS = 4
TRAY = N_ITEMS
LATCH = TRAY + len(MARKS)
N_SITES = LATCH + 1
MARK_START = len(COLORS) + len(SHAPES)
FEATURES = MARK_START + len(MARKS) + 2  # latch and case membership
RADIUS = 0.15
SITES = torch.tensor([(x, y) for x in (-0.7, 0.0, 0.7) for y in (-0.7, 0.0, 0.7)])
# Table gathers keep Python objects out of the inner loop. Unused attributes
# are replaced with random ones below.
SPEC = torch.tensor(
    [
        (
            g.color,
            g.shape,
            g.mark,
            g.verb in COVERED,
            g.verb == "open",
            g.verb == "drop",
            g.verb == "place",
            g.verb in ("pick", "place"),
            g.verb == "retrieve",
            g.verb not in ATOMIC,
        )
        for g in GOALS
    ]
)


@dataclass
class Scene:
    features: Tensor
    xy: Tensor
    closed: Tensor
    holding: Tensor

    def select(self, rows: Tensor) -> "Scene":
        return Scene(self.features[rows], self.xy[rows], self.closed[rows], self.holding[rows])


@dataclass
class Desk:
    scene: Scene
    first: Tensor
    second: Tensor
    two_moves: Tensor

    def advance(self, rows: Tensor) -> Scene:
        """Called only for successful two-move rows. Use the contacted site."""
        scene = self.scene.select(rows)
        xy = self.first[rows, :2]
        hit = near(scene.xy, xy[:, None])
        pressed = (hit & scene.features[:, :, -2].bool()).any(1)
        scene.closed = scene.closed & ~pressed
        scene.holding = ~pressed
        scene.features[hit & scene.holding[:, None]] = 0
        return scene


def _pair(values: Tensor, classes: int, pattern: list[int]) -> Tensor:
    first = torch.where(values < 0, torch.randint(classes, values.shape), values)
    other = (first + torch.randint(1, classes, values.shape)) % classes
    return one_hot(torch.stack((first, other), 1)[:, pattern], classes)


def reset(ids: Tensor) -> Desk:
    """Sample crossed color/shape distractors and scatter onto jittered sites."""
    n = len(ids)
    color, shape, mark, covered, opening, drop, place, pick, retrieve, two = SPEC[ids].T
    covered, opening, drop, place = covered.bool(), opening.bool(), drop.bool(), place.bool()
    # Two items share a transparent cover. On uncovered tasks the target
    # can also be inside an already open case.
    closed = covered | opening | (torch.rand(n) < 0.5)
    order = torch.rand(n, N_ITEMS)
    order[:, 0] = torch.where(
        covered, -1.0, torch.where(closed & ~opening & ~drop, 2.0, order[:, 0])
    )
    inside = order.argsort().argsort() < 2
    features = torch.zeros(n, N_SITES, FEATURES)
    features[:, :N_ITEMS, :MARK_START] = torch.cat(
        (
            _pair(color, len(COLORS), [0, 1, 0, 1]),
            _pair(shape, len(SHAPES), [0, 0, 1, 1]),
        ),
        -1,
    )
    features[:, :N_ITEMS, -1] = inside
    features[:, TRAY:LATCH, MARK_START:-2] = torch.eye(len(MARKS))
    features[:, LATCH, -2] = 1
    features[drop, 0] = 0  # already in hand
    indices = torch.rand(n, len(SITES)).argsort()[:, :N_SITES]
    xy = SITES[indices] + torch.empty(n, N_SITES, 2).uniform_(-0.13, 0.13)
    item_xy = xy[:, 0]
    tray_xy = xy[torch.arange(n), TRAY + mark.clamp_min(0)]
    first_xy = torch.where(
        (covered | opening)[:, None], xy[:, LATCH], torch.where(drop[:, None], tray_xy, item_xy)
    )
    second_xy = torch.where(place[:, None], tray_xy, item_xy)
    first = torch.cat((first_xy, (2 * pick - 1)[:, None]), 1)
    second = torch.cat((second_xy, (2 * retrieve - 1)[:, None]), 1)
    batch = torch.arange(n)[:, None]
    perm = torch.rand(n, N_SITES).argsort()
    scene = Scene(features[batch, perm], xy[batch, perm], closed, drop)
    return Desk(scene, first, second, two.bool())


def near(action: Tensor, xy: Tensor) -> Tensor:
    return (action[..., :2] - xy).square().sum(-1) <= RADIUS**2


def contact(action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
    """Strict contact success and shaped reward for the attempted move."""
    hit = near(action, goal[..., :2]) & (action[..., 2] * goal[..., 2] > 0)
    distance = (action[..., :2] - goal[..., :2]).square().sum(-1)
    jaw = (action[..., 2] - goal[..., 2]).square()
    return hit, hit.float() * 0.25 - distance - 0.2 * jaw
