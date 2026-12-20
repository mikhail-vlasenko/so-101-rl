"""Multi-object CPU workbench. The Warp recipe=sort reuses its goals and trays.

Run `python -m src.workbench` to write a self-contained HTML scene browser.
The default gallery covers seeds 24–39. Select a layout with e.g.
`python -m src.workbench --layout search --seed 100 --count 8`.
The gallery compares alternative goals at reset, without a controller.

For simulations, pass the same composed settings to world and monitor::

    import mujoco
    from src.workbench import Monitor, generate, settings

    cfg = settings()
    world = generate(2, cfg, layout="search")
    monitor = Monitor(world, world.goals[0], cfg)
    mujoco.mj_step(world.model, world.data)
    result = monitor.step()

Use a fresh world and monitor per episode. Only goal.encode() belongs in
the actor observation. Sources, geometry, event names and rewards are private.
"""
from .world import Goal, World, generate, settings
from .scoring import Monitor, Result
