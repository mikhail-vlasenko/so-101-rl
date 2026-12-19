"""Wrist-only checkerboard material shared by Warp and the offline renderer."""
import mujoco


def wrist_scene(w):
    spec = mujoco.MjSpec.from_file("so101/scene_lift.xml")
    if "checker" in w and w.checker.enabled:
        grid = w.checker
        if not (0 < grid.square_m and 0 <= grid.dark < grid.light <= 1):
            raise ValueError("Invalid wrist checkerboard pitch or brightness")
        tex = spec.texture("groundplane")
        tex.rgb1 = [grid.dark]*3
        tex.rgb2 = [grid.light]*3
        tex.mark = mujoco.mjtMark.mjMARK_NONE
        mat = spec.material("groundplane")
        mat.reflectance = 0.
        # Two cells per texture period, infinite plane UVs in half meters.
        mat.texrepeat = [1/grid.square_m]*2
    return spec
