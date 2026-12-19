---
name: scene-edit
description: Edit MuJoCo scene XML files with visual verification
---

When making changes to MuJoCo scene XML files (`so101/*.xml`):

1. **Make the scene changes** in the XML file(s).

2. **Reuse `scripts/screenshot_scene.py`** when it fits. For a one-off view,
   write a temporary script under `outputs/` and leave the tracked helper intact.
   The script should:
   - Load the modified scene and call `mj_forward`
   - Use `mujoco.Renderer` + `PIL.Image` to save screenshots to `screenshots/`
   - Configure `MjvCamera` (lookat, distance, azimuth, elevation) so the region of interest is clearly visible
   - Produce at most 2 screenshots (e.g. a close-up and an angled view)

3. **Run the chosen script** from the project root and **read the output images** to verify the result.

4. **Iterate** — if the scene doesn't look right, adjust the XML and re-run until the desired outcome is reached.
