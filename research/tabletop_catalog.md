# Six desk objects for the SO-101

The [scene builder](../src/sim/scene.py) keeps the original layered sponge
and adds five [desk objects](../src/workbench/world.py). These dimensions
and masses are nominal targets for finding off-the-shelf samples. We have
not measured the particular objects or calibrated their friction.

| Spoken noun | Everyday equivalent | Length × jaw width × height (mm) | Mass (g) | Appearance | Mask |
|---|---|---:|---:|---|---:|
| sponge | Dish sponge with scouring pad | 60 × 40 × 25 | 8 | Yellow foam, dark green top | 0 |
| brick | Smooth toy building brick | 52 × 32 × 28 | 18 | Red | 1 |
| USB charger | Two-blade wall adapter | 52 × 32 × 30 | 34 | Blue | 6 |
| eraser | Wedge eraser, sleeve removed | 52 × 34→18 × 22 | 16 | Pink | 7 |
| ink pad | Closed hexagonal stamp pad | 42 × 36.4 × 22 | 19 | Lime | 8 |
| cardboard carton | Empty servo box | 58 × 36 × 28 | 12 | Violet | 9 |

The charger has a 36 mm housing with a faceted 5 mm corner radius and two
separate 16 × 2 × 6.4 mm blades. The blades can catch on obstacles. The
housing has lower sliding friction than the brick. The eraser is 26 mm
wide at its center. The ink pad offers three pairs of opposite side faces.
Both prisms rest on inset 1 mm box soles to keep the tray contact stable.
The jaws, trays, moving drawer and switch retain masks 2–5. Masks include
all visible parts of each object. The new charger, ink pad and carton
occupy the former block, deck and staples slots, so older tabletop policy
outputs have different meanings. The two-object recipes keep the sponge
and brick.

## Grip and clearance

The [gripper actuator](../so101/so101.xml) is limited to ±1.47 N·m.
At a 77 mm perpendicular moment arm that gives about 19 N at the tip.
The effective lever changes with opening. This limit gives no safe pinch
force for an empty carton. Foam and rubber can also deform on hardware.

Only the carton deforms in simulation. Two rigid half boxes slide together
along local Y. One passive slide adds one degree of freedom and a plastic
spring state. The 3,000 N/m spring yields after 1 mm of elastic travel
(about 3 N of spring force). A 7 mm soft stop, damping and internal
armature stabilize the slide at 150 Hz. A pickup narrowed the carton
from 36 to 33.20 mm. On release it returned to 34.18 mm and retained the
dent until reset. A full close briefly compressed it 8.23 mm, settling at
7.09 mm. This proxy omits buckling in other directions and tears. The
task has no explicit damage penalty. Hardware pinch limits require
measurements on real packaging.

Ten [layouts](../src/workbench/layouts.py) keep the near/far sponge
comparison and rotate two or three of the other five objects through the
remaining slots. All six free joints exist in every world. Idle objects rest
separately off the desk. Camera placement and visibility use only active
objects. The initial request and any later switch must refer to an available
item or fixture. Evaluation repeats identical starts and excludes missing
requests from both per-tick and per-episode statistics. Joint success across
goals means every available request on that desk succeeded.

On 2027-01-01 the [CPU replay](../tests/env/test_tabletop_paths.py) passed
40 endpoint resets, 34 taps, 68 deliveries including a one-second hold and
40 fixture operations. The first shaped models failed the quiet-release
check on 19 of 68 deliveries. The inset soles and carton contact tuning
cleared all 68. With the drawer within 1 mm of full travel, minimum
sampled distances to the drawer or cabinet were 4.51 mm for the camera
envelope, 7.21 mm for the lens and 27.14 mm for the bracket. These paths
start at a common arm pose. They do not establish clearance for arbitrary
policies or hardware.

## Physics and perception checks

[Grasp and stack tests](../tests/env/test_tabletop_catalog.py) used MuJoCo
4.2.0 and MuJoCo Warp 4.2.0 on CPU with native CCD disabled. GPU throughput
is unmeasured. All six grasps remained opposed for another 150 steps under
gravity. The dominant loaded faces agreed at transfer and after one
second. Box jaw loads differed by less than 0.001 N. For convex meshes
the largest difference occurred on the eraser, 0.808 N (8.85%) initially
and 0.295 N (3.38%) after one second. The tests allow 10% and 5% for mesh
contacts at those steps and 0.5% for boxes, with 0.01 N absolute tolerance.
LoadedBank filled 32 starts per object, including slide and dent state for
the carton. The drop protocol remains specific to the two-object study.

Two centered stacks started at contact and settled for 300 steps with
48 contacts, 768 constraint rows and 10 solver iterations. No overflow
bits fired. In the final second the maximum absolute shift along any axis
was 0.653 mm for sponge → brick → eraser and 0.439 mm for carton → charger
→ ink pad. Peak absolute linear velocity components stayed below 0.002 mm/s.
This checks static support after settling, without drops or lateral disturbances.

The [visual review](../tests/env/review_tabletop.py) renders all layouts,
the six grasps, both settled stacks and two native wrist contact sheets.
At the selected approaches the targets occupied 27–51 pixels at 32² and
110–206 at 64² without edge clipping. The closest two median object colors
were 143 units apart in 8-bit RGB at 32². The smallest gap to a visible
fixture part was 66 units between the sponge and a shaded gray tray wall.
This is a fixed-light check. Actual camera exposure and carton artwork
remain untested.

The pinned BGE-small encoder gave a maximum pairwise noun cosine of
0.705 (eraser and ink pad). For each of touch, hold, left
and right, a nearest-centroid check used the ten training wordings per
object. All 48 held-out wordings selected the correct noun, with a minimum
cosine margin of 0.105. This tests wording separation within a command.

## Reproduce

Use the wrist environment with Pillow, SciPy, a MuJoCo OpenGL backend
and the pinned encoder or populated embedding cache.

```bash
python -m pytest -q tests/env/test_tabletop_paths.py tests/env/test_tabletop_catalog.py
python -m pytest -qs tests/env/review_tabletop.py
```

Open `outputs/tabletop/catalog/index.html` offline. The PNG files beside it
include the full arm, jaw close-ups and native wrist frames. The default
policy averages 64² frames to 32². For native 32² resets use
`lift.size=32 lift.input_mode=native lift.workspace.min_pixels=4` to match
the 16-pixel area threshold at 64². Across 128 sampled arms per layout,
41–66 passed the visibility test at 64² and 42–67 at native 32².
