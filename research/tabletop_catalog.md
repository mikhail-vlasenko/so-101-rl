# Six desk objects for the SO-101

The first four entries keep their existing dimensions and masses. The last
two use rounded retail specifications. These are **simulation targets** for
shopping and bench comparison. No sample was weighed or crushed in this study.

| Spoken noun | Off-the-shelf equivalent | Length × jaw width × height (mm) | Mass (g) | Appearance | Mask |
|---|---|---:|---:|---|---:|
| sponge | Dry dish sponge with scouring pad | 60 × 40 × 25 | 8 | Yellow foam, dark green top | 0 |
| brick | Smooth toy building brick | 52 × 32 × 28 | 18 | Red | 1 |
| block | Painted wooden building cube | 36 × 36 × 36 | 25 | Blue | 6 |
| eraser | Rectangular school eraser, sleeve removed | 48 × 24 × 20 | 14 | Pink | 7 |
| deck of cards | [Mini deck in a tuck case](https://mymissionties.com/product/mini-playing-cards/) | 44.5 × 32 × 19 | 20 | Lime | 8 |
| box of staples | [MAX No. 11-1M refill carton](https://www.alotmall.com/products/max-staples-no-10-1m-no-11-1m-1000-pcs) | 61 × 28 × 14 | 25 | Violet | 9 |

The mini deck listing gives 1.75 × 1.25 × 0.75 inches and 0.71 oz. Use
the larger No. 11 carton from the paired staple listing. Both packs are
full and closed. Real packaging colors and printing vary. The
[scene](../src/sim/scene.py) retains the original sponge layers and
collision box, with mass deliberately above the roughly 1 g dry foam
estimate in [the XML](../so101/scene_lift.xml). The other five bodies
each use [one opaque box](../src/workbench/world.py) for both contact
and rendering. The jaws, trays, moving drawer and switch retain masks 2–5.

## Grip and clearance

The [gripper actuator](../so101/so101.xml) is limited to ±1.47 N·m.
At a 77 mm perpendicular moment arm that gives about 19 N at the tip.
The effective lever changes with opening. The simulated holds below loaded
each jaw by about 8–13 N. Neither the torque ceiling nor those loads
establish a safe squeeze for a carton. A partly empty sleeve can buckle,
a flap can open and loose contents can shift. Foam and rubber deform too.
The rigid model cannot predict any of these failures.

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
40 fixture operations. The far slot on the drawer side moved 8 mm toward
the center to clear the lens. A minimum 12 mm site height kept the moving
jaw off the desk on shallow cartons. With the drawer within 1 mm of full
travel, the minimum sampled MuJoCo geom distances to the drawer or cabinet
were 3.38 mm for the camera envelope, 6.65 mm for the lens and 25.91 mm
for the bracket. These fitted-drive paths start at a common arm pose.
They do not establish clearance for arbitrary policies or hardware.

## Physics and perception checks

[Grasp and stack tests](../tests/env/test_tabletop_catalog.py) used MuJoCo
4.2.0 and MuJoCo Warp 4.2.0 on CPU with native CCD disabled. All six
pickups had matching opposed loads on the same lifted state, within 0.001 N
per jaw. Warp retained each load for a further 150 steps. LoadedBank filled
32 starts per object using opposed contact checks. The drop training
protocol remains specific to the two-object interactions study.

Two centered stacks started at contact and settled for 300 steps with
48 contacts, 768 constraint rows and 10 solver iterations. No overflow
bits fired. In the final second the maximum shift from the initial position
was 0.63 mm or less for sponge → brick → eraser and 0.47 mm or less for
block → cards → staples. Peak absolute linear velocity components stayed
below 0.001 mm/s. This checks static support after settling, without drops
or lateral disturbances.

The [visual review](../tests/env/review_tabletop.py) renders all layouts,
the six grasps, both settled stacks and two native wrist contact sheets.
At the selected approaches the targets occupied 25–51 pixels at 32² and
102–206 at 64² without edge clipping. The closest two median object colors
were 138 units apart in 8-bit RGB at 32². The smallest gap to a visible
fixture part was 66 units between the sponge and a shaded gray tray wall.
This is a fixed-light check. Actual camera exposure and carton artwork
remain untested.

The pinned BGE-small encoder gave a maximum pairwise noun cosine of
0.697 (deck of cards and box of staples). For each of touch, hold, left
and right, a nearest-centroid check used the ten training wordings per
object. All 48 held-out wordings selected the correct noun, with a minimum
cosine margin of 0.073. This tests wording separation within a command.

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
41–66 passed the visibility test at 64² and 43–66 at native 32². Keeping
the 16-pixel threshold at native 32² left two layouts with no qualifying
starts in this sample.
