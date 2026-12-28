"""Curated registry of every script the panel can launch.

This is deliberately an explicit, hand-maintained list — no argparse
introspection, no dynamic discovery. Each `ScriptSpec` names the module, the
panel page it appears on, the arguments its form exposes, the hardware it
claims, and whether it can stream its sim view. `validate_registry()` runs at
panel startup (and in tests) so an inconsistent spec fails loud before anyone
clicks a button.

Form semantics: an empty form value omits the argument entirely, so the
script's own default remains the single source of truth. `ArgSpec.default`
is a placeholder shown in the UI, never injected into the command.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from real.diagnostics.trial_config import PROFILES, load_trials, pose_names

PANEL_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = Path(os.environ["SO101_PANEL_PROJECT"]) if "SO101_PANEL_PROJECT" in os.environ else PANEL_ROOT
RECIPES = {
    "staged": "Staged lift · GRU",
    "staged_drive": "Staged GRU · Motor and payload DR",
    "direction": "Workbench · hold, left or right",
    "selection": "Workbench · choose the object",
    "interactions": "Workbench · drawer, switch and sorting",
    "interactions_dense": "Workbench · dense instructions",
    "chains_sparse": "Workbench · sparse chains",
    "tabletop": "Workbench · four objects and touch",
    "combined": "Workbench · object and side",
    "composition": "Workbench · unseen brick right",
    "sort": "Workbench sort · GRU",
    "sort_curriculum": "Workbench sort · fixed to shuffled trays",
    "sponge_machine": "Sponge machine · GRU",
    "drawer": "Drawer retrieval · GRU",
    "curious": "Drawer retrieval · Sensor-only GRU",
}
PAGES = ("policies", "sim", "real", "camera", "sysid")
ARG_KINDS = ("str", "int", "float", "flag", "choice")

FLAG_TRUE = ("1", "true", "on", "yes")
FLAG_FALSE = ("", "0", "false", "off", "no")


class Resource(Enum):
    SERIAL = "serial"
    CAMERA = "camera"


@dataclass(frozen=True)
class ArgSpec:
    # CLI flag or positional Hydra override.
    name: str
    kind: str
    label: str
    default: str = ""           # UI placeholder only
    choices: tuple[str, ...] = ()

    @property
    def field_name(self) -> str:
        return self.name.removeprefix("--")


@dataclass(frozen=True)
class ScriptSpec:
    id: str
    title: str
    page: str
    module: str
    description: str
    args: tuple[ArgSpec, ...] = ()
    resources: tuple[Resource, ...] = ()
    supports_stream: bool = False
    native_gui: bool = False

    def resources_for(self, values: dict[str, str]) -> tuple[Resource, ...]:
        if self.id == "wrist_rollout" and values.get("live", "").strip().lower() not in FLAG_TRUE:
            return ()
        return self.resources


MACHINE_STAGE = ArgSpec("lift.machine.stage", "choice", "Machine stage",
                        choices=("deposit", "deliver", "transfer", "rule", "delay"))
_RANDOMIZATION = (
    ArgSpec("lift.latency.enabled", "choice", "Simulate sensor delays", choices=("true", "false")),
    ArgSpec("lift.dr.scale", "float", "Sensor randomization scale"),
    ArgSpec("lift.dynamics.scale", "float", "Dynamics scale"),
)
SCRIPTS: tuple[ScriptSpec, ...] = (
    ScriptSpec(
        id="train", title="Train lift policy", page="policies",
        module="src.train",
        description="TorchRL PPO on CUDA. Requires the MuJoCo Warp overlay and a new directory.",
        args=(
            ArgSpec("--run", "str", "New run directory"),
            ArgSpec("recipe", "choice", "Training recipe", choices=tuple(RECIPES)),
            ArgSpec("lift.seconds", "int", "Training time (seconds)"),
            ArgSpec("lift.total_steps", "int", "Active steps instead of time"),
            ArgSpec("lift.curriculum.enabled", "choice", "Gradual curriculum", choices=("true", "false")),
            ArgSpec("lift.curriculum.threshold", "float", "Required lift rate (0–1)"),
            ArgSpec("lift.curriculum.ramp_updates", "int", "Updates to reach full shaping and DR"),
            ArgSpec("lift.seed", "int", "Training seed"),
            ArgSpec("lift.ppo.lr", "float", "Learning rate"),
            ArgSpec("lift.ppo.final_lr", "float", "Final learning rate"),
            *_RANDOMIZATION,
            MACHINE_STAGE,
            ArgSpec("lift.bank_size", "int", "Arm pose bank size"),
            ArgSpec("lift.ppo.gamma", "float", "Discount factor"),
            ArgSpec("lift.reward.reach", "float", "Reach"),
            ArgSpec("lift.reward.grip", "float", "Grip"),
            ArgSpec("lift.reward.lift", "float", "Lift"),
            ArgSpec("lift.reward.success", "float", "Success"),
            ArgSpec("lift.reward.effort", "float", "Effort"),
            ArgSpec("lift.reward.table", "float", "Table contact"),
            ArgSpec("lift.reward.table_per_n", "float", "Table force per newton"),
            ArgSpec("lift.reward.slide_per_m", "float", "Slide per metre"),
            ArgSpec("lift.reward.narrow", "float", "Narrow side"),
        ),
    ),
    ScriptSpec(
        id="eval", title="Evaluate lift policy", page="policies",
        module="src.eval",
        description="Test held-out lifts and visual feedback. Requires the MuJoCo Warp overlay.",
        args=(
            ArgSpec("--run", "str", "Run directory"),
            ArgSpec("--checkpoint", "str", "Checkpoint filename"),
            ArgSpec("--lift", "choice", "Full lift episode (optional)", choices=("policy", "recovery")),
            ArgSpec("--nominal", "flag", "Nominal workspace"),
            ArgSpec("lift.eval_seed", "int", "Evaluation seed"),
            *_RANDOMIZATION,
            MACHINE_STAGE,
        ),
    ),
    ScriptSpec(
        id="video", title="Render trials", page="policies",
        module="src.video",
        description="Export paired evaluation video offline with MuJoCo and ffmpeg.",
        args=(ArgSpec("--folder", "str", "Evaluation output directory"),),
    ),
    ScriptSpec(
        id="scripted_lift", title="Scripted lift probe", page="sim",
        module="scripts.scripted_lift",
        description="Check the scene physics with a scripted grasp and lift.",
        args=(
            ArgSpec("--n", "int", "Episodes", default="5"),
            ArgSpec("--render", "flag", "Native render window"),
        ),
    ),
    # ---- Real arm ----
    ScriptSpec(
        id="wrist_rollout", title="Frozen wrist policy", page="real",
        module="real.rollout.wrist_rollout",
        description="Offline by default. Leave the trace blank for synthetic inputs. "
                    "For live motion stop preview, support the unpowered arm and clear the workspace. "
                    "Stop requests a hold. Torque stays on.",
        args=(
            ArgSpec("--run", "str", "Saved run directory"),
            ArgSpec("--checkpoint", "str", "Checkpoint", "final.pt"),
            ArgSpec("--dry-run", "str", "Offline trace (.npz)"),
            ArgSpec("--prompt", "str", "Initial prompt for a goal policy"),
            ArgSpec("--ticks", "int", "Shorten to ticks"),
            ArgSpec("--allow-drive-mismatch", "flag", "Inspect another drive offline"),
            ArgSpec("--camera", "int", "Wrist camera index"),
            ArgSpec("--capture-delay-ms", "float", "Measured capture delay (ms)"),
            ArgSpec("--port", "str", "Serial port", "/dev/ttyACM0"),
            ArgSpec("--park", "flag", "Fold after normal completion"),
            ArgSpec("--live", "flag", "Live · enable torque after checks"),
        ),
        resources=(Resource.SERIAL, Resource.CAMERA),
    ),
    ScriptSpec(
        id="read_qpos", title="Read joint positions", page="real",
        module="real.diagnostics.read_qpos",
        description="Read encoders, joint angles and gripper position. Leaves torque unchanged.",
        args=(ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),),
        resources=(Resource.SERIAL,),
    ),
    ScriptSpec(
        id="release_torque", title="Release torque", page="real",
        module="real.diagnostics.release_torque",
        description="Support the arm first. All joints will go limp without parking.",
        args=(
            ArgSpec("--execute", "flag", "Arm supported. Release all six joints."),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
        ),
        resources=(Resource.SERIAL,),
    ),
    ScriptSpec(
        id="digital_twin", title="Digital twin", page="real",
        module="real.twin.digital_twin",
        description="MuJoCo viewer + Tk panel mirroring the real arm's encoders "
                    "(native windows on the host). Releases torque on startup.",
        args=(
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
            ArgSpec("--allow-missing", "flag", "Boot even if some servos don't ping"),
        ),
        resources=(Resource.SERIAL,),
        native_gui=True,
    ),
    ScriptSpec(
        id="shake_probe", title="Shake probe", page="real",
        module="scripts.shake_probe",
        description="Record a single joint or coordinated pan, lift and elbow. Trial returns to the starting target. "
                    "Check clearance before Execute. Torque remains on after the probe.",
        args=(
            ArgSpec("--execute", "flag", "Execute on real servos (default dry run)"),
            ArgSpec("--tuning", "choice", "Trial servo settings", default="project",
                    choices=("project", "lerobot")),
            ArgSpec("--pose", "choice", "Trial posture", default="current",
                    choices=pose_names(load_trials(REPO_ROOT))),
            ArgSpec("--profile", "choice", "Trial profile", default="triangle",
                    choices=PROFILES),
            ArgSpec("--write-hz", "float", "Write rate (Hz)"),
            ArgSpec("--joint", "choice", "Joint", default="shoulder_pan",
                    choices=("shoulder_pan", "shoulder_lift", "elbow_flex",
                             "wrist_flex", "wrist_roll", "gripper", "coordinated")),
            ArgSpec("--mode", "choice", "Mode", default="hold",
                    choices=("hold", "sweep", "trial")),
            ArgSpec("--watch-joint", "choice", "Record this joint instead (sweep or trial)",
                    choices=("shoulder_pan", "shoulder_lift", "elbow_flex",
                             "wrist_flex", "wrist_roll", "gripper")),
            ArgSpec("--duration", "float", "Hold or sweep length (s)", default="10"),
            ArgSpec("--kp", "int", "Probed-servo Kp override"),
            ArgSpec("--pan-kp", "int", "Pan gain for LeRobot elbow, lift or coordinated trials"),
            ArgSpec("--deadzone", "int", "Probed-servo deadzone override"),
            ArgSpec("--speed", "int", "Servo speed argument"),
            ArgSpec("--accel", "int", "Servo accel argument"),
            ArgSpec("--sweep-range", "int", "Sweep amplitude (raw units)", default="150"),
            ArgSpec("--sweep-raw-per-s", "float", "Sweep velocity (raw/s)", default="100"),
            ArgSpec("--dwell-s", "float", "Dwell at sweep extremes (s)", default="2"),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
        ),
        resources=(Resource.SERIAL,),
    ),
    ScriptSpec(
        id="read_kp", title="Read servo gains", page="real",
        module="real.diagnostics.read_kp",
        description="Read gains, torque, supply and temperatures without changing torque.",
        args=(ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),),
        resources=(Resource.SERIAL,),
    ),
    # ---- Camera (interactive cv2 tools stay native windows) ----
    ScriptSpec(
        id="calibrate_camera", title="Calibrate intrinsics", page="camera",
        module="real.calib.calibrate_camera",
        description="Checkerboard intrinsic calibration (native cv2 window).",
        args=(
            ArgSpec("--camera", "choice", "C922 unit (per-lens intrinsics)",
                    default="main", choices=("main", "aux")),
        ),
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    ScriptSpec(
        id="object_obs", title="Live dense object source", page="camera",
        module="real.rollout.object_obs",
        description="Non-arm Stage 5 smoke test: validate the stereo rig, "
                    "track the still sponge and publish live BPS telemetry.",
        args=(
            ArgSpec("--seconds", "float", "Sample time after warmup", default="5"),
            ArgSpec("--prompt", "str", "SAM3 object prompt", default="sponge"),
            ArgSpec("--sam2-model", "choice", "SAM2 tracker size", default="tiny",
                    choices=("tiny", "base+")),
        ),
        resources=(Resource.CAMERA,),
    ),
    ScriptSpec(
        id="sam_track", title="SAM stereo tracking", page="camera",
        module="real.tracking.sam_track",
        description="Text-prompt SAM3 once per view, track with real-time SAM2, "
                    "triangulate the mask centroids and compare against the sponge "
                    "tag's triangulated center (estimator characterization).",
        args=(
            ArgSpec("--prompt", "str", "SAM3 text prompt", default="sponge"),
            ArgSpec("--model", "choice", "SAM2 tracker size", default="tiny",
                    choices=("tiny", "base+")),
            ArgSpec("--frames", "int", "Frames to accumulate", default="300"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
            ArgSpec("--gui", "flag", "Live overlay window (native cv2)"),
            ArgSpec("--save-frames", "str", "Directory for annotated frame pair"),
        ),
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    ScriptSpec(
        id="align_stereo_rig", title="Align stereo camera mount", page="camera",
        module="real.calib.align_stereo_rig",
        description="Measure baseline/orientation and configured-workspace margins "
                    "from the table tag; optional native viewer guides mechanical "
                    "alignment before checkerboard stereo calibration.",
        args=(
            ArgSpec("--frames", "int", "Capture loops (0 with viewer runs until q)"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
            ArgSpec("--gui", "flag", "Live alignment overlay (native cv2)"),
            ArgSpec("--save-frames", "str", "Directory for final annotated frame pair"),
            ArgSpec("--stereo-calibration", "str",
                    "Also validate rectified coverage against this YAML"),
            ArgSpec("--record-stereo-anchor-reference", "flag",
                    "Save current tag-derived placement as calibrated reference"),
        ),
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    ScriptSpec(
        id="calibrate_stereo", title="Calibrate stereo placement", page="camera",
        module="real.calib.calibrate_stereo",
        description="Snapshot the independently mounted cameras' relative pose from "
                    "one stationary checkerboard and save gated rectification data.",
        args=(
            ArgSpec("--frames", "int", "Stationary checkerboard frames to average", default="60"),
            ArgSpec("--output", "str", "Stereo calibration YAML"),
            ArgSpec("--save-frames", "str", "Directory for final corner overlays"),
            ArgSpec("--complete-setup", "flag",
                    "Interactive remount workflow through sim XML update"),
            ArgSpec("--family", "choice", "Table marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
            ArgSpec("--mount-frames", "int", "Anchored frames per sim mount",
                    default="100"),
        ),
        resources=(Resource.CAMERA,),
    ),
    ScriptSpec(
        id="stereo_check", title="Stereo triangulation check", page="camera",
        module="real.tracking.stereo_check",
        description="Triangulate the sponge tag from both table-anchored cameras "
                    "and report metric accuracy (recovered tag edge vs printed size) "
                    "and cross-view ray consistency.",
        args=(
            ArgSpec("--frames", "int", "Frames to accumulate", default="100"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
            ArgSpec("--save-frames", "str", "Directory for annotated frame pair"),
        ),
        resources=(Resource.CAMERA,),
    ),
    ScriptSpec(
        id="tag_body_calib", title="Sponge tag placement calib", page="camera",
        module="real.tracking.tag_body_calib",
        description="Auto-capture settled stereo views, then jointly solve each "
                    "sponge tag's face placement from both cameras. Opens an "
                    "annotated view showing angle/stationarity/capture state; "
                    "partial sessions save and resume automatically. Validation "
                    "uses a separate cache and never changes the solved transforms.",
        args=(
            ArgSpec("--placements", "int", "Settled positions", default="30"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
            ArgSpec("--from-cache", "flag", "Re-solve cached placements"),
            ArgSpec("--validate", "flag", "Capture held-out validation set"),
            ArgSpec("--new-session", "flag", "Archive cache and start over"),
        ),
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    ScriptSpec(
        id="record_shapes", title="Record shape dataset", page="camera",
        module="real.tracking.record_shapes",
        description="Record dual-camera frames + tag GT + static labels into "
                    "datasets/sponge_<stamp>/ for offline stereo evaluation "
                    "(SAM masks are cached on demand). Opens the shared "
                    "annotated stereo status viewer by default.",
        args=(
            ArgSpec("--minutes", "float", "Recording length (minutes)", default="10"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
            ArgSpec("--out", "str", "Dataset directory (default: datasets/sponge_<stamp>)"),
            ArgSpec("--no-gui", "flag", "Disable annotated stereo preview"),
        ),
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    ScriptSpec(
        id="eval_dense_stereo", title="Evaluate dense stereo", page="camera",
        module="real.tracking.eval_dense_stereo",
        description="Prepare the calibration-specific tagged dataset cache, tune "
                    "StereoSGBM on development placements, and evaluate the frozen "
                    "matcher on held-out tag-inpainted frames.",
        args=(
            ArgSpec("--dataset", "str", "Tagged sponge dataset directory"),
            ArgSpec("--calibration", "str", "Accepted stereo calibration YAML"),
            ArgSpec("--prompt", "str", "SAM object prompt", default="sponge"),
            ArgSpec("--sam2-model", "choice", "SAM2 tracker size", default="tiny",
                    choices=("tiny", "base+")),
            ArgSpec("--prepare-only", "flag", "Only build rectified caches"),
            ArgSpec("--analyze-only", "flag", "Only validate placement and split"),
            ArgSpec("--max-frames", "int", "Smoke-test preprocessing frame cap"),
        ),
    ),
    ScriptSpec(
        id="view_dense_stereo", title="View dense stereo", page="camera",
        module="real.tracking.view_dense_stereo",
        description="Inspect the frozen StereoSGBM disparity, confidence and "
                    "filtered cloud against tag-derived GT on synchronized "
                    "offline dataset frames.",
        args=(
            ArgSpec("--dataset", "str", "Prepared tagged sponge dataset directory"),
            ArgSpec("--calibration", "str", "Accepted stereo calibration YAML"),
            ArgSpec("--sam2-model", "choice", "Cached SAM2 tracker size",
                    default="tiny", choices=("tiny", "base+")),
            ArgSpec("--source", "choice", "Stereo input imagery",
                    default="inpainted", choices=("inpainted", "raw")),
            ArgSpec("--split", "choice", "Placement split", default="held-out",
                    choices=("held-out", "development")),
            ArgSpec("--frame-k", "int", "Starting recorded frame number"),
            ArgSpec("--fps", "float", "Playback rate", default="10"),
            ArgSpec("--display-scale", "float", "OpenCV mosaic scale",
                    default="0.65"),
            ArgSpec("--no-mujoco", "flag", "Disable the 3D cloud window"),
        ),
        native_gui=True,
    ),
    ScriptSpec(
        id="focus_picker", title="Focus picker", page="camera",
        module="real.calib.focus_picker",
        description="Interactively pick the pinned focus_absolute value (native cv2 window).",
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    # ---- Sysid ----
    ScriptSpec(
        id="calibrate_qpos", title="Calibrate encoder bias", page="sysid",
        module="real.calib.calibrate_qpos",
        description="Self-drive the arm through a Cartesian sweep and jointly solve "
                    "encoder zero-offsets + camera extrinsics from dual-camera arm tags (writes "
                    "calibration.yaml + extrinsics.yaml). The sim view shows the sweep "
                    "preview on dry-run, and the live annotated camera feed while executing.",
        args=(
            ArgSpec("--execute", "flag", "Drive the arm and capture (default: preview sweep)"),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
        ),
        resources=(Resource.CAMERA, Resource.SERIAL),
        supports_stream=True,
    ),
    ScriptSpec(
        id="sysid_record", title="Record real trajectories", page="sysid",
        module="sysid.record_real",
        description="Record one trajectory or the full set in a new session. Motion matches "
                    "the calibrated policy registers. Project is the historical comparison. "
                    "Stop holds position. Torque stays on.",
        args=(
            ArgSpec("--tuning", "choice", "Servo settings", default="project",
                    choices=("project", "motion")),
            ArgSpec("--traj", "str", "Trajectory name (omit with All)"),
            ArgSpec("--all", "flag", "Record every trajectory"),
            ArgSpec("--execute", "flag", "Execute on real servos (default: dry-run)"),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
        ),
        resources=(Resource.SERIAL,),
    ),
    ScriptSpec(
        id="probe_backlash", title="Probe joint backlash", page="sysid",
        module="sysid.probe_backlash",
        description="Approach identical targets from opposite directions and compare "
                    "camera-measured link motion vs encoder motion: per-joint gear "
                    "play in degrees. Dry-run previews the drive plan in the sim view; "
                    "executing streams the annotated camera feed.",
        args=(
            ArgSpec("--execute", "flag", "Drive the arm and capture (default: preview plan)"),
            ArgSpec("--n-poses", "int", "Base poses from the calibration sweep", default="5"),
            ArgSpec("--approach-deg", "float", "Approach offset per joint (deg)", default="6"),
            ArgSpec("--joints", "str", "Comma-separated joints (default: all but gripper)"),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
        ),
        resources=(Resource.CAMERA, Resource.SERIAL),
        supports_stream=True,
    ),
    ScriptSpec(
        id="probe_cam_latency", title="Probe camera latency", page="sysid",
        module="sysid.probe_cam_latency",
        description="Cross-correlate encoder-FK tag positions against camera-measured "
                    "ones to recover the marker pipeline delay. Execute drives a sine on the chosen joint. "
                    "Dry-run records a hand-wiggle, a rough check only (back-driving "
                    "defeats the encoder ground truth).",
        args=(
            ArgSpec("--execute", "flag", "Drive the sine on real servos (default: hand-wiggle)"),
            ArgSpec("--joint", "choice", "Joint to drive", default="wrist_flex",
                    choices=("shoulder_pan", "shoulder_lift", "elbow_flex",
                             "wrist_flex", "wrist_roll", "gripper")),
            ArgSpec("--amp", "float", "Sine amplitude (rad)", default="0.25"),
            ArgSpec("--freq", "float", "Sine frequency (Hz)", default="0.4"),
            ArgSpec("--seconds", "float", "Recording length (s)", default="30"),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
            ArgSpec("--family", "choice", "Marker family", default="apriltag",
                    choices=("apriltag", "aruco")),
        ),
        resources=(Resource.CAMERA, Resource.SERIAL),
    ),
    ScriptSpec(
        id="sysid_replay", title="Replay in sim", page="sysid",
        module="sysid.replay_sim",
        description="Run synthetic reference trajectories in simulation.",
        args=(
            ArgSpec("--traj", "str", "Trajectory name (omit with All)"),
            ArgSpec("--all", "flag", "Replay every reference trajectory"),
        ),
    ),
    ScriptSpec(
        id="sysid_fit", title="Fit sim parameters", page="sysid",
        module="sysid.fit_params",
        description="Fit the measured settings of a complete bare-arm session.",
        args=(
            ArgSpec("--session", "str", "Session timestamp"),
            ArgSpec("--maxiter", "int", "Max iterations", default="25"),
        ),
    ),
    ScriptSpec(
        id="sysid_analyze", title="Analyze recordings", page="sysid",
        module="sysid.analyze",
        description="Compare a completed session with the current XML at its recorded settings.",
        args=(
            ArgSpec("--session", "str", "Session timestamp"),
            ArgSpec("--no-plots", "flag", "Skip plot generation"),
        ),
    ),
    ScriptSpec(
        id="make_markers", title="Generate marker PDFs", page="sysid",
        module="scripts.make_markers",
        description="Render the ArUco/AprilTag sheets defined in real.marker_spec.",
    ),
)


def get_spec(spec_id: str) -> ScriptSpec:
    for spec in SCRIPTS:
        if spec.id == spec_id:
            return spec
    raise KeyError(f"unknown script id: {spec_id}")


def build_command(spec: ScriptSpec, values: dict[str, str],
                  stream_port: int | None = None) -> list[str]:
    """Build the `python` argv (starting at -m) for a launch request.

    `values` maps field_name -> raw form string. Empty values omit the
    argument. Unknown keys, bad choices, and unparseable numbers raise
    ValueError — the panel must never silently launch something other than
    what the form said.
    """
    by_field = {a.field_name: a for a in spec.args}
    unknown = set(values) - set(by_field)
    if unknown:
        raise ValueError(f"{spec.id}: unknown form fields {sorted(unknown)}")

    argv = ["-m", spec.module]
    for arg in spec.args:
        raw = values.get(arg.field_name, "").strip()
        if arg.kind == "flag":
            if raw.lower() in FLAG_FALSE:
                continue
            if raw.lower() not in FLAG_TRUE:
                raise ValueError(f"{spec.id}: bad flag value {arg.name}={raw!r}")
            argv.append(arg.name)
            continue
        if raw == "":
            continue
        if spec.id == "wrist_rollout" and (raw.startswith("--") or len(raw.splitlines()) != 1):
            raise ValueError("Expected a single wrist argument value")
        if arg.kind == "int":
            int(raw)
        elif arg.kind == "float":
            if not math.isfinite(float(raw)):
                raise ValueError(f"{arg.label} must be finite")
        elif arg.kind == "choice":
            if raw not in arg.choices:
                raise ValueError(
                    f"{spec.id}: {arg.name}={raw!r} not in {arg.choices}")
        if arg.name.startswith("--"):
            argv += [arg.name, raw]
        else:
            argv.append(f"{arg.name}={raw}")

    if spec.id == "wrist_rollout":
        if not values.get("run", "").strip():
            raise ValueError("Select a saved run directory")
        if "--live" in argv:
            if "--dry-run" in argv or "--allow-drive-mismatch" in argv:
                raise ValueError("Clear offline settings before enabling torque")
            if "--camera" not in argv or "--capture-delay-ms" not in argv:
                raise ValueError("Live motion requires camera index and measured delay")

    if stream_port is not None:
        if not spec.supports_stream:
            raise ValueError(f"{spec.id} does not support streaming")
        argv += ["--stream-port", str(stream_port)]
    return argv


def validate_registry(scripts: tuple[ScriptSpec, ...] = SCRIPTS) -> None:
    """Fail loud on any internally inconsistent spec. Run at panel startup."""
    ids = [s.id for s in scripts]
    assert len(ids) == len(set(ids)), f"duplicate script ids: {ids}"
    for s in scripts:
        ctx = f"spec {s.id!r}"
        assert s.page in PAGES, f"{ctx}: unknown page {s.page!r}"
        assert s.title and s.description, f"{ctx}: title/description required"
        module_path = REPO_ROOT / (s.module.replace(".", "/") + ".py")
        assert module_path.is_file(), f"{ctx}: module file missing: {module_path}"
        assert not (s.native_gui and s.supports_stream), \
            f"{ctx}: native_gui scripts cannot stream"
        fields = [a.field_name for a in s.args]
        assert len(fields) == len(set(fields)), f"{ctx}: duplicate arg fields"
        for a in s.args:
            actx = f"{ctx} arg {a.name!r}"
            assert a.kind in ARG_KINDS, f"{actx}: bad kind {a.kind!r}"
            assert a.label, f"{actx}: label required"
            assert (a.kind == "choice") == bool(a.choices), \
                f"{actx}: choices iff kind=choice"
            if a.kind == "choice" and a.default:
                assert a.default in a.choices, f"{actx}: default not in choices"
            if a.name == "recipe":
                assert s.id == "train" and a.kind == "choice"
            elif a.name.startswith("lift."):
                assert s.id in {"train", "eval"} and a.kind in ("int", "float", "choice")
            else:
                assert a.name.startswith("--"), f"{actx}: CLI flags start with --"
