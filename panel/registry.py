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
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from real.diagnostics.trial_config import PROFILES, load_trials, pose_names

PANEL_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = Path(os.environ["SO101_PANEL_PROJECT"]) if "SO101_PANEL_PROJECT" in os.environ else PANEL_ROOT
# The initial wrist32 release only accepts --run and positional overrides.
OLD_PROJECT = (REPO_ROOT / "research/train_wrist.py").is_file()
REFINEMENT = (REPO_ROOT / ("research/refine_wrist.py" if OLD_PROJECT else "src/refine.py")).is_file()
POLICY_ACTIONS = {"train", "eval", "refine", "video"}
# --project can point at a checkout from before the trainer migration.
OLD_MODULES = {
    "train": "research.train_wrist", "eval": "research.eval_wrist",
    "refine": "research.refine_wrist", "video": "research.wrist_video",
    "bps_train": "src.train", "bps_eval": "src.eval",
}

PAGES = ("train", "sim", "real", "camera", "sysid")
ARG_KINDS = ("str", "int", "float", "flag", "choice")
ARG_STYLES = ("argparse", "hydra")

FLAG_TRUE = ("1", "true", "on", "yes")
FLAG_FALSE = ("", "0", "false", "off", "no")


class Resource(Enum):
    SERIAL = "serial"
    CAMERA = "camera"


@dataclass(frozen=True)
class ArgSpec:
    # argparse style: the literal flag ("--seed"); hydra style: the override
    # key, including any append prefix ("train.total_timesteps", "+episodes").
    name: str
    kind: str
    label: str
    default: str = ""           # UI placeholder only
    choices: tuple[str, ...] = ()
    # Log-dir template for the checkpoint dropdown next to this field, e.g.
    # "ppo_lift" or "{algorithm}_{env}" ({x} is replaced client-side with the
    # form's current value for field x). None = plain text input.
    checkpoint_picker: str | None = None

    @property
    def field_name(self) -> str:
        """Form-field key: the name without CLI/hydra prefixes."""
        return self.name.lstrip("+-")


@dataclass(frozen=True)
class ScriptSpec:
    id: str
    title: str
    page: str
    module: str
    arg_style: str
    description: str
    args: tuple[ArgSpec, ...] = ()
    resources: tuple[Resource, ...] = ()
    supports_stream: bool = False
    stream_extra_args: tuple[str, ...] = ()  # appended verbatim on streamed launches
    native_gui: bool = False                 # opens windows on the host machine itself

    def resources_for(self, values: dict[str, str]) -> tuple[Resource, ...]:
        # FK provides synthetic object and marker data, leaving USB available
        # for an independent wrist preview. Keep the claim for unspecified mode.
        if self.id == "rollout_lift" and values.get("marker-source") == "fk":
            return (Resource.SERIAL,)
        return self.resources


def _arm_loop_args() -> tuple[ArgSpec, ...]:
    """The rollout args shared via real.rollout.rollout_common.add_common_args."""
    return (
        ArgSpec("--execute", "flag", "Execute on real servos (default: dry-run)"),
        ArgSpec("--max-steps", "int", "Max policy steps"),
        ArgSpec("--ema-alpha", "float", "Action EMA alpha (1.0 = off)", default="1.0"),
        ArgSpec("--slow", "float", "Time dilation factor (>= 1)", default="1.0"),
        ArgSpec("--interp-hz", "float", "Sub-target streaming rate"),
        ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
    )


_COMMANDS: tuple[ScriptSpec, ...] = (
    # ---- Train ----
    ScriptSpec(
        id="bps_train", title="Train BPS policy", page="train",
        module="src.bps_train", arg_style="hydra",
        description="PPO/SAC training with Hydra config and W&B logging.",
        args=(
            ArgSpec("env", "choice", "Environment", default="pickplace",
                    choices=("lift", "pickplace", "multitask", "reach")),
            ArgSpec("algorithm", "choice", "Algorithm", default="ppo",
                    choices=("ppo", "sac")),
            ArgSpec("train.total_timesteps", "int", "Total timesteps"),
            ArgSpec("train.time_limit_minutes", "int", "Wall-clock limit (min)"),
            ArgSpec("train.policy_obs", "choice", "Training observation",
                    default="bps", choices=("bps", "legacy_tag")),
            ArgSpec("train.run_name", "str", "Isolated run subdirectory"),
            ArgSpec("cube_motion_deadzone", "float", "Lift table-sliding deadzone (m/s)"),
            ArgSpec("lift_time_penalty", "float", "Lift time penalty per control tick"),
            ArgSpec("lift_env.ee_cube_coeff", "float", "Lift hand-object distance coefficient (bootstrap shaping)"),
            ArgSpec("lift_env.jaw_contact_reward", "float", "Lift pre-grasp jaw contact bonus"),
            ArgSpec("lift_env.gripper_close_coeff", "float", "Lift pre-grasp closure bonus coefficient"),
            ArgSpec("lift_env.cube_motion_coeff", "float", "Lift table-sliding penalty coefficient"),
            ArgSpec("resume", "str", "Resume from checkpoint (.zip)",
                    checkpoint_picker="{algorithm}_{env}"),
            ArgSpec("seed", "int", "Seed"),
            ArgSpec("wandb.enabled", "choice", "W&B logging",
                    choices=("true", "false")),
        ),
    ),
    ScriptSpec(
        id="distill", title="Distill policy", page="train",
        module="src.distill", arg_style="hydra",
        description="DAgger-distill a trained teacher onto a fresh student across "
                    "an architecture or obs-layout change (identical or privileged "
                    "teacher view), then fine-tune the output via Train's resume.",
        args=(
            ArgSpec("env", "choice", "Environment", default="lift",
                    choices=("lift", "pickplace", "multitask", "reach")),
            ArgSpec("algorithm", "choice", "Algorithm", default="ppo",
                    choices=("ppo", "sac")),
            ArgSpec("distill.teacher", "str", "Teacher checkpoint (.zip)",
                    checkpoint_picker="{algorithm}_{env}"),
            ArgSpec("distill.teacher_obs", "choice", "Teacher obs view",
                    default="identical",
                    choices=("identical", "current", "privileged", "legacy_tag")),
            ArgSpec("distill.net_arch", "str", "Student net_arch (e.g. [512,512,512,512])"),
            ArgSpec("distill.iterations", "int", "DAgger iterations"),
            ArgSpec("distill.out", "str", "Output checkpoint (.zip)", default="distilled.zip"),
            ArgSpec("seed", "int", "Seed"),
            ArgSpec("wandb.enabled", "choice", "W&B logging",
                    choices=("true", "false")),
        ),
    ),
    ScriptSpec(
        id="train", title="Train lift policy", page="train",
        module="src.train", arg_style="argparse",
        description="TorchRL PPO on CUDA. Requires the MuJoCo Warp overlay and a new directory.",
        args=(
            ArgSpec("--run", "str", "New run directory"),
            ArgSpec("--init", "str", "Initial policy weights (optional)"),
            ArgSpec("--dr", "float", "Sensor randomization scale"),
            ArgSpec("--latency", "choice", "Simulate sensor delays", choices=("true", "false")),
        ),
    ),
    ScriptSpec(
        id="refine", title="Refine action gains", page="train",
        module="src.refine", arg_style="argparse",
        description="Search motor gains and biases on CUDA. Requires the MuJoCo Warp overlay.",
        args=(
            ArgSpec("--run", "str", "New run directory"),
            ArgSpec("--init", "str", "Initial policy weights"),
            ArgSpec("--dr", "float", "Sensor randomization scale"),
            ArgSpec("--latency", "choice", "Simulate sensor delays", choices=("true", "false")),
        ),
    ),
    # ---- Sim ----
    ScriptSpec(
        id="eval", title="Evaluate lift policy", page="sim",
        module="src.eval", arg_style="argparse",
        description="Test held-out lifts and visual feedback. Requires the MuJoCo Warp overlay.",
        args=(
            ArgSpec("--run", "str", "Run directory"),
            ArgSpec("--checkpoint", "str", "Single checkpoint filename (optional)"),
            ArgSpec("--lift", "choice", "Full lift episode (optional)", choices=("policy", "recovery")),
            ArgSpec("--latency", "choice", "Override saved sensor delays", choices=("true", "false")),
        ),
    ),
    ScriptSpec(
        id="video", title="Render trials", page="sim",
        module="src.video", arg_style="argparse",
        description="Export paired evaluation video offline with MuJoCo and ffmpeg.",
        args=(ArgSpec("--folder", "str", "Evaluation output directory"),),
    ),
    ScriptSpec(
        id="bps_eval", title="Evaluate BPS checkpoint", page="sim",
        module="src.bps_eval", arg_style="hydra",
        description="Roll out a trained checkpoint in sim and print per-episode returns.",
        args=(
            ArgSpec("env", "choice", "Environment", default="pickplace",
                    choices=("lift", "pickplace", "multitask", "reach")),
            ArgSpec("algorithm", "choice", "Algorithm", default="ppo",
                    choices=("ppo", "sac")),
            ArgSpec("+model", "str", "Model (latest / best / path)", default="latest",
                    checkpoint_picker="{algorithm}_{env}"),
            ArgSpec("+episodes", "int", "Episodes", default="10"),
            ArgSpec("teacher_obs", "choice", "Migration teacher view",
                    default="null", choices=("null", "legacy_tag")),
            ArgSpec("seed", "int", "Seed"),
            ArgSpec("slow_factor", "float", "Slowdown factor", default="2"),
            ArgSpec("render", "choice", "Native render window", default="true",
                    choices=("true", "false")),
        ),
        supports_stream=True,
        stream_extra_args=("render=false",),
    ),
    ScriptSpec(
        id="show_starts", title="Show spawn positions", page="sim",
        module="src.show_starts", arg_style="hydra",
        description="Reset the pickplace env every few seconds to inspect spawn variety.",
        supports_stream=True,  # streaming itself switches off the native viewer
    ),
    ScriptSpec(
        id="scripted_lift", title="Scripted lift probe", page="sim",
        module="scripts.scripted_lift", arg_style="argparse",
        description="Hand-coded grasp-and-lift in sim; sanity-checks the scene physics.",
        args=(
            ArgSpec("--n", "int", "Episodes", default="5"),
            ArgSpec("--render", "flag", "Native render window"),
        ),
    ),
    # ---- Real arm ----
    ScriptSpec(
        id="read_qpos", title="Read joint positions", page="real",
        module="real.diagnostics.read_qpos", arg_style="argparse",
        description="Read encoders, joint angles and gripper position. Leaves torque unchanged.",
        args=(ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),),
        resources=(Resource.SERIAL,),
    ),
    ScriptSpec(
        id="release_torque", title="Release torque", page="real",
        module="real.diagnostics.release_torque", arg_style="argparse",
        description="Support the arm first. All joints will go limp without parking.",
        args=(
            ArgSpec("--execute", "flag", "Arm supported. Release all six joints."),
            ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),
        ),
        resources=(Resource.SERIAL,),
    ),
    ScriptSpec(
        id="rollout_lift", title="Rollout: lift", page="real",
        module="real.rollout.rollout_lift", arg_style="argparse",
        description="Lift policy with either the lockstep FK source or the "
                    "tag-free SAM + dense-stereo camera source. Camera mode "
                    "validates the rigid rig before publishing BPS. Dry-run "
                    "unless Execute is checked.",
        args=(
            ArgSpec("--model", "str", "Model (latest / best / path)", default="latest",
                    checkpoint_picker="ppo_lift"),
            *_arm_loop_args(),
            ArgSpec("--seed", "int", "Cube spawn seed"),
            ArgSpec("--marker-source", "choice", "Observation source", default="fk",
                    choices=("fk", "camera")),
            ArgSpec("--object-prompt", "str", "SAM3 object prompt", default="sponge"),
            ArgSpec("--sam2-model", "choice", "SAM2 tracker size", default="tiny",
                    choices=("tiny", "base+")),
            ArgSpec("--no-view", "flag", "Disable native MuJoCo viewer"),
        ),
        resources=(Resource.SERIAL, Resource.CAMERA),
        supports_stream=True,
        stream_extra_args=("--no-view",),
    ),
    ScriptSpec(
        id="rollout_reach", title="Rollout: reach", page="real",
        module="real.rollout.rollout_real", arg_style="argparse",
        description="Reach policy on the real arm toward a fixed waypoint. "
                    "Dry-run unless Execute is checked.",
        args=(
            ArgSpec("--waypoint", "int", "Waypoint index", default="0"),
            ArgSpec("--model", "str", "Model (latest / best / path)", default="latest",
                    checkpoint_picker="ppo_reach"),
            *_arm_loop_args(),
        ),
        resources=(Resource.SERIAL,),
        supports_stream=True,
    ),
    ScriptSpec(
        id="digital_twin", title="Digital twin", page="real",
        module="real.twin.digital_twin", arg_style="argparse",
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
        module="scripts.shake_probe", arg_style="argparse",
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
        module="real.diagnostics.read_kp", arg_style="argparse",
        description="Read gains, torque, supply and temperatures without changing torque.",
        args=(ArgSpec("--port", "str", "Serial port", default="/dev/ttyACM0"),),
        resources=(Resource.SERIAL,),
    ),
    # ---- Camera (interactive cv2 tools stay native windows) ----
    ScriptSpec(
        id="calibrate_camera", title="Calibrate intrinsics", page="camera",
        module="real.calib.calibrate_camera", arg_style="argparse",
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
        module="real.rollout.object_obs", arg_style="argparse",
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
        module="real.tracking.sam_track", arg_style="argparse",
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
        module="real.calib.align_stereo_rig", arg_style="argparse",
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
        module="real.calib.calibrate_stereo", arg_style="argparse",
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
        module="real.tracking.stereo_check", arg_style="argparse",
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
        module="real.tracking.tag_body_calib", arg_style="argparse",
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
        module="real.tracking.record_shapes", arg_style="argparse",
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
        module="real.tracking.eval_dense_stereo", arg_style="argparse",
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
        id="eval_fast_foundation", title="Evaluate Fast Foundation Stereo",
        page="camera", module="real.tracking.eval_fast_foundation",
        arg_style="argparse",
        description="Run official Fast-FoundationStereo checkpoints in the "
                    "isolated environment and evaluate them through the same "
                    "held-out cloud geometry gate as StereoSGBM.",
        args=(
            ArgSpec("--dataset", "str", "Prepared tagged sponge dataset directory"),
            ArgSpec("--calibration", "str", "Accepted stereo calibration YAML"),
            ArgSpec("--sam2-model", "choice", "Cached SAM2 tracker size",
                    default="tiny", choices=("tiny", "base+")),
            ArgSpec("--fast-root", "str", "Official Fast-FoundationStereo checkout"),
            ArgSpec("--conda-env", "str", "Isolated conda environment",
                    default="fast_foundation_stereo"),
            ArgSpec("--max-development-frames", "int", "Smoke-test frame cap"),
        ),
    ),
    ScriptSpec(
        id="view_dense_stereo", title="View dense stereo", page="camera",
        module="real.tracking.view_dense_stereo", arg_style="argparse",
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
        module="real.calib.focus_picker", arg_style="argparse",
        description="Interactively pick the pinned focus_absolute value (native cv2 window).",
        resources=(Resource.CAMERA,),
        native_gui=True,
    ),
    # ---- Sysid ----
    ScriptSpec(
        id="calibrate_qpos", title="Calibrate encoder bias", page="sysid",
        module="real.calib.calibrate_qpos", arg_style="argparse",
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
        module="sysid.record_real", arg_style="argparse",
        description="Record one trajectory or the full set in a new session. Motion uses the "
                    "temporary coordinated trial settings. Stop holds position. Torque stays on.",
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
        module="sysid.probe_backlash", arg_style="argparse",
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
        module="sysid.probe_cam_latency", arg_style="argparse",
        description="Cross-correlate encoder-FK tag positions against camera-measured "
                    "ones to recover the marker pipeline delay (feeds "
                    "cam_latency.marker_delay_ms "
                    "in conf/dr). Execute drives a sine on the chosen joint — the reliable "
                    "mode; dry-run records a hand-wiggle, a rough check only (back-driving "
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
        module="sysid.replay_sim", arg_style="argparse",
        description="Replay recorded trajectories through the sim model.",
        args=(
            ArgSpec("--traj", "str", "Trajectory name (omit with All)"),
            ArgSpec("--all", "flag", "Replay every recording"),
        ),
    ),
    ScriptSpec(
        id="sysid_fit", title="Fit sim parameters", page="sysid",
        module="sysid.fit_params", arg_style="argparse",
        description="Enter a completed bare-arm session folder name to fit its recorded settings. "
                    "Leave blank for the older sysid_logs/real recordings. Population and seed "
                    "apply only to the older recordings.",
        args=(
            ArgSpec("--session", "str", "Bare-arm session name (optional)"),
            ArgSpec("--maxiter", "int", "Max iterations", default="25"),
            ArgSpec("--popsize", "int", "Population size", default="12"),
            ArgSpec("--seed", "int", "Seed", default="0"),
        ),
    ),
    ScriptSpec(
        id="sysid_analyze", title="Analyze recordings", page="sysid",
        module="sysid.analyze", arg_style="argparse",
        description="Per-joint real-vs-sim error report (report.tsv + plots).",
        args=(ArgSpec("--no-plots", "flag", "Skip plot generation"),),
    ),
    ScriptSpec(
        id="make_markers", title="Generate marker PDFs", page="sysid",
        module="scripts.make_markers", arg_style="argparse",
        description="Render the ArUco/AprilTag sheets defined in real.marker_spec.",
    ),
)


def _project_scripts(refinement: bool) -> tuple[ScriptSpec, ...]:
    """Append typed Hydra overrides after the wrist argparse options.

    The first wrist32 release has no gain search and only takes --run.
    Keep the accepted form fields aligned with the selected checkout.
    """
    seed = ArgSpec("lift.seed", "int", "Training seed")
    network = (
        ArgSpec("lift.alignment", "choice", "Correction network", choices=("true", "false")),
        ArgSpec("lift.size", "int", "RGB resolution"),
    )
    train = (
        ArgSpec("lift.seconds", "int", "Training time (seconds)"),
        ArgSpec("lift.total_steps", "int", "Active steps instead of time"),
        ArgSpec("lift.curriculum.enabled", "choice", "Gradual curriculum", choices=("true", "false")),
        ArgSpec("lift.curriculum.threshold", "float", "Required lift rate (0–1)"),
        ArgSpec("lift.curriculum.easy_start_updates", "int", "Updates to fade close starts"),
        ArgSpec("lift.curriculum.ramp_updates", "int", "Updates to reach full shaping and DR"),
        seed,
        ArgSpec("lift.ppo.lr", "float", "Learning rate"),
    )
    evaluate = (ArgSpec("lift.eval_seed", "int", "Evaluation seed"),)
    dynamics = ArgSpec("lift.dynamics.scale", "float", "Dynamics scale")
    drive = ArgSpec("lift.drive_fit", "str", "Motor fit")
    if refinement and not OLD_PROJECT:
        network += (ArgSpec("+recipe", "choice", "Training recipe",
                            choices=("staged", "staged_drive", "continue_drive", "transformer", "drawer")),)
        train += (ArgSpec("lift.parent_job", "int", "Parent Snellius job"),)
        evaluate = (ArgSpec("--nominal", "flag", "Nominal workspace"), *evaluate)
    if refinement:
        evaluate += (ArgSpec("lift.dr.scale", "float", "Sensor randomization scale"), dynamics)
        train += (
            drive, dynamics,
            ArgSpec("lift.ppo.final_lr", "float", "Final learning rate"),
            *network,
            ArgSpec("lift.start", "choice", "Starts", choices=("close", "workspace")),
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
        )
    overrides = {
        "train": train,
        "eval": evaluate,
        "refine": (seed, *network, drive, dynamics,
                         ArgSpec("lift.refine.generations", "int", "Generations")),
    }
    scripts = []
    for spec in _COMMANDS:
        if spec.id == "refine" and not refinement:
            continue
        if spec.id in overrides:
            flags = spec.args if refinement else tuple(arg for arg in spec.args if arg.name == "--run")
            spec = replace(spec, args=flags + overrides[spec.id])
        if OLD_PROJECT and spec.id in OLD_MODULES:
            spec = replace(spec, module=OLD_MODULES[spec.id])
        scripts.append(spec)
    return tuple(scripts)


SCRIPTS = _project_scripts(REFINEMENT)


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
            name = arg.name
            if OLD_PROJECT and spec.id in POLICY_ACTIONS and name.startswith("lift."):
                name = "wrist." + name.removeprefix("lift.")
            argv.append(f"{name}={raw}")

    if stream_port is not None:
        if not spec.supports_stream:
            raise ValueError(f"{spec.id} does not support streaming")
        argv += list(spec.stream_extra_args)
        if spec.arg_style == "argparse":
            argv += ["--stream-port", str(stream_port)]
        else:
            argv.append(f"stream_port={stream_port}")
    return argv


def validate_registry(scripts: tuple[ScriptSpec, ...] = SCRIPTS) -> None:
    """Fail loud on any internally inconsistent spec. Run at panel startup."""
    ids = [s.id for s in scripts]
    assert len(ids) == len(set(ids)), f"duplicate script ids: {ids}"
    for s in scripts:
        ctx = f"spec {s.id!r}"
        assert s.page in PAGES, f"{ctx}: unknown page {s.page!r}"
        assert s.arg_style in ARG_STYLES, f"{ctx}: bad arg_style {s.arg_style!r}"
        assert s.title and s.description, f"{ctx}: title/description required"
        module_path = REPO_ROOT / (s.module.replace(".", "/") + ".py")
        assert module_path.is_file(), f"{ctx}: module file missing: {module_path}"
        assert not (s.native_gui and s.supports_stream), \
            f"{ctx}: native_gui scripts cannot stream"
        assert s.supports_stream or not s.stream_extra_args, \
            f"{ctx}: stream_extra_args without supports_stream"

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
            if a.checkpoint_picker is not None:
                assert a.kind == "str", f"{actx}: checkpoint_picker needs kind=str"
            if s.arg_style == "argparse":
                # Wrist CLIs take typed Hydra overrides after argparse options.
                if a.name == "+recipe":
                    assert s.id in {"train", "refine"} and a.kind == "choice"
                elif a.name.startswith("lift."):
                    assert s.id in POLICY_ACTIONS
                    # Dynamic list of completed session fits, validated by policies.check_launch.
                    if a.name == "lift.drive_fit":
                        assert a.kind == "str"
                    else:
                        assert a.kind in ("int", "float", "choice")
                else:
                    assert a.name.startswith("--"), f"{actx}: argparse args start with --"
            else:
                assert not a.name.startswith("-"), f"{actx}: hydra keys take no dashes"
                assert a.kind != "flag", f"{actx}: hydra has no flags; use a true/false choice"
