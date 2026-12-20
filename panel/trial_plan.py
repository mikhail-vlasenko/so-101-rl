"""Choose one supervised comparison from rated probe recordings.

Two matched 1s in different named postures promote that joint past clean
steps. A 2 keeps the normal posture comparisons. A 3 tests smoother starts
and stops. Shake triggers a gain comparison or shorter travel at the same
peak speed. Ratings never enable motors or change the policy controller.
"""

from dataclasses import dataclass, replace

from panel.registry import REPO_ROOT
from real.diagnostics.trial_config import (
    PROBE_ACCEL, PROBE_POSITION_KP, coordinated_ranges, load_trials, pan_gains, pose_names,
)
from real.twin.constants import PACKETS_PER_TICK
from real.twin.mapping import JOINT_NAMES

CONFIG = load_trials(REPO_ROOT)
STAGES = CONFIG["stages"]
MANUAL = [dict(stage, pose=pose) for stage in STAGES for pose in pose_names(CONFIG)]
GUIDED = {stage["joint"]: stage for stage in STAGES
          if stage["joint"] in ("shoulder_pan", *CONFIG["followup_joints"])}


@dataclass(frozen=True)
class Sweep:
    joint: str
    pose: str
    amplitude: int
    speed: int
    profile: str = "triangle"
    accel: int = PROBE_ACCEL
    tuning: str = "project"
    kp: int | None = None
    pan_kp: int | None = None

    @property
    def gain(self):
        if self.kp is not None:
            return self.kp
        if self.tuning == "lerobot":
            return CONFIG["lerobot"]["kp"]
        return PROBE_POSITION_KP[JOINT_NAMES.index(self.joint)]

    def arguments(self):
        values = {"joint": self.joint, "pose": self.pose, "profile": self.profile, "tuning": self.tuning,
                  "sweep-range": str(self.amplitude), "sweep-raw-per-s": str(self.speed),
                  "accel": str(self.accel), "dwell-s": str(CONFIG["dwell_s"]), "mode": "trial"}
        if self.kp is not None:
            values["kp"] = str(self.kp)
        if self.pan_kp is not None:
            values["pan-kp"] = str(self.pan_kp)
        if self.joint == "coordinated":
            values["dwell-s"] = "0"
        return values


@dataclass(frozen=True)
class Observation:
    sweep: Sweep
    score: int | None
    stopped: bool
    packets_per_tick: int | None = None


def sequence(rated: list[Observation], tuning: str = "project"):
    """Prioritize the next harder comparison after two matched 1s.

    Give credit for clean starting-pose baselines only after two named
    shapes agree. Start the harder sweep in a proven shape, then bring
    in the missing shape. Keep all three at the final level.
    """
    clean = {o.sweep for o in rated if o.score == 1}
    other = {o.sweep for o in rated if o.score != 1}
    pending = []
    for stage in GUIDED.values():
        joint = stage["joint"]
        poses = list(CONFIG["postures"])
        promoted = False
        for level, step in enumerate(stage["steps"]):
            accel = PROBE_ACCEL if tuning == "project" else CONFIG["lerobot"]["acceleration"]
            group = [Sweep(joint, pose, *step, accel=accel, tuning=tuning) for pose in poses]
            current = replace(group[0], pose="current")
            matched = [s for s in group if s in clean]
            more = level + 1 < len(stage["steps"])
            if more and other.isdisjoint([current, *group]):
                if len(matched) >= 2:
                    # Keep one shape fixed while changing the command.
                    anchor = next(o.sweep.pose for o in rated if o.sweep in matched)
                    poses = [anchor, *[s.pose for s in group if s not in matched],
                             *[s.pose for s in matched if s.pose != anchor]]
                    promoted = True
                    continue
                if promoted and current in clean and not matched:
                    continue
            if promoted:
                for sweep in group:
                    yield sweep, True
                promoted = False
            else:
                pending.append((level, group))
    # Preserve stage order within each round for the regular progression.
    for _, group in sorted(pending, key=lambda item: item[0]):
        for sweep in group:
            yield sweep, False


def arm_comparison(history: list[Observation], pan: Sweep):
    """Keep the tuned pan stationary while alternating elbow and lift."""
    scores = {}
    for o in history:
        # Retain the single-axis gain selection across rate changes. Only
        # coordinated routes use the policy's interpolated packet schedule.
        if o.sweep.joint == "coordinated" and o.packets_per_tick != PACKETS_PER_TICK:
            continue
        if not o.stopped and o.score is not None:
            scores.setdefault(o.sweep, o.score)
    paused = set()
    for pose in CONFIG["postures"]:
        for joint in CONFIG["followup_joints"]:
            if joint in paused:
                continue
            amplitude, speed = GUIDED[joint]["steps"][-1]
            trial = Sweep(joint, pose, amplitude, speed, "soft_stop", pan.accel,
                          pan.tuning, pan_kp=pan.gain)
            if trial not in scores:
                return trial, (f"Hold pan at P {pan.gain}. Watch the moving joint and the gripper "
                               "during the sweep and after each stop. Rate the worst shake.")
            if scores[trial] == 3:
                eased = replace(trial, profile="smooth")
                if eased not in scores:
                    return eased, "Keep peak speed and travel fixed. Ease the starts as well as the stops."
            if scores[trial] >= 3:
                paused.add(joint)
    if paused:
        return None, "Paused joints that shook. Review their scores before testing more postures."
    if pan.gain != pan_gains(CONFIG)[1]:
        return None, "Review pan gain before the coordinated comparison."
    baselines = [
        Sweep("coordinated", pose, coordinated_ranges(CONFIG)[0],
              CONFIG["coordinated"]["speed"], "soft_stop", pan.accel,
              pan.tuning, pan_kp=pan.gain)
        for pose in CONFIG["postures"]
    ]
    for trial in baselines:
        if trial not in scores:
            return trial, ("Scripted policy-rate reversals. Watch all three joints during the turns "
                           "and at the final stop. Rate the worst visible shake.")
        if scores[trial] >= 3:
            return None, "Coordinated shake reached 3/5 or higher. Review the three traces before continuing."
    if any(scores[trial] != 1 for trial in baselines):
        return None, "Some turns showed movement with braking. Review the traces before trying sharper turns."
    for baseline in baselines:
        trial = replace(baseline, profile="direct_turns")
        if trial not in scores:
            return trial, ("Same waypoints and peak speed. Skip braking at each turn and keep the soft "
                           "final stop. Watch the gripper at reversals and rate the worst shake.")
        if scores[trial] >= 3:
            return None, "Direct turns increased shake. Compare the traces with the soft stops at this reach."
    return None, "Compare direct turns with soft stops at each reach before testing a policy."


def pan_comparison(history: list[Observation]):
    """Anchor a gain comparison to the fastest matched, previously clean pan."""
    scores = {}
    for o in history:
        if o.sweep.joint == "shoulder_pan" and not o.stopped and o.score is not None:
            scores.setdefault(o.sweep, o.score)
    pairs = []
    for s, score in scores.items():
        if (s.tuning != "project" or s.profile != "triangle" or s.pose not in CONFIG["postures"]
                or s.kp is not None or s.accel != PROBE_ACCEL or score > 2):
            continue
        trial = replace(s, tuning="lerobot", accel=CONFIG["lerobot"]["acceleration"])
        if trial in scores and scores[trial] >= 3:
            pairs.append(trial)
    if not pairs:
        return None

    anchor = max(pairs, key=lambda s: (s.speed, s.amplitude))
    low, middle, high = pan_gains(CONFIG)
    soft = replace(anchor, kp=low)
    if soft not in scores:
        return soft, (f"Back to the matched fast sweep. Change only pan P from {high} to {low} "
                      f"with acceleration held at {anchor.accel}. Compare shake and error at stop.")
    if scores[soft] >= 3:
        return None, "Both pan gains shook at this speed. Pause for review before trying another setting."
    between = replace(anchor, kp=middle)
    if between not in scores:
        return between, f"Pan P {low} scored {scores[soft]}/5. Try P {middle} on the same fast sweep."
    best = min((between, soft), key=scores.__getitem__)
    for pose in CONFIG["postures"]:
        candidate = replace(best, pose=pose)
        if candidate in scores and scores[candidate] >= 3:
            return None, "Shake increased in another posture. Review the matched trials before continuing."
        if candidate not in scores:
            return candidate, f"Keep pan P {best.gain}, speed and travel fixed. Change only the posture."

    # Isolate acceleration only where the operator still saw wobble.
    for pose in CONFIG["postures"]:
        baseline = replace(best, pose=pose)
        if scores[baseline] != 2:
            continue
        comparison = replace(baseline, accel=CONFIG["pan_comparison_accel"])
        if comparison not in scores:
            return comparison, (f"At {pose} reach you rated this sweep 2/5. Keep P {best.gain}, "
                                f"travel and speed fixed. Compare acceleration {comparison.accel} "
                                f"with {baseline.accel}. Watch for shake and check error at stop.")
        if scores[comparison] >= 3:
            return None, "Shake increased at the lower acceleration. Review the matched pan trials."
    # When acceleration alone didn't clear the shake, isolate the end of
    # the command. Test the longest reach first against its original sweep.
    for pose in reversed(CONFIG["postures"]):
        baseline = replace(best, pose=pose)
        if scores[baseline] != 2 or scores[replace(baseline, accel=CONFIG["pan_comparison_accel"])] != 2:
            continue
        braked = replace(baseline, profile="soft_stop")
        if braked not in scores:
            return braked, (f"Compare with the P {best.gain}, accel {best.accel} sweep. Keep cruise speed "
                            f"and ease the last {CONFIG['stop_ramp_s']:.2f} s of each leg. "
                            "Rate the wobble after both ends and the final stop at center.")
        if scores[braked] >= 3:
            return None, "Soft stops increased shake. Review the traces before another comparison."
    return arm_comparison(history, best)


def recommend(history: list[Observation], tuning: str = "project") -> tuple[Sweep | None, str]:
    """Newest first. Ratings consume a setting once, even after a backoff."""
    rated = [o for o in history if o.sweep.tuning == tuning and not o.stopped and o.score is not None]
    seen = {o.sweep for o in rated}
    bad = [o.sweep for o in rated if o.score >= 3]

    def available(candidate):
        return candidate not in seen and not any(
            (b.joint, b.pose, b.profile, b.accel, b.gain) ==
            (candidate.joint, candidate.pose, candidate.profile, candidate.accel, candidate.gain)
            and b.speed <= candidate.speed and b.amplitude <= candidate.amplitude
            for b in bad)

    if history:
        last = history[0]
        s = last.sweep
        if last.stopped:
            return None, "Stopped early. Check the current pose and choose a new trial under Adjust trial settings."
        if last.score is None:
            return None, "Rate the last trial to choose the next comparison, or adjust settings manually."
        if tuning == "lerobot" and (s.joint == "shoulder_pan" or s.pan_kp is not None):
            comparison = pan_comparison(history)
            if comparison is not None:
                return comparison
        if s.tuning == tuning and last.score >= 3:
            smooth = replace(s, profile="smooth")
            if last.score == 3 and available(smooth):
                return smooth, "Keep posture, travel and speed fixed. Ease the starts and stops to test reversals."
            shorter = replace(s, amplitude=max(50, s.amplitude // 2))
            if shorter.amplitude < s.amplitude and available(shorter):
                return shorter, "Reduce travel alone to test whether a part of the arc triggers shake."
            if available(smooth):
                return smooth, "Ease the turns at the same peak speed."
            return None, "Shake persists. Inspect the joint and mounting before continuing."

    if tuning == "lerobot":
        # Compare the newest clean project sweep in each reproducible posture
        # once. Never use a project score to promote a LeRobot trial.
        compared = {(o.sweep.joint, o.sweep.pose) for o in rated}
        for o in history:
            s = o.sweep
            if (s.tuning != "project" or s.joint not in GUIDED or s.pose not in CONFIG["postures"]
                    or o.stopped or o.score is None or (s.joint, s.pose) in compared):
                continue
            compared.add((s.joint, s.pose))
            if o.score <= 2 and s.accel == PROBE_ACCEL and not any(b.joint == s.joint for b in bad):
                candidate = replace(s, tuning=tuning, accel=CONFIG["lerobot"]["acceleration"])
                return candidate, (f"Same sweep as your {o.score}/5 project trial. "
                                   "Compare shake and error at stop. Project settings return after the trial.")

    for candidate, accelerated in sequence(rated, tuning):
        if not available(candidate):
            continue
        match = next((o for o in rated if o.sweep.pose != candidate.pose
                      and replace(o.sweep, pose=candidate.pose) == candidate), None)
        if match:
            prior = "your starting pose" if match.sweep.pose == "current" else match.sweep.pose
            return candidate, (f"You scored this sweep {match.score}/5 in {prior}. "
                               "Only the posture changes. Rate the sweep, excluding setup and return.")
        if not rated:
            return candidate, "Start with a slow lift. Rate the sweep between setup and return."
        if accelerated:
            return candidate, ("Two postures scored 1/5 on this joint. Skip ahead to a harder sweep. "
                               "Rate only the sweep between setup and return.")
        return candidate, "Compare this motion across three arm shapes. Rate the sweep, excluding setup and return."
    return None, "Sequence complete. Review scores or choose a manual comparison."
