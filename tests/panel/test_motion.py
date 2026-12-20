"""Motion page, serial interlock, interruption and ratings without hardware."""

import time
from dataclasses import replace

import numpy as np
from fastapi.testclient import TestClient

from panel import motion
from panel.app import create_app
from panel.runner import Runner


def test_motion_stop_interrupts_only_the_active_trial(tmp_path):
    class DummyRunner(Runner):
        def start(self, spec, values, stream):
            assert spec.id == "shake_probe"
            stub = replace(spec, module="tests.panel.dummy_panel_script")
            return super().start(stub, values, stream)

    runner = DummyRunner(log_dir=tmp_path)
    with TestClient(create_app(runner)) as client:
        page = client.get("/motion")
        assert page.status_code == 200 and "Stop &amp; hold" in page.text
        values = {"execute": "on", "mode": "trial", "profile": "smooth",
                  "sweep-range": "50", "sweep-raw-per-s": "100", "dwell-s": "1.2"}
        url = "/api/run/shake_probe"
        assert client.post(url, json={"values": values}).status_code == 409
        body = {"values": values, "confirm_hardware": True}
        run_id = client.post(url, json=body).json()["run_id"]
        run = runner.get(run_id)
        assert "--execute" in run.argv
        assert client.post(url, json=body).status_code == 409
        deadline = time.monotonic() + 5
        while "READY" not in run.lines_since(0)[0]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert client.post("/api/stop/" + run_id).json()["stop_requested"]
        assert run.proc.wait(timeout=5) == 0


def test_trial_score_and_trace_are_tied_to_the_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "ROOT", tmp_path)
    name = "probe_shoulder_pan_trial_1234567890.csv"
    with (tmp_path / name).open("w") as f:
        f.write("# profile=smooth stopped=0 sweep_range=50 sweep_raw_per_s=100 kp=8 accel=40\n")
        f.write("t_s,target_raw,pos_raw,speed_raw\n")
        for t in np.arange(0, 3, 0.001):
            target = 2000 if t < 0.1 else 2050 if t < 1.5 else 1950
            pos = target + int(0.6 < t < 0.7)
            f.write(f"{t},{target},{pos},0\n")
    with TestClient(create_app()) as client:
        data, = client.get("/api/motion").json()
        assert data["score"] is None and data["file"] == name
        assert len(data["trace"]) == 600
        assert 0.08 < data["wobble"] < 0.09
        url = f"/api/motion/{name}/rate"
        assert client.post(url, json={"score": 6}).status_code == 422
        assert client.post(url, json={"score": 3}).status_code == 200
        assert client.get("/api/motion").json()[0]["score"] == 3
        assert client.post("/api/motion/other.csv/rate", json={"score": 1}).status_code == 404


def test_guided_trials_reach_each_joint_and_posture_without_looping():
    from panel.trial_plan import Observation, sequence, recommend

    for score in (1, 2):
        history = []
        for _ in range(80):
            sweep, _ = recommend(history)
            if sweep is None:
                break
            history.insert(0, Observation(sweep, score, False))
        assert sweep is None
        expected = [s for s, _ in sequence([])]
        if score == 2:
            assert [o.sweep for o in reversed(history)] == expected
        else:
            assert len(history) < len(expected)
            assert {(o.sweep.joint, o.sweep.pose) for o in history} == {
                (s.joint, s.pose) for s in expected}
            for joint in {s.joint for s in expected}:
                hardest = [s for s in expected if s.joint == joint][-3:]
                assert set(hardest) <= {o.sweep for o in history}
        assert len({o.sweep for o in history}) == len(history)


def test_two_clean_shapes_skip_past_clean_pan_baseline_then_compare_reaches():
    from panel.trial_plan import Observation, Sweep, recommend

    mid = Sweep("shoulder_pan", "mid", 200, 250)
    history = [Observation(replace(mid, pose="upright"), 1, False),
               Observation(mid, 1, False),
               Observation(Sweep("shoulder_pan", "current", 320, 500), 1, False)]
    fast, reason = recommend(history)
    assert fast == Sweep("shoulder_pan", "upright", 320, 650)
    assert "1/5" in reason
    extended = replace(fast, pose="extended")
    history.insert(0, Observation(fast, 1, False))
    assert recommend(history)[0] == extended
    for score in (1, 2, 3, 5):
        trial, _ = recommend([Observation(extended, score, False), *history])
        if score == 1:
            assert trial == replace(extended, amplitude=400)
        if score == 2:
            assert trial == replace(extended, pose="mid")
        if score == 3:
            assert trial == replace(extended, profile="smooth")
        if score == 5:
            assert trial == replace(extended, amplitude=160)


def test_promotion_needs_distinct_shapes_and_no_wobble_in_the_group():
    from panel.trial_plan import Observation, Sweep, recommend

    mid = Sweep("shoulder_lift", "mid", 80, 150)
    upright = replace(mid, pose="upright")
    one = Observation(mid, 1, False)
    assert recommend([one, one])[0] == upright
    for score in (2, 3, 5):
        history = [one, Observation(upright, score, False)]
        assert recommend(history)[0] == replace(mid, pose="extended")


def test_encoder_peak_uses_timed_window_even_with_uneven_reads(tmp_path):
    from src.control.units import raw_units_to_rad

    path = tmp_path / "probe_shoulder_pan_trial_1234567890.csv"
    path.write_text(
        "# profile=triangle stopped=0 sweep_range=50 sweep_raw_per_s=400 kp=8 accel=40\n"
        "t_s,target_raw,pos_raw,speed_raw\n0,1000,1000,0\n0.03,988,994,0\n"
        "0.09,964,982,0\n0.12,952,976,0\n")
    result = motion.review(path, False)
    assert np.isclose(result["encoder_speed"], np.degrees(raw_units_to_rad(200)))


def test_feedback_changes_one_setting_and_does_not_repeat_a_bad_trial():
    from dataclasses import replace
    from panel.trial_plan import Observation, Sweep, recommend

    trial = Sweep("shoulder_pan", "current", 100, 100)
    def after(score):
        return recommend([Observation(trial, score, False)])[0]

    assert after(None) is None
    assert after(1) == after(2) != trial
    assert after(3) == replace(trial, profile="smooth")
    assert after(4) == after(5) == replace(trial, amplitude=50)
    history = [Observation(trial, 5, False)]
    for _ in range(10):
        candidate, _ = recommend(history)
        assert candidate != trial
        history.insert(0, Observation(candidate, 1, False))
    interrupted = Observation(trial, 1, True)
    assert recommend([interrupted])[0] is None


def test_repeated_shaking_stops_progression():
    from panel.trial_plan import Observation, recommend
    history = []
    for _ in range(10):
        candidate, _ = recommend(history)
        if candidate is None:
            break
        history.insert(0, Observation(candidate, 5, False))
    assert candidate is None


def test_ratings_follow_newest_joint_across_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "ROOT", tmp_path)
    for joint, stamp in (("wrist_roll", 10), ("shoulder_lift", 11)):
        name = f"probe_{joint}_trial_{stamp}.csv"
        (tmp_path / name).write_text(
            "# pose=current profile=triangle stopped=0 sweep_range=80 sweep_raw_per_s=150 kp=24 accel=40\n"
            "t_s,target_raw,pos_raw,speed_raw\n0,1000,1000,0\n")
    with TestClient(create_app()) as client:
        assert 'id="clear"' not in client.get("/motion").text
        assert client.get("/api/motion").json()[0]["joint"] == "shoulder_lift"
        assert client.post(f"/api/motion/{name}/rate", json={"score": 5}).is_success
        assert client.get("/api/motion/plan").json()["values"]["sweep-raw-per-s"] == "150"
        assert client.post(f"/api/motion/{name}/rate", json={"score": 1}).is_success
        plan = client.get("/api/motion/plan").json()
        assert plan["values"]["sweep-range"] == "80"
        assert plan["values"]["pose"] == "mid"
        assert plan["comparisons"][0]["scores"] == {"current": 1}
        assert not client.get("/api/status").json()["runs"]


def test_shape_changes_before_speed_and_no_repeat_after_recovery():
    from panel.trial_plan import Observation, Sweep, recommend
    history = [Observation(Sweep("shoulder_lift", "current", 80, 150), 2, False)]
    mid, _ = recommend(history)
    assert mid == replace(history[0].sweep, pose="mid")
    history.insert(0, Observation(mid, 2, False))
    upright, _ = recommend(history)
    assert upright == replace(mid, pose="upright")
    history.insert(0, Observation(upright, 3, False))
    smooth, _ = recommend(history)
    assert smooth == replace(upright, profile="smooth")
    history.insert(0, Observation(smooth, 2, False))
    extended, _ = recommend(history)
    assert extended == replace(mid, pose="extended")


def test_lag_without_overshoot_is_not_ringing(tmp_path):
    path = tmp_path / "probe_shoulder_pan_trial_1234567890.csv"
    with path.open("w") as f:
        f.write("# profile=triangle stopped=0 sweep_range=50 sweep_raw_per_s=100 kp=8 accel=40\n")
        f.write("t_s,target_raw,pos_raw,speed_raw\n0,1000,1000,0\n")
        for i, sign in enumerate((1, -1)):
            target = 1000 + sign * 50
            for tick in range(120):
                pos = target - sign * max(0, 40 - tick)
                f.write(f"{1.2*i+0.01*(tick+1)},{target},{pos},0\n")
    result = motion.review(path, False)
    assert result["overshoot"] == 0
    assert result["stop_error"] > 3
    assert result["settle_ms"] == 380
    assert result["wobble"] > 0


def test_lerobot_preview_pairs_the_same_path_and_separates_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "ROOT", tmp_path)
    for stamp, pose in enumerate(("extended", "mid"), 1):
        path = tmp_path / f"probe_shoulder_pan_trial_{stamp}.csv"
        path.write_text(f"# pose={pose} profile=triangle stopped=0 sweep_range=400 "
                        "sweep_raw_per_s=650 kp=8 accel=40\n")
        path.with_suffix(".rating.json").write_text('{"score":1}')
    with TestClient(create_app()) as client:
        url = "/api/motion/plan?tuning=lerobot"
        v = client.get(url).json()["values"]
        assert v["pose"] == "mid" and v["tuning"] == "lerobot"
        assert (v["sweep-range"], v["sweep-raw-per-s"], v["accel"]) == ("400", "650", "254")
        trial = tmp_path / "probe_shoulder_pan_trial_3.csv"
        trial.write_text(path.read_text().replace("kp=8 accel=40", "tuning=lerobot kp=16 accel=254"))
        assert client.get(url).json()["values"] is None
        trial.with_suffix(".rating.json").write_text('{"score":4}')
        plan = client.get(url).json()
        assert plan["values"]["sweep-raw-per-s"] == "650"
        assert plan["values"]["kp"] == "8"
        assert plan["values"]["tuning"] == "lerobot"
        assert plan["comparisons"][0]["scores"] == {"mid": 4}
        assert plan["comparisons"][1]["scores"] == {"mid": 1, "extended": 1}
        trial.with_suffix(".rating.json").write_text('{"score":1}')
        assert client.get(url).json()["values"]["pose"] == "extended"
        assert not client.get("/api/status").json()["runs"]


def test_slow_pan_wobble_returns_to_matched_speed_and_isolates_gain():
    from panel.trial_plan import Observation, Sweep, recommend

    project = Sweep("shoulder_pan", "mid", 400, 650)
    fast = replace(project, accel=254, tuning="lerobot")
    history = [Observation(fast, 3, False), Observation(project, 1, False)]
    for speed, score in [(650, 3), (325, 3), (162, 4), (81, 4)]:
        history.insert(0, Observation(replace(fast, profile="smooth", speed=speed), score, False))

    low, _ = recommend(history, "lerobot")
    assert low == replace(fast, kp=8)
    assert recommend([Observation(low, 4, False), *history], "lerobot")[0] is None
    history.insert(0, Observation(low, 1, False))
    middle, _ = recommend(history, "lerobot")
    assert middle == replace(fast, kp=12)
    history.insert(0, Observation(middle, 3, False))
    for pose in ("upright", "extended"):
        next_trial, _ = recommend(history, "lerobot")
        assert next_trial == replace(low, pose=pose)
        history.insert(0, Observation(next_trial, 1, False))
    assert recommend(history, "lerobot")[0].joint == "elbow_flex"


def test_pan_acceleration_matches_only_poses_with_slight_wobble():
    from panel.trial_plan import Observation, Sweep, recommend

    project = Sweep("shoulder_pan", "mid", 400, 650)
    fast = replace(project, accel=254, tuning="lerobot")
    best = replace(fast, kp=12)
    history = [Observation(replace(best, pose="extended"), 2, False),
               Observation(replace(best, pose="upright"), 1, False),
               Observation(best, 2, False), Observation(replace(fast, kp=8), 2, False),
               Observation(fast, 3, False), Observation(project, 1, False)]
    mid, _ = recommend(history, "lerobot")
    assert mid == replace(best, accel=120)
    assert recommend([Observation(mid, 3, False), *history], "lerobot")[0] is None
    history.insert(0, Observation(mid, 1, False))
    extended, _ = recommend(history, "lerobot")
    assert extended == replace(mid, pose="extended")
    history.insert(0, Observation(extended, 2, False))
    stop, _ = recommend(history, "lerobot")
    assert stop == replace(best, profile="soft_stop", pose="extended")
    history.insert(0, Observation(stop, 1, False))
    for pose in ("mid", "upright", "extended"):
        for joint, amplitude in (("elbow_flex", 220), ("shoulder_lift", 120)):
            sweep, _ = recommend(history, "lerobot")
            assert sweep == Sweep(joint, pose, amplitude, 650, "soft_stop", 254, "lerobot", pan_kp=12)
            assert sweep.gain == 16 and "kp" not in sweep.arguments()
            if joint == "elbow_flex" and pose == "mid":
                assert recommend([Observation(sweep, None, False), *history], "lerobot")[0] is None
                assert recommend([Observation(sweep, 1, True), *history], "lerobot")[0] is None
                assert recommend([Observation(sweep, 3, False), *history], "lerobot")[0] == replace(
                    sweep, profile="smooth")
                assert recommend([Observation(sweep, 4, False), *history], "lerobot")[0].joint == "shoulder_lift"
            history.insert(0, Observation(sweep, 2, False))
    for profile in ("soft_stop", "direct_turns"):
        for pose in ("mid", "upright", "extended"):
            trial, _ = recommend(history, "lerobot")
            assert trial == Sweep("coordinated", pose, 220, 650, profile, 254, "lerobot", pan_kp=12)
            assert trial.arguments()["dwell-s"] == "0"
            history.insert(0, Observation(trial, 1, False, 7))
            assert recommend(history, "lerobot")[0] == trial
            for score, stopped in ((None, False), (1, True), (3, False), (5, False)):
                assert recommend([Observation(trial, score, stopped, 10), *history], "lerobot")[0] is None
            if profile == "soft_stop" and pose == "extended":
                assert recommend([Observation(trial, 2, False, 10), *history], "lerobot")[0] is None
            history.insert(0, Observation(trial, 1, False, 10))
    assert recommend(history, "lerobot")[0] is None


def test_late_motion_counts_final_center_hold_not_earlier_crossings(tmp_path):
    from src.control.units import raw_units_to_rad

    path = tmp_path / "probe_shoulder_pan_trial_1000.csv"
    with path.open("w") as f:
        f.write("# profile=soft_stop stopped=0 sweep_range=400 sweep_raw_per_s=650 kp=12 accel=254\n")
        f.write("t_s,target_raw,pos_raw,speed_raw\n")
        for i, target in enumerate([2000, 2400, 2000, 1600, 2000]):
            for tick in range(120):
                offset = 100 if i == 2 else 7 if i == 4 else 0
                pos = target + (offset if 60 < tick < 70 else 0)
                f.write(f"{1.2*i+0.01*tick},{target},{pos},0\n")
    result = motion.review(path, False)
    assert result["wobble"] == 0
    assert np.isclose(result["late_motion"], np.degrees(raw_units_to_rad(7)))


def test_three_traces_one_rating_and_final_hold(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "ROOT", tmp_path)
    path = tmp_path / "probe_coordinated_trial_1000.csv"
    with path.open("w") as f:
        f.write("# pose=mid tuning=lerobot profile=soft_stop stopped=0 sweep_range=220 policy_hz=15 packet_hz=105 "
                "sweep_raw_per_s=650 kp=16 pan_kp=12 accel=254\n")
        f.write("t_s,pan,lift,elbow,pan_pos,lift_pos,elbow_pos\n")
        for tick in range(250):
            offset = 50 if 10 <= tick < 100 else 0
            error = 8 if 155 <= tick < 160 else 0
            f.write(f"{tick/100},{offset},{-offset},{offset},{offset},{-offset+error},{offset}\n")
    with TestClient(create_app()) as client:
        trial, = client.get("/api/motion").json()
        assert trial["joint"] == "coordinated"
        assert trial["packets_per_tick"] == 7
        assert np.isclose(trial["sample_hz"], 100) and np.isclose(trial["max_gap_ms"], 10)
        axes = trial["channels"]
        assert axes["shoulder_pan"]["late_motion"] == 0
        assert axes["shoulder_lift"]["late_motion"] > 0.6
        assert axes["elbow_flex"]["late_motion"] == 0
        assert all(len(axis["trace"]) == 250 for axis in axes.values())
        assert client.post(f"/api/motion/{path.name}/rate", json={"score": 2}).is_success
        assert client.get("/api/motion").json()[0]["score"] == 2
        new = tmp_path / "probe_coordinated_trial_1001.csv"
        new.write_text(path.read_text().replace("packet_hz=105", "packet_hz=150"))
        assert client.post(f"/api/motion/{new.name}/rate", json={"score": 1}).is_success
        plan = client.get("/api/motion/plan?tuning=lerobot").json()
        assert (plan["packets_per_tick"], plan["packet_hz"]) == (10, 150)
        assert {row["packets_per_tick"]: row["scores"]["mid"] for row in plan["comparisons"]} == {7: 2, 10: 1}
