"use strict";

(() => {
  const el = id => document.getElementById(id);
  const form = el("trial");
  const config = document.querySelector(".motion").dataset;
  const degrees = Number(config.degrees);
  const stages = JSON.parse(el("stages").textContent);
  const followup = JSON.parse(el("followup-joints").textContent);
  const name = joint => joint[0].toUpperCase() + joint.slice(1).replaceAll("_", " ");
  const label = t => name(t.joint) + " · " + name(t.pose);
  const field = key => form.elements.namedItem(key);
  const profileName = {triangle:"Constant speed", smooth:"Smooth", soft_stop:"Soft stop",
                       direct_turns:"Direct turns, soft final stop"};
  const tuning = el("tuning");
  const log = el("motion-log");
  let active = null;
  let pending = false;
  let cancel = false;
  let busy = true;
  let latest = null;
  let plan = null;
  let selection = null;
  let updating = true;

  function controls() {
    const locked = !!active || pending || busy || updating;
    el("begin").disabled = el("preview").disabled = locked || !selection;
    form.querySelector("fieldset").disabled = locked;
    tuning.disabled = locked;
    el("halt").disabled = !active && !pending;
    for (const button of el("rate").children) button.disabled = locked || !latest;
  }

  function options(key, raw, suffix) {
    const values = [...new Set(raw)].sort((a,b) => a-b);
    field(key).replaceChildren(...values.map(v => new Option((v*degrees).toFixed(1) + suffix, v)));
  }

  function stageOptions(stage, values) {
    const first = stage.steps[0];
    const amplitude = values ? Number(values["sweep-range"]) : first[0];
    const speed = values ? Number(values["sweep-raw-per-s"]) : first[1];
    options("sweep-range", [50, amplitude, ...stage.steps.map(step => step[0])], "°");
    options("sweep-raw-per-s", [100, speed, ...stage.steps.map(step => step[1])], "°/s");
    field("sweep-range").value = amplitude;
    field("sweep-raw-per-s").value = speed;
  }

  function select(values, reason, guided) {
    selection = values;
    el("guide-mode").textContent = guided ? "Guided" : "Manual";
    el("reason").textContent = reason;
    el("next-move").hidden = !values;
    const joint = stages[field("stage").selectedIndex].joint;
    el("pan-accel-control").hidden = tuning.value !== "lerobot" || joint !== "shoulder_pan";
    el("gain-control").hidden = tuning.value !== "lerobot" ||
      (joint !== "shoulder_pan" && !followup.includes(joint));
    el("route").textContent = "";
    if (values) {
      const travel = (values["sweep-range"] * degrees).toFixed(1);
      const speed = (values["sweep-raw-per-s"] * degrees).toFixed(1);
      const pose = {
        current: "From the starting pose. ",
        open: "First open the elbow by " + Math.abs(config.elbow * degrees).toFixed(1) + "°. ",
        mid: "Move to mid reach (~26 cm from the base). ",
        upright: "Raise the arm close to the base (~13 cm reach). ",
        extended: "Extend the arm to ~33 cm from the base. ",
      }[values.pose];
      el("next-joint").textContent = label(values);
      if (values.joint === "coordinated") {
        const [pan, lift, elbow] = plan.ranges.map(n => (n * degrees).toFixed(1) + "°");
        el("next-range").textContent = plan.packets_per_tick + " packets/tick · " + plan.packet_hz + " Hz";
        el("route").textContent = pose + "Move together through " + plan.turns +
          " turns at up to " + speed + "°/s. Pan ±" + pan + ", lift ±" + lift + ", elbow ±" + elbow +
          ". " + profileName[values.profile] + " · P " + values["pan-kp"] + "/" + tuning.dataset.kp + "/" + tuning.dataset.kp +
          " · accel " + values.accel + ". Hold center for " + plan.hold_s + " s, then return to start.";
        controls();
        return;
      }
      el("next-range").textContent = "±" + travel + "°  ·  " + speed + "°/s target";
      el("route").textContent = pose + "Sweep +" + travel + "° → −" + travel + "° → center. " +
        (values.pose === "current" ? "" : "Return to the starting pose. ") +
        profileName[values.profile] +
        (values.kp ? " · pan P " + values.kp :
          values.tuning === "lerobot" ? " · P " + tuning.dataset.kp : "") +
        (values["pan-kp"] ? " · holding pan P " + values["pan-kp"] : "") +
        " · accel " + values.accel + " · " + values["dwell-s"] + " s pauses.";
    }
    controls();
  }

  function guided() {
    const v = plan.values;
    el("accel-control").hidden = tuning.value === "lerobot";
    field("kp").value = v?.kp || v?.["pan-kp"] || "";
    field("pan-accel").value = v?.tuning === "lerobot" ? v.accel : tuning.dataset.accel;
    if (v) {
      field("stage").value = (v.joint === "coordinated" ? "shoulder_pan" : v.joint) + "/" + v.pose;
      field("profile").value = v.profile === "direct_turns" ? "triangle" : v.profile;
      if (v.tuning === "project") field("accel").value = v.accel;
    }
    stageOptions(stages[field("stage").selectedIndex], v);
    select(v, plan.reason, true);
  }

  function manual(event) {
    const stage = stages[field("stage").selectedIndex];
    if (event.target === field("stage")) stageOptions(stage, null);
    const values = Object.fromEntries(new FormData(form));
    delete values.stage;
    values.tuning = tuning.value;
    if (values.kp && values.tuning === "lerobot" && followup.includes(stage.joint))
      values["pan-kp"] = values.kp;
    if (!values.kp || values.tuning !== "lerobot" || stage.joint !== "shoulder_pan") delete values.kp;
    if (values.tuning === "lerobot")
      values.accel = stage.joint === "shoulder_pan" ? values["pan-accel"] : tuning.dataset.accel;
    delete values["pan-accel"];
    select({...values, joint:stage.joint, pose:stage.pose, mode:"trial", "dwell-s":config.dwell},
           "Manual comparison. Your next score will update the guided trial.", false);
  }

  async function history() {
    updating = true;
    controls();
    const [response, next] = await Promise.all([fetch("/api/motion"), fetch("/api/motion/plan?tuning=" + tuning.value)]);
    if (!response.ok || !next.ok) return showError("Could not load trial results. Refresh to retry.");
    const trials = await response.json();
    plan = await next.json();
    latest = trials[0] || null;
    updating = false;
    guided();
    if (!trials.length) return;
    const csv = file => "/files/rollouts/" + encodeURIComponent(file);
    const path = (t, packets) => {
      const pan = t.pan_kp || t["pan-kp"];
      if (t.joint === "coordinated") return "Coordinated · " + profileName[t.profile] +
        (packets ? " · " + packets + " packets/tick" : "") + (t.stopped ? " · stopped" : "");
      return (t.tuning === "lerobot" ? "LeRobot" : "Historical baseline") + " · " + profileName[t.profile] +
        (pan ? " · holding pan P " + pan : "") + (t.stopped ? " · stopped" : "");
    };
    const span = t => t.wobble == null ? "—" : t.wobble.toFixed(2) + "°";
    const peak = t => t.encoder_speed == null ? "—" : t.encoder_speed.toFixed(1) + "°/s";
    el("no-trials").hidden = true;
    el("result").hidden = el("csv").hidden = false;
    el("csv").href = csv(latest.file);
    const angle = n => n == null ? "—" : n.toFixed(2) + "°";
    const picker = el("channel");
    el("channel-picker").hidden = !latest.channels;
    picker.replaceChildren(...Object.keys(latest.channels || {}).map(j => new Option(name(j), j)));
    function showTrace() {
      const data = latest.channels ? latest.channels[picker.value] : latest;
      const axis = latest.channels ? name(picker.value) + " · " + name(data.pose) : label(data);
      el("last-settings").textContent = axis + " · " + path(data, latest.packets_per_tick) + (latest.channels ? " · max " : " · ±") + data.amplitude.toFixed(1) +
        "° · " + data.speed.toFixed(1) + (latest.channels ? "°/s route target" : "°/s target") +
        " · P " + data.kp + " · accel " + data.accel +
        (latest.sample_hz ? " · " + latest.sample_hz.toFixed(1) + " Hz measured · longest gap " +
          latest.max_gap_ms.toFixed(1) + " ms" : "");
      el("encoder-speed").textContent = peak(data);
      const points = data.trace;
      const end = points.at(-1)[0];
      const scale = Math.max(1, ...points.flatMap(p => [Math.abs(p[1]), Math.abs(p[2])]));
      el("trace").querySelectorAll("polyline").forEach((line, i) => {
        line.setAttribute("points", points.map(p =>
          [5 + 470 * p[0] / (end || 1), 89 - 76 * p[i+1] / scale].join(",")).join(" "));
      });
      el("seconds").textContent = end.toFixed(1) + " s";
      el("rms").textContent = data.error.toFixed(2) + "°";
      el("stop-error").textContent = angle(data.stop_error);
      el("late-motion").textContent = angle(data.late_motion);
      el("overshoot").textContent = angle(data.overshoot);
      el("settle").textContent = data.settle_ms == null ? "—" : data.settle_ms + " ms";
    }
    picker.onchange = showTrace;
    showTrace();
    el("comparisons").replaceChildren(...plan.comparisons.map(({values:v, gain, scores, packets_per_tick}) => {
      const row = document.createElement("tr");
      const combined = v.joint === "coordinated";
      const range = combined ? plan.ranges.map(n => (n * degrees).toFixed(1) + "°").join(" / ")
                             : "±" + (v["sweep-range"]*degrees).toFixed(1) + "°";
      for (const value of [name(v.joint), range,
                           (v["sweep-raw-per-s"]*degrees).toFixed(1) + "°/s", path(v, packets_per_tick), v.accel, combined ? [v["pan-kp"], gain, gain].join("/") : gain])
        row.insertCell().textContent = value;
      for (const pose of ["current", ...plan.poses]) {
        const cell = row.insertCell();
        cell.textContent = scores[pose] ? scores[pose] + "/5" : "—";
        cell.className = !scores[pose] ? "muted" : scores[pose] < 3 ? "running" : "notice";
      }
      return row;
    }));
    for (const button of el("rate").children) {
      button.setAttribute("aria-pressed", Number(button.textContent) === latest.score);
    }
    el("rating-state").textContent = latest.score ? "Saved · " + latest.score + "/5" : "";
    const recent = trials.flatMap(t => t.channels ?
      Object.entries(t.channels).map(([joint, channel]) => ({...channel, axis:joint, packets_per_tick:t.packets_per_tick})) : [t]);
    el("history").replaceChildren(...recent.map(t => {
      const row = document.createElement("tr");
      const link = document.createElement("a");
      link.href = csv(t.file);
      const stamp = Number(t.file.split("_").at(-1).split(".")[0]);
      link.textContent = new Date(stamp * 1000).toLocaleString();
      row.insertCell().append(link);
      for (const value of [t.axis ? name(t.axis) + " · " + name(t.pose) : label(t), path(t, t.packets_per_tick),
                            (t.axis ? "max " : "±") + t.amplitude.toFixed(1)+"°", t.speed.toFixed(1)+"°/s",
                            peak(t), t.accel, t.kp, t.error.toFixed(2)+"°", span(t), angle(t.late_motion), t.score || "—"]) {
        row.insertCell().textContent = value;
      }
      return row;
    }));
  }

  el("rate").onclick = async event => {
    if (!latest || event.target.tagName !== "BUTTON") return;
    updating = true;
    controls();
    const result = await postJSON("/api/motion/" + latest.file + "/rate",
                                  {score:Number(event.target.textContent)});
    if (!result.ok) {
      updating = false;
      controls();
      return showError(result.data.detail);
    }
    await history();
  };

  function attach(id, powered) {
    active = id;
    el("diagnostics").hidden = el("open-run").hidden = false;
    el("diagnostics").open = false;
    el("open-run").href = "/run/" + id;
    el("motion-state").textContent = powered ? "Trial in progress · keep clear" : "Checking path…";
    controls();
    followLog(id, log, code => {
      active = null;
      el("diagnostics").open = code !== 0;
      const stopped = cancel || log.textContent.includes("Stopped");
      el("motion-state").textContent = code !== 0
        ? "Run ended early. Check the log and torque status."
        : stopped ? "Stopped. Check the hold status in the log."
        : powered ? "Trial complete · rate the shake to choose the next move" : "Path check passed · torque unchanged";
      cancel = false;
      controls();
      if (powered) history();
      refreshStatus();
    }, line => {
      if (cancel || !powered) return;
      if (line === "Setting posture") el("motion-state").textContent = "Moving into posture…";
      if (line === "Recording") el("motion-state").textContent = "Watch now · rate this sweep";
      if (line === "Returning to start") el("motion-state").textContent = "Returning to start…";
    });
  }

  async function stop() {
    cancel = true;
    el("motion-state").textContent = "Stop requested…";
    if (active) {
      const result = await postJSON("/api/stop/" + active, {});
      if (!result.ok) showError("Stop was not confirmed. " + result.data.detail);
    }
  }

  async function launch(powered) {
    if (pending || active || busy || updating || !selection) return;
    const values = {...selection, execute:powered ? "on" : ""};
    pending = true;
    cancel = false;
    el("motion-state").textContent = "Starting…";
    controls();
    try {
      const resp = await postJSON("/api/run/shake_probe", {values, confirm_hardware:true});
      if (!resp.ok) {
        el("motion-state").textContent = "Could not start trial.";
        return showError(resp.data.detail);
      }
      attach(resp.data.run_id, powered);
      if (cancel) await stop();
    } finally {
      pending = false;
      controls();
    }
  }

  el("halt").onclick = stop;
  el("begin").onclick = () => launch(true);
  el("preview").onclick = () => launch(false);
  el("guided").onclick = guided;
  tuning.onchange = history;
  form.querySelector("fieldset").onchange = manual;
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !event.repeat && (active || pending)) stop();
  });
  document.addEventListener("panel-status", event => {
    const status = event.detail;
    busy = !!status.holders.serial;
    if (!active && !pending) {
      const run = status.runs.find(r => r.running && r.spec_id === "shake_probe");
      if (run) attach(run.run_id, run.argv.includes("--execute"));
      else if (busy) el("motion-state").textContent = "Serial port in use";
      else if (["Serial port in use", "Checking panel…"].includes(el("motion-state").textContent))
        el("motion-state").textContent = "Idle · Start runs one trial";
    }
    controls();
  });
  history();
  refreshStatus();
})();
