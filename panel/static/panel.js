"use strict";

// ---------- shared helpers ----------

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = resp.headers.get("content-type")?.includes("json")
    ? await resp.json() : {detail: await resp.text()};
  return { ok: resp.ok, status: resp.status, data };
}

function showError(message) {
  const box = document.getElementById("error");
  box.querySelector("span").textContent = message;
  box.hidden = false;
  box.querySelector("button").onclick = () => box.hidden = true;
}

window.addEventListener("unhandledrejection", e => showError(e.reason.message));

async function startJob(id, body, button, error) {
  button.disabled = true;
  try {
    const resp = await postJSON("/api/run/" + id, body);
    if (!resp.ok) {
      if (error) error.textContent = resp.data.detail;
      else showError(resp.data.detail);
    } else if (id === "read_qpos" || id === "read_kp") {
      showReading(resp.data.run_id);
    } else {
      location.assign("/run/" + resp.data.run_id);
    }
  } finally {
    button.disabled = false;
  }
}

// Keep the preview in view when checking a hand-positioned arm.
function showReading(runId) {
  const box = document.getElementById("reading");
  const link = box.querySelector("a");
  link.textContent = runId;
  link.href = "/run/" + runId;
  box.hidden = false;
  followLog(runId, box.querySelector("pre"), code => {
    box.querySelector("span").textContent = code === 0 ? "Complete" : "Reading ended · " + exitLabel(code);
  });
  box.querySelector("span").textContent = "Reading…";
}

function followLog(runId, log, done, onLine) {
  log.textContent = "";
  const source = new EventSource("/api/logs/" + runId);
  source.onmessage = event => {
    if (!log.isConnected) return source.close();
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    const line = JSON.parse(event.data);
    log.append(line + "\n");
    if (onLine) onLine(line);
    if (atBottom) log.scrollTop = log.scrollHeight;
  };
  source.addEventListener("done", event => {
    source.close();
    done(JSON.parse(event.data));
  });
}

async function stopJob(id) {
  const resp = await postJSON("/api/stop/" + id, {});
  if (!resp.ok) showError(resp.data.detail);
  else refreshStatus();
}

function fmtUptime(seconds) {
  if (seconds == null) return "";
  const s = Math.floor(seconds);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m${s % 60}s`;
  return `${Math.floor(s / 3600)}h${Math.floor((s % 3600) / 60)}m`;
}

// ---------- form-field persistence ----------
//
// Hardware execution permission is per launch, even with older saved settings.

function fieldValue(el) {
  return el.type === "checkbox" ? el.checked : el.value;
}

function applyValue(el, value) {
  if (el.type === "checkbox") el.checked = Boolean(value);
  else el.value = value;
}

async function initSettings() {
  const containers = document.querySelectorAll("[data-persist]");
  const resetBtn = document.getElementById("reset-settings");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      if (!confirm("Clear all saved form settings?")) return;
      await postJSON("/api/settings/reset", {});
      window.location.reload();
    });
  }
  if (!containers.length) return;
  const resp = await fetch("/api/settings");
  const saved = resp.ok ? await resp.json() : {};
  for (const container of containers) {
    const scope = container.dataset.persist;
    const scopeSaved = saved[scope] || {};
    for (const el of container.querySelectorAll("[name]")) {
      if (el.name === "execute" || el.name === "live") {
        el.checked = false;
        continue;
      }
      if (el.name in scopeSaved) applyValue(el, scopeSaved[el.name]);
      el.addEventListener("change", () => {
        postJSON("/api/settings", { scope, field: el.name, value: fieldValue(el) });
      });
    }
  }
}

// ---------- script launch cards ----------

function collectValues(card) {
  const values = {};
  for (const el of card.querySelectorAll("form [name]")) {
    if (el.name === "__stream__") continue;
    values[el.name] = el.type === "checkbox" ? (el.checked ? "on" : "") : el.value;
  }
  return values;
}

async function launchScript(card) {
  const specId = card.dataset.specId;
  const streamBox = card.querySelector('[name="__stream__"]');
  const body = {
    values: collectValues(card),
    stream: streamBox ? streamBox.checked : false,
  };
  if (card.dataset.hardware === "1" && (specId !== "wrist_rollout" || body.values.live)) {
    const port = body.values.port || card.querySelector('[name="port"]').placeholder;
    const values = body.values;
    let mode = card.querySelector(".description").textContent;
    if (specId === "wrist_rollout") {
      mode = [
        "LIVE POLICY · ENABLE TORQUE",
        `${values.run} · ${values.checkpoint || "final.pt"}`,
        `Camera ${values.camera} · ${values.prompt || "Single task"}`,
        `${values.park ? "Fold" : "Hold"} after completion · Torque stays on`,
      ].join("\n");
    } else if (specId === "release_torque" && values.execute) {
      mode = "RELEASE TORQUE — all joints will go limp. Is the arm supported?";
    } else if ("execute" in values) {
      mode = values.execute ? "POWERED MOTION" : "Dry run";
    }
    if (!confirm(card.querySelector("h2").textContent + " · " + port + "\n" + mode +
                 "\nThis tool can change servo torque. Continue?")) return;
    body.confirm_hardware = true;
    const execute = card.querySelector('[name="execute"], [name="live"]');
    if (execute) execute.checked = false;
  }
  await startJob(specId, body, card.querySelector(".launch-btn"));
}

function initScriptCards() {
  const record = document.getElementById("sysid-start");
  if (record) {
    const preview = document.getElementById("sysid-preview");
    let starting = false;
    document.addEventListener("panel-status", event => {
      preview.disabled = record.disabled = starting || !!event.detail.holders.serial;
    });
    for (const button of [preview, record]) {
      button.onclick = async () => {
        starting = preview.disabled = record.disabled = true;
        const values = {all: "on", tuning: "motion", execute: button === record ? "on" : ""};
        try {
          await startJob("sysid_record", {values, confirm_hardware: true}, button);
        } finally {
          starting = false;
          await refreshStatus();
        }
      };
    }
  }
  for (const card of document.querySelectorAll(".script-card")) {
    card.querySelector(".launch-btn").addEventListener("click", () => launchScript(card));
  }
}

// ---------- dashboard ----------

function exitLabel(code) {
  return code === null ? "exit unknown" : "exit " + code;
}

function drawRuns(runs) {
  const table = document.getElementById("runs-table");
  if (!table) return;
  const tbody = table.querySelector("tbody");

  if (!runs.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted">No jobs yet. Start training or evaluate a policy from the library.</td></tr>';
    return;
  }
  tbody.replaceChildren(...runs.map((r) => {
    const tr = document.createElement("tr");
    const status = r.running
      ? (r.stop_requested ? "stopping…" : "running")
      : exitLabel(r.returncode);
    tr.innerHTML = `
      <td><a href="/run/${r.run_id}">${r.run_id}</a> <span class="muted">${r.title}</span></td>
      <td>${new Date(r.started_at * 1000).toLocaleString()}</td>
      <td><span class="badge ${r.running ? "running" : "done"}">${status}</span></td>
      <td>${fmtUptime(r.uptime_s)}</td>
      <td>${r.running && r.stream_port ? `<a href="http://${location.hostname}:${r.stream_port}/stream" target="_blank">:${r.stream_port}</a>` : ""}</td>
      <td></td>`;
    if (r.policy) {
      const link = document.createElement("a");
      link.href = r.policy_url;
      link.textContent = " · " + r.policy;
      tr.firstElementChild.append(link);
    }
    if (r.running) {
      const btn = document.createElement("button");
      btn.className = "danger";
      btn.textContent = "Stop";
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        await stopJob(r.run_id);
      });
      tr.lastElementChild.appendChild(btn);
    }
    return tr;
  }));
}

async function refreshStatus() {
  const history = document.getElementById("runs-table");
  const response = await fetch(history ? "/api/status" : "/api/status?live_only=true");
  if (!response.ok) throw new Error("Cannot read panel status");
  const status = await response.json();
  drawRuns(status.runs);
  const live = status.runs.filter(r => r.running);
  const count = document.getElementById("run-count");
  count.hidden = !live.length;
  count.textContent = live.length;
  for (const key of ["serial", "camera"]) {
    const el = document.getElementById(key + "-status");
    el.textContent = (key === "serial" ? "Serial" : "Camera") + (status.holders[key] ? " busy" : " idle");
    el.title = status.holders[key] || "Unclaimed by this panel. Device connection unknown.";
    el.classList.toggle("busy", !!status.holders[key]);
  }
  const arm = live.find(r => r.hardware);
  const stop = document.getElementById("stop-arm");
  stop.hidden = !arm;
  if (arm) {
    stop.disabled = arm.stop_requested;
    stop.textContent = arm.stop_requested ? "Stopping…" : "Stop arm job";
    stop.onclick = () => stopJob(arm.run_id);
  }
  updatePreview(status);
  document.dispatchEvent(new CustomEvent("panel-status", {detail:status}));
}

// ---------- run page ----------

function initRunPage() {
  const view = document.getElementById("run-view");
  if (!view) return;
  const runId = view.dataset.runId;
  const log = document.getElementById("log");
  const statusBadge = document.getElementById("run-status");
  const stopBtn = document.getElementById("stop-btn");
  const restartBtn = document.getElementById("restart-btn");

  // Only rendered while the run is alive (see run.html); stop retrying and
  // hide it the moment the run finishes — the script's streamer dies with it.
  const img = document.getElementById("sim-stream");
  let streamActive = img !== null;
  if (img) {
    const src = `http://${location.hostname}:${view.dataset.streamPort}/stream`;
    // The script 503s until its first frame; retry until the stream is up.
    const tryLoad = () => {
      img.src = `${src}?t=${Date.now()}`;
    };
    img.addEventListener("error", () => {
      if (streamActive) setTimeout(tryLoad, 1000);
    });
    tryLoad();
  }

  function endStream() {
    streamActive = false;
    const wrap = document.getElementById("stream-wrap");
    if (wrap) wrap.classList.add("hidden");
  }

  const wrist = document.getElementById("wrist");
  const switchForm = document.getElementById("wrist-switch");
  switchForm?.addEventListener("submit", async event => {
    event.preventDefault();
    const text = switchForm.querySelector("input").value.trim();
    if (!text || !confirm("Change powered motion to “" + text + "”?")) return;
    const result = await postJSON("/api/prompt/" + runId, {text, confirm_hardware: true});
    if (!result.ok) showError(result.data.detail);
    else switchForm.reset();
  });

  function showWrist(line) {
    if (!wrist || !line.startsWith("WRIST ")) return;
    const status = JSON.parse(line.slice(6));
    const meter = document.getElementById("wrist-meter");
    meter.hidden = status.done_prob === null;
    meter.value = status.done_prob ?? 0;
    document.getElementById("wrist-prob").textContent = meter.hidden
      ? "Unavailable" : (100 * meter.value).toFixed(1) + "%";
    document.getElementById("wrist-done").hidden = !status.done_latched;
    document.getElementById("wrist-prompt").textContent =
      "Tick " + status.tick + " · " + (status.prompt || "Single task");
  }

  followLog(runId, log, code => {
    if (switchForm) switchForm.hidden = true;
    endStream();
    statusBadge.textContent = exitLabel(code);
    statusBadge.classList.remove("running");
    statusBadge.classList.add("done");
    stopBtn.disabled = true;
    if (restartBtn) restartBtn.disabled = code === null;
  }, showWrist);

  stopBtn.addEventListener("click", async () => {
    stopBtn.disabled = true;
    await stopJob(runId);
  });

  // Only enabled once the run has exited (server 409s otherwise).
  restartBtn?.addEventListener("click", async () => {
    const hardware = view.dataset.hardware === "1";
    if (hardware && !confirm("Repeat this hardware action? It can move the arm or release torque.\n" +
                             view.querySelector(".argv").textContent)) return;
    restartBtn.disabled = true;
    const resp = await postJSON(`/api/restart/${runId}`, {confirm_hardware: hardware});
    if (!resp.ok) {
      alert(`Restart failed (${resp.status}): ${resp.data.detail || "unknown error"}`);
      if (restartBtn) restartBtn.disabled = false;
      return;
    }
    window.location.href = `/run/${resp.data.run_id}`;
  });
}

// ---------- camera page ----------

const camera = document.getElementById("camera-view");
const stereo = document.getElementById("camera-start");
let previewMode;

function updatePreview(status) {
  if (!camera) return;
  document.getElementById("camera-error").textContent = status.camera_error || "";
  const mode = status.camera_streaming ? status.camera_mode : null;
  if (mode === previewMode) return;
  previewMode = mode;
  document.getElementById("camera-stream-wrap").hidden = !mode;
  document.getElementById("camera-stop").disabled = !mode;
  document.getElementById("wrist-start").disabled = !!mode;
  if (stereo) stereo.disabled = !!mode;
  for (const img of camera.querySelectorAll("img")) {
    const name = img.dataset.camera;
    const visible = mode && (["wrist", "crop"].includes(name) === (mode === "wrist"));
    img.parentElement.hidden = !visible;
    if (visible) img.src = "/camera/stream/" + name + "?t=" + Date.now();
    else img.removeAttribute("src");
  }
}

async function preview(action, values) {
  const resp = await postJSON("/api/camera/" + action, values);
  if (!resp.ok) showError(resp.data.detail);
  await refreshStatus();
}

if (camera) {
  document.getElementById("wrist-start").onclick = () => {
    const device = document.getElementById("device");
    if (device.reportValidity()) preview("wrist", {device: device.valueAsNumber});
  };
  document.getElementById("camera-stop").onclick = () => preview("stop", {});
  if (stereo) {
    stereo.onclick = () => preview("start", {
      family: document.getElementById("camera-family").value,
      exposure: document.getElementById("camera-exposure").value,
      gain: document.getElementById("camera-gain").value,
    });
    for (const ctrl of ["exposure", "gain"]) {
      document.getElementById("camera-" + ctrl).onchange = e => {
        if (previewMode === "stereo" && e.target.reportValidity()) preview(ctrl, {value: e.target.value});
      };
    }
  }
}

initSettings();
initScriptCards();
initRunPage();
refreshStatus();
setInterval(refreshStatus, 2000);

// Training logs can come from an external experiment session as well as a
// panel job. Refresh only the plot so form edits and video playback survive.
const chart = document.querySelector("[data-track]");
if (chart) {
  async function updateChart() {
    if (document.hidden) return;
    const url = new URL("/wrist/" + encodeURIComponent(chart.dataset.track) + "/progress", location.origin);
    if (chart.dataset.checkpoint) url.searchParams.set("checkpoint", chart.dataset.checkpoint);
    const response = await fetch(url);
    if (response.ok) chart.innerHTML = await response.text();
    else showError((await response.json()).detail);
  }
  updateChart();
  setInterval(updateChart, 5000);
}
