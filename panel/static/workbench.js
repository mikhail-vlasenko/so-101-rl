"use strict";

(() => {
  const el = id => document.getElementById(id);
  const keys = new Set();
  const labels = {handle:"Touch handle", open:"Open drawer", touch:"Touch object", grasp:"Grip",
    lift:"Lift", carry:"Carry over target", release:"Release", complete:"Complete"};
  let state, tick, paused = false, overhead = false, pending = false, reset = true, failed = false;

  function status() {
    const message = failed ? "Restart to reconnect" : reset ? "Loading scene…" :
      state?.success ? "Task complete" : paused ? "Paused" : "";
    el("mode").textContent = message;
    el("mode").hidden = !message;
    el("pause").textContent = paused ? "Resume" : "Pause";
    el("pause").disabled = failed || reset || !state || state.success;
    el("view").disabled = el("pause").disabled || paused;
    el("goal").disabled = failed || reset;
  }

  function configure(data, index) {
    tick = data.tick_ms;
    el("goal").replaceChildren(...data.goals.map(g => new Option(g)));
    el("goal").selectedIndex = index;
    el("task").textContent = data.goals[index].replaceAll("_", " ");
    el("events").replaceChildren();
    for (const [key, reward] of Object.entries(data.rewards)) {
      const row = document.createElement("div"), amount = document.createElement("span");
      row.id = "earned-" + key;
      amount.textContent = "+" + reward;
      row.append(labels[key], amount);
      el("events").append(row);
    }
    overhead = false;
    el("view").textContent = "Top view";
  }

  function display(data) {
    state = data;
    el("table").src = data.overview;
    el("wrist").src = data.wrist;
    el("height").textContent = data.height + " mm";
    el("gap").textContent = data.gap + " mm";
    el("clock").textContent = data.time.toFixed(1) + " s";
    el("score").textContent = data.score.toFixed(2);
    el("fine").hidden = !data.fine;
    el("pad").textContent = data.connected ? "● DualSense connected" : "Keyboard · waiting for DualSense";
    el("pad").className = data.connected ? "running" : "muted";
    for (const key of data.earned) el("earned-" + key).className = "running";
    status();
  }

  const axis = (pos, neg) => Number(keys.has(pos)) - Number(keys.has(neg));
  function input() {
    return {session:state.session, frame:state.frame, overhead,
      right:axis("KeyD","KeyA"), forward:axis("KeyW","KeyS"), up:axis("ArrowUp","ArrowDown"),
      roll:axis("KeyE","KeyQ"), pitch:axis("ArrowRight","ArrowLeft"), grip:axis("KeyJ","KeyK"),
      vertical:keys.has("KeyT"), fine:keys.has("ShiftLeft") || keys.has("ShiftRight")};
  }

  // Never queue a second motion while waiting for an image. A reset during
  // a request supersedes its response and invalidates the previous session.
  let timer, goalIndex = 0;
  async function pump() {
    clearTimeout(timer);
    if (pending || failed || (!reset && (paused || state?.success))) return;
    pending = true;
    const start = performance.now(), loading = reset, index = goalIndex;
    reset = false;
    try {
      const reply = loading
        ? await postJSON("/api/workbench/reset", {seed:el("seed").valueAsNumber, layout:el("layout").value, goal:index})
        : await postJSON("/api/workbench/step", input());
      if (reset) return;
      if (!reply.ok) throw new Error(typeof reply.data.detail === "string" ? reply.data.detail : "Invalid simulation request");
      if (loading) configure(reply.data, index);
      display(reply.data);
    } catch (error) {
      failed = true;
      showError(error.message);
      status();
    } finally {
      pending = false;
      if (!failed) timer = setTimeout(pump, reset ? 0 : Math.max(0, tick - (performance.now()-start)));
    }
  }

  function restart(index) {
    if (!el("seed").reportValidity()) return;
    goalIndex = index;
    keys.clear();
    failed = false;
    paused = document.hidden || !document.hasFocus();
    reset = true;
    status();
    pump();
  }
  function pause(value) {
    keys.clear();
    paused = value;
    status();
    if (!paused) pump();
  }
  el("next").onclick = () => { el("seed").stepUp(); restart(0); };
  el("reset").onclick = () => restart(goalIndex);
  el("goal").onchange = e => restart(e.target.selectedIndex);
  el("layout").onchange = () => restart(0);
  el("seed").onchange = () => restart(0);
  el("pause").onclick = () => pause(!paused);
  el("view").onclick = () => {
    overhead = !overhead;
    el("view").textContent = overhead ? "Angle view" : "Top view";
  };
  window.addEventListener("keydown", e => {
    if (e.target.matches("input,select") || e.ctrlKey || e.altKey || e.metaKey) return;
    if (e.code === "Space") {
      e.preventDefault();
      if (!e.repeat) el("pause").click();
    } else if (e.code.startsWith("Arrow") || e.code.startsWith("Shift") ||
               ["KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE","KeyJ","KeyK","KeyT"].includes(e.code)) {
      e.preventDefault();
      if (!paused) keys.add(e.code);
    }
  });
  window.addEventListener("keyup", e => keys.delete(e.code));
  window.addEventListener("blur", () => pause(true));
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(true); });
  restart(0);
})();
