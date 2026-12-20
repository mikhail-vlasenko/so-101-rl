"use strict";

const search = document.querySelector("#search");
const policies = document.querySelectorAll("#policies a");
const policyLinks = document.querySelectorAll('a[href^="/?policy="]');
const selected = document.querySelector("#policies [aria-current]");
function filteredURL(href) {
  const url = new URL(href);
  const query = search.value.trim();
  if (query) url.searchParams.set("q", query);
  else url.searchParams.delete("q");
  return url;
}

function filterPolicies() {
  const query = search.value.trim().toLowerCase();
  let count = 0;
  for (const link of policies) {
    link.hidden = ![link.querySelector("b"), link.querySelector(".aliases")]
      .some(label => label.textContent.toLowerCase().includes(query));
    if (!link.hidden) count++;
  }
  // Preserve the filter across checkpoint, evaluation and policy navigation.
  for (const link of policyLinks) link.href = filteredURL(link.href);
  document.querySelector("#policy-count").textContent = count;
  document.querySelector("#no-match").hidden = count > 0 || !policies.length;
}

search.oninput = () => {
  filterPolicies();
  history.replaceState(null, "", filteredURL(location.href));
};
search.value = new URLSearchParams(location.search).get("q") || "";
filterPolicies();

function revealPolicy() {
  if (!selected || selected.hidden) return;
  const list = selected.parentElement;
  list.scrollTop = selected.offsetTop - list.offsetTop - (list.clientHeight - selected.offsetHeight) / 2;
  list.scrollLeft = selected.offsetLeft - list.offsetLeft - (list.clientWidth - selected.offsetWidth) / 2;
}
revealPolicy();
window.addEventListener("resize", revealPolicy);

const aliasForm = document.querySelector("#alias-form");
if (aliasForm) aliasForm.onsubmit = async event => {
  event.preventDefault();
  const field = aliasForm.elements.namedItem("aliases");
  const button = aliasForm.querySelector("[type=submit]");
  const message = aliasForm.querySelector("[role=alert]");
  message.textContent = "";
  button.disabled = true;
  try {
    const response = await postJSON("/api/policies/" + encodeURIComponent(aliasForm.dataset.policy) + "/aliases",
                                    {aliases: field.value});
    if (!response.ok) {
      message.textContent = response.data.detail;
      return;
    }
    const names = response.data.aliases;
    field.value = field.defaultValue = names.join(", ");
    selected.querySelector(".aliases").textContent = names.join(" · ");
    document.querySelector(".identity .aliases").textContent = names.join(" · ");
    document.querySelector(".alias-edit").textContent = names.length ? "Edit aliases" : "+ Add alias";
    aliasForm.closest("dialog").close();
    filterPolicies();
  } finally {
    button.disabled = false;
  }
};
if (aliasForm) aliasForm.closest("dialog").onclose = () => aliasForm.reset();

const checkpoint = document.querySelector("#checkpoint");
if (checkpoint) checkpoint.onchange = () => {
  const url = new URL(selected.href);
  url.searchParams.set("checkpoint", checkpoint.value);
  location.assign(url);
};

for (const button of document.querySelectorAll("[data-open]")) {
  button.onclick = () => document.getElementById(button.dataset.open).showModal();
}
for (const form of document.querySelectorAll(".policy-form")) {
  const recipe = form.elements.namedItem("recipe");
  if (recipe) {
    const starts = form.elements.namedItem("lift.start");
    const curriculum = form.querySelector("#curriculum");
    const narrow = form.elements.namedItem("lift.reward.narrow");
    const update = () => {
      const machine = recipe.value === "sponge_machine";
      const field = form.querySelector("[data-machine]");
      field.hidden = field.querySelector("select").disabled = !machine;
      for (const key of ["dr", "latency", "lift.dynamics.scale"]) form.elements.namedItem(key).disabled = machine;
      starts.disabled = Boolean(recipe.value);
      for (const reward of form.querySelectorAll('[name^="lift.reward."]')) reward.disabled = machine;
      narrow.disabled = machine || !recipe.value;
      curriculum.hidden = curriculum.querySelector("fieldset").disabled =
        machine || ["drawer", "curious"].includes(recipe.value) || (!starts.disabled && starts.value === "close");
    };
    recipe.onchange = starts.onchange = update;
    update();
  }
  const nominal = form.elements.namedItem("nominal");
  if (nominal) nominal.onchange = () => {
    for (const key of ["latency", "lift.dr.scale", "lift.dynamics.scale"]) {
      form.elements.namedItem(key).disabled = Boolean(nominal.value);
    }
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(form));
    const action = form.dataset.action;
    if (action === "train") values.run = form.dataset.root + "/" + values.run;
    await startJob(action, { values }, form.querySelector("[type=submit]"), form.querySelector(".form-error"));
  };
}
const render = document.querySelector("#render");
if (render) render.onclick = () => startJob("video", {values: {folder: render.dataset.folder}}, render);

function replay(view) {
  const sample = view.querySelector("#sample");
  const seek = view.querySelector("#seek");
  const play = view.querySelector("#play");
  const video = document.querySelector("video");
  const toggle = document.querySelector("#switch");
  const canvases = view.querySelectorAll("canvas");
  let image, timer;

  function pause() {
    clearInterval(timer);
    timer = null;
    play.textContent = "Play";
  }

  function draw() {
    const t = Number(seek.value);
    view.querySelector("#tick").textContent = t + " / " + seek.max;
    canvases.forEach((canvas, i) => {
      const n = canvas.width;
      canvas.getContext("2d").drawImage(image, i*n, t*n, n, n, 0, 0, n, n);
    });
  }

  async function load() {
    pause();
    play.disabled = sample.disabled = seek.disabled = true;
    const label = view.querySelector("#trial-id");
    label.textContent = "Loading…";
    const response = await fetch(view.dataset.url + "/" + (sample.value || 0));
    if (!response.ok) {
      label.textContent = (await response.json()).detail;
      return;
    }
    const count = Number(response.headers.get("X-Count"));
    const outcomes = JSON.parse(response.headers.get("X-Outcomes"));
    if (!sample.length) {
      for (let i = 0; i < count; i++) sample.add(new Option(i+1, i));
    }
    label.textContent = "Start #" + response.headers.get("X-Trial");
    seek.max = Number(response.headers.get("X-Ticks")) - 1;
    seek.value = 0;
    image?.close();
    image = await createImageBitmap(await response.blob());
    canvases.forEach((canvas, i) => {
      canvas.width = canvas.height = image.width / canvases.length;
      canvas.nextElementSibling.textContent = outcomes[i] ? "Success" : "Missed";
    });
    draw();
    play.disabled = sample.disabled = seek.disabled = false;
  }

  sample.onchange = load;
  seek.oninput = draw;
  play.onclick = () => {
    if (timer) return pause();
    if (seek.value === seek.max) seek.value = 0;
    play.textContent = "Pause";
    timer = setInterval(() => {
      seek.stepUp();
      draw();
      if (seek.value === seek.max) pause();
    }, 1000 / 15);
  };
  if (toggle) toggle.onclick = () => {
    pause();
    video.pause();
    video.hidden = !video.hidden;
    view.hidden = !view.hidden;
    toggle.textContent = view.hidden ? "Wrist RGB" : "Video";
    if (!view.hidden && !image) load();
  };
  if (!view.hidden) load();
}
const rgb = document.querySelector("#rgb");
if (rgb) replay(rgb);
