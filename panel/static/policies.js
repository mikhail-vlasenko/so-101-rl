"use strict";

const search = document.querySelector("#search");
search.oninput = () => {
  for (const link of document.querySelectorAll("#policies a")) {
    link.hidden = !link.querySelector("b").textContent.toLowerCase().includes(search.value.trim().toLowerCase());
  }
  document.querySelector("#no-match").hidden = !!document.querySelector("#policies a:not([hidden])");
};

const checkpoint = document.querySelector("#checkpoint");
if (checkpoint) checkpoint.onchange = () => {
  const url = new URL(document.querySelector("#policies [aria-current]").href);
  url.searchParams.set("checkpoint", checkpoint.value);
  location.assign(url);
};

for (const button of document.querySelectorAll("[data-open]")) {
  button.onclick = () => document.getElementById(button.dataset.open).showModal();
}
const method = document.querySelector("#method");
if (method) method.onchange = () => {
  for (const group of method.form.querySelectorAll("[data-method]")) {
    group.hidden = group.disabled = group.dataset.method !== method.value;
  }
};

for (const form of document.querySelectorAll(".policy-form")) {
  const nominal = form.elements.namedItem("nominal");
  if (nominal) nominal.onchange = () => {
    for (const key of ["latency", "lift.dr.scale", "lift.dynamics.scale"]) {
      form.elements.namedItem(key).disabled = Boolean(nominal.value);
    }
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(form));
    const action = form.querySelector("#method")?.value || form.dataset.action;
    if (action !== "eval") values.run = form.dataset.root + "/" + values.run;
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
      canvas.nextElementSibling.textContent = outcomes[i] ? "Lifted" : "Missed";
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
