"use strict";

const el = id => document.getElementById(id);
const elements = {
  examples: el("examples"), edits: el("edits"), prompt: el("prompt"), camera: el("camera"),
  cameraField: el("camera-field"), title: el("scene-title"), source: el("scene-source"),
  play: el("play"), scrub: el("timeline"), time: el("time"), status: el("status"),
};
const before = el("original");
const after = el("edited");
const videos = [before, after];
let cases = [];
let selected = 0;
let edit = 0;
let view = 0;
let loadId = 0;
let duration = 0;
let error = false;

function pause() {
  for (const video of videos) video.pause();
  elements.play.textContent = "Play both";
}

function jump(time) {
  const next = Math.min(Math.max(0, time), duration);
  for (const video of videos) video.currentTime = next;
  elements.scrub.value = next;
  elements.time.value = next.toFixed(1) + " / " + duration.toFixed(1) + " s";
}

function updateClock() {
  if (!duration) return;
  const time = Math.min(before.currentTime, duration);
  elements.scrub.value = time;
  elements.time.value = time.toFixed(1) + " / " + duration.toFixed(1) + " s";
  if (!before.paused && Math.abs(time - after.currentTime) > 0.15) after.currentTime = time;
}

function chooseMedia() {
  const token = ++loadId;
  pause();
  duration = 0;
  error = false;
  elements.scrub.value = "0";
  elements.time.value = "0.0 / 0.0 s";
  elements.play.disabled = elements.scrub.disabled = true;
  elements.status.textContent = "Loading clips…";
  const editing = cases[selected].edits[edit];
  const pair = editing.views[view];
  for (const [i, video] of videos.entries()) {
    video.onloadedmetadata = () => {
      if (token !== loadId || error || !videos.every(v => Number.isFinite(v.duration) && v.duration > 0)) return;
      duration = Math.min(...videos.map(v => v.duration));
      elements.scrub.max = duration;
      elements.scrub.disabled = elements.play.disabled = false;
      elements.status.textContent = editing.note;
      updateClock();
    };
    video.onerror = () => {
      if (token !== loadId) return;
      error = true;
      pause();
      elements.play.disabled = elements.scrub.disabled = true;
      elements.status.textContent = "A clip failed to load. Choose another example or reload the page.";
    };
    video.src = i === 0 ? pair.before : pair.after;
    video.load();
  }
}

function syncPressed(parent, current) {
  Array.from(parent.children).forEach((button, idx) => {
    button.setAttribute("aria-pressed", String(idx === current));
  });
}

function chooseEdit(index) {
  edit = index;
  const editing = cases[selected].edits[edit];
  view = Math.min(view, editing.views.length - 1);
  syncPressed(elements.edits, edit);
  elements.prompt.textContent = "“" + editing.prompt + "”";
  elements.camera.replaceChildren(...editing.views.map((camera, index) => new Option(camera.label, index)));
  elements.camera.value = String(view);
  elements.cameraField.hidden = editing.views.length < 2;
  chooseMedia();
}

function chooseCase(index) {
  selected = index;
  view = 0;
  const item = cases[index];
  syncPressed(elements.examples, index);
  elements.title.textContent = item.title;
  elements.source.textContent = item.source;
  elements.edits.replaceChildren(...item.edits.map((editing, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = editing.label;
    button.addEventListener("click", () => chooseEdit(i));
    return button;
  }));
  chooseEdit(0);
}

elements.camera.addEventListener("change", () => {
  view = Number(elements.camera.value);
  chooseMedia();
});
elements.play.addEventListener("click", async () => {
  if (!before.paused) {
    pause();
    return;
  }
  const token = loadId;
  if (before.currentTime >= duration - 0.05) jump(0);
  else after.currentTime = before.currentTime;
  try {
    await Promise.all(videos.map(video => video.play()));
    if (token === loadId && !before.paused) elements.play.textContent = "Pause both";
  } catch {
    if (token === loadId) {
      pause();
      elements.status.textContent = "Playback could not start. Try playing the clips again.";
    }
  }
});
elements.scrub.addEventListener("input", () => jump(Number(elements.scrub.value)));
before.addEventListener("timeupdate", updateClock);
for (const video of videos) video.addEventListener("ended", pause);

fetch("./examples.json").then(response => {
  if (!response.ok) throw new Error("Missing example catalog");
  return response.json();
}).then(data => {
  cases = data.cases;
  elements.examples.replaceChildren(...cases.map((item, i) => {
    const button = document.createElement("button");
    const image = document.createElement("img");
    const name = document.createElement("span");
    button.type = "button";
    button.className = "example";
    image.src = item.poster;
    image.alt = "";
    name.textContent = item.title;
    button.append(image, name);
    button.addEventListener("click", () => chooseCase(i));
    return button;
  }));
  chooseCase(0);
}).catch(() => {
  elements.title.textContent = "Examples unavailable";
  elements.status.textContent = "Reload the page to try again.";
});
