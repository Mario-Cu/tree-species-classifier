import { LEAVES } from "./leaves.js";
import { evidenceFor, fit, percent, shares, verdict } from "./reading.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const canvas = $("photo");
const frame = $("window");
const info = await (await fetch("demo.json")).json();
const { species, size, samples } = info;

// The page works in "stage units": 1200 wide, whatever the size on screen.
const W = 1200;
const H = 900;
const LEAST = 130;
canvas.width = W;
canvas.height = H;
const ctx = canvas.getContext("2d");

let photo = null; // { image, blue, box }
let square = { x: 300, y: 150, side: 600 };
let answer = null; // { first, evidence, side, square }
let ready = false;
let busy = false;
let waiting = false;
let serial = 0;
let asked = null; // what the network is looking at now

/* ---------- leaves ---------- */

const NS = "http://www.w3.org/2000/svg";
const LOW = 140; // bottom and height of the drawings, see scripts/draw_leaves.py
const rows = species.map((s) => {
  const li = document.createElement("li");
  const { outline, veins } = LEAVES[s.key];
  li.innerHTML = `<svg xmlns="${NS}" viewBox="0 0 100 ${LOW}" aria-hidden="true">
    <defs><clipPath id="c-${s.key}"><path d="${outline}"/></clipPath>
    <clipPath id="f-${s.key}"><rect class="fill" x="-10" y="0" width="120" height="${LOW}"/></clipPath></defs>
    <path class="veins" d="${veins}"/>
    <g clip-path="url(#c-${s.key})"><rect class="fill" x="-10" y="0" width="120" height="${LOW}"/></g>
    <g clip-path="url(#f-${s.key})"><path class="veins-on" d="${veins}"/></g>
    <path class="outline" d="${outline}"/></svg>
    <span class="name"></span><span class="share"></span>`;
  li.querySelector(".name").textContent = s.name;
  $("leaves").append(li);
  return { li, share: li.querySelector(".share"), fills: li.querySelectorAll(".fill") };
});

function fill(values, first) {
  rows.forEach(({ li, share, fills }, i) => {
    share.textContent = values ? percent(values[i]) : "";
    li.classList.toggle("first", i === first);
    // Leaves run from 8 (tip) to 118 (stalk).
    const level = 118 - 110 * (values ? values[i] : 0);
    for (const f of fills) f.style.transform = `translateY(${level}px)`;
  });
}
fill(null, -1);

/* ---------- photo ---------- */

function show(image) {
  const scale = Math.min(W / image.width, H / image.height);
  const box = { w: image.width * scale, h: image.height * scale };
  box.x = (W - box.w) / 2;
  box.y = (H - box.h) / 2;

  // A blue print of the photo: dark is Prussian blue, light is paper.
  const blue = new OffscreenCanvas(W, H);
  const b = blue.getContext("2d", { willReadFrequently: true });
  b.drawImage(image, box.x, box.y, box.w, box.h);
  const area = b.getImageData(0, 0, W, H);
  const d = area.data;
  for (let i = 0; i < d.length; i += 4) {
    const l = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
    d[i] = 12 + 190 * l ** 1.15;
    d[i + 1] = 47 + 172 * l;
    d[i + 2] = 85 + 148 * l ** 0.9;
  }
  b.putImageData(area, 0, 0);
  photo = { image, blue, box };
  answer = null;
}

function draw() {
  ctx.clearRect(0, 0, W, H);
  if (!photo) return;
  const { image, blue, box } = photo;
  ctx.drawImage(blue, 0, 0);
  const { x, y, side } = square;
  const colour = new OffscreenCanvas(Math.ceil(side), Math.ceil(side));
  const c = colour.getContext("2d");
  c.drawImage(image, box.x - x, box.y - y, box.w, box.h);
  if ($("evidence").checked && answer) {
    const { evidence, side: n, square: from } = answer;
    const mask = new OffscreenCanvas(n, n);
    const m = mask.getContext("2d");
    const cells = m.createImageData(n, n);
    evidence.forEach((v, i) => { cells.data[i * 4 + 3] = 255 * Math.min(1, v * 1.5) ** 1.2; });
    m.putImageData(cells, 0, 0);
    c.globalCompositeOperation = "destination-in";
    c.imageSmoothingQuality = "high";
    c.drawImage(mask, from.x - x, from.y - y, from.side, from.side);
  }
  ctx.drawImage(colour, x, y);
  const k = stage.clientWidth / W;
  frame.style.width = frame.style.height = `${side * k}px`;
  frame.style.transform = `translate(${x * k}px, ${y * k}px)`;
}

/* ---------- network ---------- */

const worker = new Worker("worker.js", { type: "module" });
const input = new OffscreenCanvas(size, size);
const pen = input.getContext("2d", { willReadFrequently: true });

function look() {
  if (!ready || !photo) return;
  if (busy) { waiting = true; return; } // only the last position matters
  busy = true;
  waiting = false;
  document.body.dataset.settled = "false";
  const { image, box } = photo;
  const k = size / square.side;
  pen.imageSmoothingQuality = "high";
  pen.clearRect(0, 0, size, size);
  pen.drawImage(image, (box.x - square.x) * k, (box.y - square.y) * k, box.w * k, box.h * k);
  const { data } = pen.getImageData(0, 0, size, size);
  const n = size * size;
  const pixels = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) pixels[c * n + i] = data[i * 4 + c] / 255;
  const id = ++serial;
  asked = { id, photo, square: { ...square } };
  worker.postMessage({ type: "run", id, pixels, size }, [pixels.buffer]);
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    $("loading").style.setProperty("--done", data.done);
    $("loading").textContent = `Loading the network, ${Math.round((data.done * info.bytes) / 1e6)} of ${Math.round(info.bytes / 1e6)} MB`;
  } else if (data.type === "ready") {
    ready = true;
    $("loading").hidden = true;
    look();
  } else if (data.type === "result") {
    busy = false;
    if (asked.photo === photo) {
      const values = shares(data.scores);
      const v = verdict(values, species);
      fill(values, v.first);
      $("answer").replaceChildren(v.title, Object.assign(document.createElement("small"), { textContent: v.detail, className: v.latin ? "latin" : "" }));
      answer = { square: asked.square, side: data.side, evidence: evidenceFor(data.evidence, v.first, data.side, species.length) };
      draw();
    }
    document.body.dataset.settled = String(!waiting);
    if (waiting) look();
  } else {
    failed("The network could not run in this browser. Reload the page to try again.");
    console.error(data.message);
  }
};
worker.onerror = () => failed("The network could not load. Check your connection and reload the page.");

function failed(text) {
  busy = false;
  $("loading").hidden = false;
  $("loading").textContent = text;
}

/* ---------- moving the square ---------- */

function place(next) {
  square = fit(next, photo.box, LEAST);
  draw();
  look();
}

let held = null;
frame.addEventListener("pointerdown", (event) => {
  if (!photo || event.button) return;
  event.preventDefault();
  frame.focus({ preventScroll: true });
  frame.setPointerCapture(event.pointerId);
  held = { x: event.clientX, y: event.clientY, from: { ...square }, resize: event.target === $("grip") };
  frame.classList.add("held");
});
frame.addEventListener("pointermove", (event) => {
  if (!held) return;
  const k = W / stage.clientWidth;
  const dx = (event.clientX - held.x) * k;
  const dy = (event.clientY - held.y) * k;
  const { x, y, side } = held.from;
  if (held.resize) {
    const { box } = photo;
    const most = Math.min(box.x + box.w - x, box.y + box.h - y);
    place({ x, y, side: Math.min(most, side + (dx + dy) / 2) });
  } else place({ x: x + dx, y: y + dy, side });
});
for (const end of ["pointerup", "pointercancel"]) {
  frame.addEventListener(end, () => { held = null; frame.classList.remove("held"); });
}
frame.addEventListener("keydown", (event) => {
  const step = event.shiftKey ? 90 : 30;
  const { x, y, side } = square;
  const grow = (d) => ({ x: x - d / 2, y: y - d / 2, side: side + d });
  const next = {
    ArrowLeft: { x: x - step, y, side }, ArrowRight: { x: x + step, y, side },
    ArrowUp: { x, y: y - step, side }, ArrowDown: { x, y: y + step, side },
    "+": grow(step), "=": grow(step), "-": grow(-step),
  }[event.key];
  if (!next || !photo) return;
  event.preventDefault();
  place(next);
});
$("evidence").addEventListener("change", draw);
new ResizeObserver(draw).observe(stage);

/* ---------- choosing a photo ---------- */

const buttons = samples.map((s) => {
  const button = Object.assign(document.createElement("button"), { type: "button" });
  const name = species.find((x) => x.key === s.species).name;
  const img = Object.assign(new Image(), { src: `photos/${s.id}-small.webp`, alt: `${name}, photo by ${s.observer}`, width: 160, height: 160 });
  button.append(img);
  button.addEventListener("click", () => choose(s));
  const li = document.createElement("li");
  li.append(button);
  $("samples").append(li);
  return button;
});

async function choose(sample) {
  const image = await decode(await (await fetch(`photos/${sample.id}.webp`)).blob());
  buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(samples[i] === sample)));
  const s = species.find((x) => x.key === sample.species);
  canvas.setAttribute("aria-label", `Photo of ${s.name.toLowerCase()}`);
  $("credit").replaceChildren(
    "This is ", Object.assign(document.createElement("i"), { textContent: sample.taxon }), ". Photo: ",
    link(`https://www.inaturalist.org/photos/${sample.id}`, sample.observer), " on iNaturalist, cropped, ",
    link(sample.license[1], sample.license[0]), `. ${sample.note}`,
  );
  show(image);
  const [x, y, side] = sample.window;
  place({ x: photo.box.x + x * photo.box.w, y: photo.box.y + y * photo.box.h, side: side * photo.box.h });
}

function link(href, text) {
  return Object.assign(document.createElement("a"), { href, textContent: text });
}

const decode = (blob) => createImageBitmap(blob, { imageOrientation: "from-image" });

async function own(file) {
  if (!file) return;
  let image;
  try {
    image = await decode(file);
  } catch {
    $("credit").textContent = "That file could not be read as a photo. Try a JPG, PNG or WebP.";
    return;
  }
  buttons.forEach((b) => b.setAttribute("aria-pressed", "false"));
  canvas.setAttribute("aria-label", "Your photo");
  $("credit").textContent = "Your photo. It has not left this device.";
  show(image);
  const side = Math.min(photo.box.w, photo.box.h);
  place({ x: (W - side) / 2, y: (H - side) / 2, side });
}
$("file").addEventListener("change", (event) => { own(event.target.files[0]); event.target.value = ""; });
stage.addEventListener("dragover", (event) => event.preventDefault());
stage.addEventListener("drop", (event) => { event.preventDefault(); own(event.dataTransfer.files[0]); });

$("accuracy").textContent = info.accuracy;
await choose(samples[0]);
worker.postMessage({ type: "load", url: new URL("model.onnx", location.href).href, bytes: info.bytes, size });
