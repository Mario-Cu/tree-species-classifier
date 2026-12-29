// Records demo/ with headless Chrome: a real page, a visible cursor, a fixed script.
//   node scripts/record_demo.mjs            (or: make gif)
// Needs Chrome, ffmpeg and gifsicle. Every frame waits for the network's answer, so the
// result does not depend on how fast this machine is.
import { spawnSync } from "node:child_process";
import { createReadStream, existsSync, mkdirSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const here = path.dirname(fileURLToPath(import.meta.url));
const DEMO = path.join(here, "..", "demo");
const SHOTS = path.join(here, "..", "out", "gif");
const TARGET = path.join(DEMO, "demo.gif");
const CHROME = process.env.CHROME_PATH ?? "/usr/bin/google-chrome";
const FPS = 10;
const VIEW = { width: 920, height: 676 };
const WIDTH = Number(process.env.GIF_WIDTH ?? 720);

const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".svg": "image/svg+xml", ".webp": "image/webp", ".woff2": "font/woff2",
  ".wasm": "application/wasm" };

function serve() {
  const server = createServer((req, res) => {
    const file = path.join(DEMO, path.normalize(new URL(req.url, "http://x").pathname).replace(/\/$/, "/index.html"));
    if (!file.startsWith(DEMO) || !existsSync(file)) return res.writeHead(404).end();
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream" });
    createReadStream(file).pipe(res);
  });
  return new Promise((ok) => server.listen(0, "127.0.0.1", () => ok(server)));
}

const ease = (x) => (x < 0.5 ? 4 * x ** 3 : 1 - (-2 * x + 2) ** 3 / 2);

async function main() {
  rmSync(SHOTS, { recursive: true, force: true });
  mkdirSync(SHOTS, { recursive: true });
  const server = await serve();
  const browser = await chromium.launch({ executablePath: CHROME, args: ["--no-sandbox", "--hide-scrollbars"] });
  const page = await browser.newPage({ viewport: VIEW });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.addStyleTag({
    content: `body{padding:20px 24px!important}.top,.notes,.own{display:none!important}main{max-width:none}
      *{transition:none!important}:focus-visible,.window:focus-visible{outline:none!important}
      .window:focus-visible{box-shadow:0 0 0 3px var(--paper)!important}
      #cursor{position:fixed;left:0;top:0;width:28px;height:28px;z-index:99;pointer-events:none;filter:drop-shadow(0 1px 2px rgba(0,0,0,.5))}`,
  });
  await page.evaluate(() => {
    const c = document.createElement("div");
    c.id = "cursor";
    c.innerHTML = '<svg viewBox="0 0 26 26"><path d="M4 2v18l4.6-4.3 3 7 3.4-1.5-3-6.8H18z" fill="#0c2f55" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/></svg>';
    document.body.append(c);
  });

  let shot = 0;
  let cursor = { x: 0, y: 0 };
  const point = async (x, y) => {
    cursor = { x, y };
    await page.mouse.move(x, y);
    await page.evaluate(([a, b]) => { document.getElementById("cursor").style.transform = `translate(${a - 4}px,${b - 2}px)`; }, [x, y]);
  };
  const settled = () => page.waitForFunction(() => document.body.dataset.settled === "true");
  const levels = () => page.$$eval(".leaves li", (all) => all.map((li) => parseFloat(li.querySelector(".fill").style.transform.slice(11))));
  const paint = (values) => page.$$eval(".leaves li", (all, v) => all.forEach((li, i) => li.querySelectorAll(".fill").forEach((f) => { f.style.transform = `translateY(${v[i]}px)`; })), values);

  // The page fills the leaves with a short transition. Here time is frame by frame, so
  // the recorder draws that movement itself.
  let shown = null;
  const snap = async () => {
    await settled();
    const goal = await levels();
    shown = shown ? shown.map((s, i) => s + (goal[i] - s) * 0.5) : goal;
    await paint(shown);
    await page.screenshot({ path: path.join(SHOTS, `${String(shot++).padStart(4, "0")}.png`) });
    await paint(goal);
  };
  const hold = async (seconds) => { for (let i = 0; i < Math.round(seconds * FPS); i++) await snap(); };
  const move = async (to, seconds) => {
    const n = Math.round(seconds * FPS);
    const from = { ...cursor };
    for (let i = 1; i <= n; i++) {
      const k = ease(i / n);
      await point(from.x + (to.x - from.x) * k, from.y + (to.y - from.y) * k);
      await snap();
    }
  };
  const centre = async (selector) => {
    const b = await page.locator(selector).boundingBox();
    return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  };
  const press = async (selector, seconds) => {
    await move(await centre(selector), seconds);
    await page.mouse.down();
    await page.mouse.up();
  };
  const drag = async (dx, dy, seconds) => {
    await page.mouse.down();
    await move({ x: cursor.x + dx, y: cursor.y + dy }, seconds);
    await page.mouse.up();
  };

  await page.waitForFunction(() => document.getElementById("loading").hidden);

  // The story. It ends where it began, so the loop does not jump.
  const sample = (n) => `#samples li:nth-child(${n}) button`;
  const home = await centre("#window");
  await point(home.x, home.y);
  await hold(0.8);
  await press(sample(2), 0.9);               // a leaf on the ground
  await hold(0.7);
  await press("#evidence", 0.7);             // what it looked at: the leaf, not the ground
  await hold(1.2);
  await move(await centre("#window"), 0.6);
  await drag(150, 70, 1.5);                  // off the leaf, and it stops being sure
  await hold(1.0);
  await press(sample(3), 0.8);               // it also knows flowers
  await hold(1.2);
  await press(sample(4), 0.7);               // and trunks
  await hold(1.2);
  await press("#evidence", 0.7);
  await press(sample(1), 0.7);
  await move(home, 0.6);
  await hold(0.3);
  await browser.close();
  server.close();

  const palette = path.join(SHOTS, "palette.png");
  const raw = path.join(SHOTS, "raw.gif");
  const input = ["-v", "error", "-y", "-framerate", String(FPS), "-i", path.join(SHOTS, "%04d.png")];
  run("ffmpeg", [...input, "-frames:v", "1", "-vf", `scale=${WIDTH}:-1:flags=lanczos`, "-c:v", "libwebp", "-q:v", "82", path.join(DEMO, "poster.webp")]);
  run("ffmpeg", [...input, "-vf", `scale=${WIDTH}:-1:flags=lanczos,palettegen=max_colors=256:stats_mode=full`, palette]);
  run("ffmpeg", [...input, "-i", palette, "-lavfi", `scale=${WIDTH}:-1:flags=lanczos[v];[v][1:v]paletteuse=dither=none:diff_mode=rectangle`, "-loop", "0", raw]);
  run("gifsicle", ["-O3", "--lossy=150", raw, "-o", TARGET]);
  // The same recording as WebP, much lighter, for pages that can use it.
  run("ffmpeg", [...input, "-vf", `scale=${WIDTH}:-1:flags=lanczos`, "-c:v", "libwebp_anim", "-q:v", "62", "-compression_level", "5", "-loop", "0", TARGET.replace(".gif", ".webp")]);
  for (const kind of [".gif", ".webp"]) {
    console.log(`demo${kind}: ${shot} frames, ${(shot / FPS).toFixed(1)} s, ${(statSync(TARGET.replace(".gif", kind)).size / 1e6).toFixed(1)} MB`);
  }
}

function run(command, args) {
  const r = spawnSync(command, args, { stdio: ["ignore", "inherit", "inherit"] });
  if (r.status !== 0) throw new Error(`${command} failed`);
}

await main();
