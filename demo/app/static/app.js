"use strict";
// CrossWatch demo: the whole pipeline for one clip, all stages in sync.
// Data: data/<clip>/clip.json + frame images, made by demo/app/build.py.

const $ = (s, el = document) => el.querySelector(s);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) el.append(c.nodeType ? c : document.createTextNode(c));
  return el;
}

const C = { orange: "#ff8c1a", blue: "#2f8fea", green: "#3cbe3c", red: "#e5484d", gray: "#c8c8c8", tf: "#3cd6c4" };
const W = 960, H = 540;
const SANS = '"Segoe UI", Roboto, "Noto Sans", "Helvetica Neue", Arial, "DejaVu Sans", system-ui, sans-serif';
const font = (px, w = 600) => `${w} ${px}px ${SANS}`;
const PIPE = [
  { id: "video", t: "Video" },
  { id: "tracks", t: "Undistort + track" },
  { id: "depth", t: "Depth" },
  { id: "traffic", t: "Traffic lights" },
];
const OUT = [
  { id: "gt", t: "Ground truth" },
  { id: "tfc", t: "Transformer + traffic", ours: true },
  { id: "tf", t: "Transformer, no traffic" },
  { id: "pcpa", t: "PCPA" },
];
const LIGHT = { red: "#ff453a", yellow: "#ffd60a", green: "#30d158" };
const SPEED = 0.5;   // playback rate (x real time)

const S = { clips: [], clip: null, imgs: {}, loaded: 0, k: 0, playing: false, userPaused: false, crops: null, last: 0, acc: 0,
  mode: "upload", ready: null };
const V = { pipe: {}, out: {} };

// ------------------------------------------------------------------ helpers
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const curF = () => S.clip.f0 + S.k;
const fr = () => S.clip.frames[S.k];
const short = (pid) => pid.split("_").pop();
const right = (p, label) => (p > 0.5) === !!label;
const ped = (pid) => S.clip.peds[pid] || {};
const scored = (pid) => ped(pid).evaluated && S.clip.byPid[pid];
const labelCol = (pid) => (ped(pid).crossing === 1 ? C.orange : ped(pid).crossing === 0 ? C.blue : C.gray);
const img = (layer) => { const i = S.imgs[layer] && S.imgs[layer][S.k]; return i && i.complete && i.naturalWidth ? i : null; };

function rect(ctx, b, col, lw = 3, dash = null) {
  ctx.save(); ctx.lineJoin = "round";
  if (dash) ctx.setLineDash(dash);
  ctx.strokeStyle = "rgba(0,0,0,.85)"; ctx.lineWidth = lw + 3; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  ctx.restore();
}
function badge(ctx, x, y, r, ok) {
  ctx.save();
  ctx.beginPath(); ctx.arc(x, y, r + 3, 0, 7); ctx.fillStyle = "#000"; ctx.fill();
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = ok ? C.green : C.red; ctx.fill();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = Math.max(3, r / 3.5); ctx.lineCap = "round"; ctx.beginPath();
  if (ok) { ctx.moveTo(x - 0.48 * r, y + 0.02 * r); ctx.lineTo(x - 0.12 * r, y + 0.4 * r); ctx.lineTo(x + 0.5 * r, y - 0.38 * r); }
  else { const d = 0.4 * r; ctx.moveTo(x - d, y - d); ctx.lineTo(x + d, y + d); ctx.moveTo(x - d, y + d); ctx.lineTo(x + d, y - d); }
  ctx.stroke(); ctx.restore();
}
function tagBox(ctx, text, x, y, size) {
  ctx.font = font(size);
  const w = ctx.measureText(text).width + 12, hh = size + 10;
  x = clamp(x, 0, W - w); y = clamp(y, hh, H);
  return [x, y - hh, x + w, y];
}
function tag(ctx, text, x, y, col = "#fff", size = 28) {
  const r = tagBox(ctx, text, x, y, size);
  ctx.save(); ctx.font = font(size);
  ctx.fillStyle = "rgba(0,0,0,.75)"; ctx.fillRect(r[0], r[1], r[2] - r[0], r[3] - r[1]);
  ctx.fillStyle = col; ctx.textBaseline = "middle"; ctx.fillText(text, r[0] + 6, (r[1] + r[3]) / 2 + 1);
  ctx.restore(); return r;
}
const overlaps = (r, placed) => placed.some((q) => r[0] < q[2] && q[0] < r[2] && r[1] < q[3] && q[1] < r[3]);

// latest prediction per pedestrian made at or before the current frame
function latestPreds() {
  const f = curF(), out = {};
  for (const s of S.clip.samples) if (s.last <= f && (!out[s.pid] || out[s.pid].last < s.last)) out[s.pid] = s;
  return out;
}
function tally(k) {
  const done = S.clip.samples.filter((s) => s.last <= curF());
  return [done.filter((s) => right(s.preds[k], s.label)).length, done.length];
}

// ------------------------------------------------------------------ data
async function loadIndex(select) {
  const res = await fetch("data/index.json", { cache: "no-store" }).catch(() => null);
  S.clips = res && res.ok ? await res.json() : [];
  const sel = $("#clipSelect"); sel.innerHTML = "";
  sel.append(h("option", { value: "", disabled: true, hidden: true }, "Choose a clip"));
  for (const c of S.clips) sel.append(h("option", { value: c.id }, c.title));
  if (!S.clips.length) {
    $("#pipe").replaceChildren(h("div", { class: "empty-state" }, "No clips yet: run ",
      h("code", {}, ".venv-demo/bin/python demo/app/build.py"), " or press +."));
    return;
  }
  renderSamples();
  const want = select || new URLSearchParams(location.hash.slice(1)).get("clip");
  if (S.clips.some((c) => c.id === want)) { sel.value = want; setMode("result"); await loadClip(want); }
  else { sel.value = ""; setMode("upload"); }
}

// one view at a time: upload (drop zone), run (simulated inference), result (the synced pipeline + 2x2 outputs)
function setMode(m) {
  S.mode = m;
  $("#uploadView").hidden = m !== "upload"; $("#runView").hidden = m !== "run";
  $("#resultView").hidden = m !== "result"; $("#transport").hidden = m !== "result";
  if (m !== "result") pause();
  if (m !== "run") R.token++;
  if (m === "upload") history.replaceState(null, "", "#upload");
  if (m === "result" && S.clip) { layout(); draw(); }
}

async function loadClip(id) {
  pause(); S.userPaused = false;
  const c = S.clip = await (await fetch(`data/${id}/clip.json`, { cache: "no-store" })).json();
  $("#clipSelect").value = id;
  if (S.mode === "result") history.replaceState(null, "", `#clip=${id}`);
  let ready; S.ready = new Promise((r) => { ready = r; });
  c.byPid = {};
  for (const s of c.samples) (c.byPid[s.pid] ||= []).push(s);
  for (const l of Object.values(c.byPid)) l.sort((a, b) => a.last - b.last);
  S.k = 0; S.crops = autoCrops();
  mount();
  S.imgs = { raw: [], und: [], depth: [] }; S.loaded = 0;
  const total = c.n * 3;
  for (const layer of ["und", "depth", "raw"]) {
    for (let i = 0; i < c.n; i++) {
      const im = new Image();
      im.onload = im.onerror = () => {
        if (S.clip !== c) return;
        S.loaded++;
        $("#loadState").textContent = S.loaded < total ? `loading ${Math.round((100 * S.loaded) / total)}%` : "";
        if (i === S.k) draw();
        if (S.loaded === total) { ready(); if (S.mode === "result" && !S.userPaused) play(); }
      };
      im.src = `data/${id}/${layer}/${String(i).padStart(4, "0")}.jpg`;
      S.imgs[layer][i] = im;
    }
  }
  draw();
}

function autoCrops() {
  // smoothed 16:9 zoom window around the scored pedestrians, bottom-anchored (cuts the hood), as demo_compare.py
  const c = S.clip, n = c.n, look = 15, sig = 12, A = 16 / 9;
  const raw = c.frames.map((f) => {
    const bs = f.peds.filter((p) => p.und && ped(p.id).evaluated).map((p) => p.und)
      .filter((b) => !((b[0] <= 1 || b[2] >= W - 2) && b[2] - b[0] < 0.25 * (b[3] - b[1])));
    if (!bs.length) return null;
    const hgt = bs.map((b) => b[3] - b[1]).sort((a, b) => a - b)[bs.length >> 1];
    return [Math.min(...bs.map((b) => b[0])) - 0.3 * hgt, Math.min(...bs.map((b) => b[1])) - 0.35 * hgt,
      Math.max(...bs.map((b) => b[2])) + 0.3 * hgt, Math.max(...bs.map((b) => b[3])) + 0.2 * hgt];
  });
  const win = raw.map((_, i) => {
    const r = raw.slice(Math.max(0, i - look), i + look + 1).filter(Boolean);
    return r.length ? [Math.min(...r.map((b) => b[0])), Math.min(...r.map((b) => b[1])), Math.max(...r.map((b) => b[2])), Math.max(...r.map((b) => b[3]))] : null;
  });
  const known = win.map((w, i) => (w ? i : -1)).filter((i) => i >= 0);
  if (!known.length) return win.map(() => [0, 0, W]);
  for (let i = 0; i < n; i++) if (!win[i]) win[i] = win[known.reduce((a, b) => (Math.abs(b - i) < Math.abs(a - i) ? b : a))];
  let cw = win.map((w) => clamp(Math.max(w[2] - w[0], (w[3] - w[1]) * A), W / 2.2, W));
  cw = cw.map((_, i) => Math.max(...cw.slice(Math.max(0, i - sig), i + sig + 1)));
  const smooth = (v) => v.map((_, i) => {
    let s = 0, t = 0;
    for (let j = -3 * sig; j <= 3 * sig; j++) { const w = Math.exp(-0.5 * (j / sig) ** 2); s += w * v[clamp(i + j, 0, n - 1)]; t += w; }
    return s / t;
  });
  const sw = smooth(cw).map((x) => Math.min(x, W)), cx = smooth(win.map((w) => (w[0] + w[2]) / 2)), bot = smooth(win.map((w) => w[3]));
  return sw.map((w, i) => [clamp(cx[i] - w / 2, 0, W - w), clamp(bot[i] - w / A, 0, H - w / A), w]);
}
function toCrop(b) {
  const [x0, y0, w] = S.crops[S.k], s = W / w;
  return [(b[0] - x0) * s, (b[1] - y0) * s, (b[2] - x0) * s, (b[3] - y0) * s];
}

// ------------------------------------------------------------------ layout
function togglePlay() { if (S.playing) { S.userPaused = true; pause(); } else play(); }
function tile(t, ours = false) {
  const c = Object.assign(document.createElement("canvas"), { width: W, height: H });
  c.addEventListener("click", togglePlay);
  const v = h("span", { class: "v" });
  return { el: h("div", { class: "tile" + (ours ? " ours" : "") }, h("div", { class: "lbl" }, h("span", {}, t), v), c), c, v };
}
function mount() {
  const pipe = $("#pipe"), out = $("#out");
  pipe.replaceChildren(); out.replaceChildren(); V.pipe = {}; V.out = {};
  PIPE.forEach((p, i) => {
    if (i) pipe.append(h("div", { class: "arrow", "aria-hidden": "true" }, "↓"));
    V.pipe[p.id] = tile(p.t); pipe.append(V.pipe[p.id].el);
  });
  for (const o of OUT) { V.out[o.id] = tile(o.t, o.ours); out.append(V.out[o.id].el); }
  layout();
}

// size the tiles to fill the window: pipeline column on the left, 2x2 outputs on the right
function layout() {
  const main = $(".main"), LBL = 26, ARROW = 20, GAP = 32, PAD = 48;
  const avail = window.innerHeight - $(".top").offsetHeight - $(".transport").offsetHeight - 32;
  if (window.innerWidth <= 900) { main.style.removeProperty("--pw"); main.style.removeProperty("--rw"); return; }
  const ph = (avail - PIPE.length * (LBL + 2) - (PIPE.length - 1) * ARROW) / PIPE.length;
  const pw = clamp((ph * 16) / 9, 160, 420);
  const oh = (avail - 2 * LBL - 12 - 12 - 22) / 2;
  const ow = clamp(Math.min((oh * 16) / 9, (window.innerWidth - PAD - pw - GAP - 14) / 2), 240, 1000);
  main.style.setProperty("--pw", `${pw}px`);
  main.style.setProperty("--rw", `${2 * ow + 14}px`);
}

// ------------------------------------------------------------------ drawing
function base(ctx, layer, crop = false) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  const i = img(layer); if (!i) return;
  if (crop) { const [x0, y0, w] = S.crops[S.k]; ctx.drawImage(i, x0, y0, w, (w * 9) / 16, 0, 0, W, H); }
  else ctx.drawImage(i, 0, 0, W, H);
}

function draw() {
  if (!S.clip || !V.pipe.video || S.mode !== "result") return;
  const c = S.clip, t = Math.max(0, (curF() - c.start) / c.fps);
  $("#readout").textContent = `${t.toFixed(1)} / ${((c.end - c.start) / c.fps).toFixed(1)} s`;
  $("#playBtn").textContent = S.playing ? "❚❚" : "▶︎";
  $("#playBtn").setAttribute("aria-label", S.playing ? "Pause" : "Play");
  const latest = latestPreds();
  drawVideo(); drawTracks(); drawDepth(); drawTraffic();
  for (const o of OUT) drawOutput(o.id, latest);
  drawTimeline();
}

function drawVideo() {
  const T = V.pipe.video; base(T.c.getContext("2d"), "raw");
  T.v.textContent = fr().speed != null ? `${fr().speed.toFixed(0)} km/h` : "";
}

function drawTracks() {
  const ctx = V.pipe.tracks.c.getContext("2d"); base(ctx, "und");
  for (const p of fr().peds) {
    if (!p.und) continue;
    if (scored(p.id)) rect(ctx, p.und, "#fff", 4); else rect(ctx, p.und, "rgba(255,255,255,.55)", 2, [8, 6]);
  }
}

function drawDepth() {
  const ctx = V.pipe.depth.c.getContext("2d"); base(ctx, "depth");
  const peds = fr().peds.filter((p) => p.und && scored(p.id)).sort((a, b) => (b.und[3] - b.und[1]) - (a.und[3] - a.und[1]));
  for (const p of peds) rect(ctx, p.und, "#fff", 4);
  const placed = [];
  for (const p of peds) {   // nearest first; skip labels that would overlap
    if (p.d == null) continue;
    const text = `${p.d.toFixed(1)} m`;
    if (overlaps(tagBox(ctx, text, p.und[0], p.und[1] - 6, 40), placed)) continue;
    placed.push(tag(ctx, text, p.und[0], p.und[1] - 6, "#fff", 40));
  }
}

// traffic lights (box + lamp in its state colour + label) and crosswalks, in the undistorted view
function drawTrafficObjects(ctx, list, pulse = 0) {
  for (const [kind, , b] of list) {
    if (kind !== "crosswalk") continue;
    ctx.save(); ctx.fillStyle = "rgba(255,255,255,.14)"; ctx.fillRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); ctx.restore();
    rect(ctx, b, "rgba(255,255,255,.8)", 2, [10, 8]);
  }
  const placed = [], said = new Set();
  const lights = list.filter((o) => o[0] !== "crosswalk").sort((a, b) => (b[2][3] - b[2][1]) - (a[2][3] - a[2][1]));
  for (const [kind, st, b] of lights) {
    const col = LIGHT[st] || "#c8c8c8", cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    const r0 = Math.max(9, 0.35 * Math.max(b[2] - b[0], b[3] - b[1]));
    rect(ctx, [b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3], col, 3);
    if (pulse) {
      ctx.save(); ctx.strokeStyle = col; ctx.globalAlpha = 1 - pulse; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(cx, cy, r0 + 40 * pulse, 0, 7); ctx.stroke(); ctx.restore();
    }
    const text = kind === "ped_light" ? (st === "green" ? "walk" : st === "red" ? "don't walk" : "ped signal")
      : (st ? `${st} light` : "light");
    const y = b[1] - 8;
    if (said.has(text) || overlaps(tagBox(ctx, text, b[2] + 6, y + 40, 36), placed)) continue;   // one label per state
    said.add(text);
    placed.push(tag(ctx, text, b[2] + 6, y + 40, col, 36));
  }
}
// state of the largest regular light in view (what the car would react to)
function mainLight(list) {
  const l = list.filter((o) => o[0] === "light" && o[1]).sort((a, b) => (b[2][3] - b[2][1]) - (a[2][3] - a[2][1]))[0];
  return l ? l[1] : "";
}

function drawTraffic() {
  const T = V.pipe.traffic, ctx = T.c.getContext("2d"), list = fr().traffic || [];
  base(ctx, "und");
  drawTrafficObjects(ctx, list);
  const st = mainLight(list);
  T.v.textContent = st ? `● ${st}` : "";
  T.v.style.color = LIGHT[st] || "";
}

function drawOutput(k, latest) {
  const T = V.out[k], ctx = T.c.getContext("2d"), c = S.clip, f = curF();
  base(ctx, "und", true);
  const badges = [], placed = [];
  const peds = fr().peds.filter((p) => p.und).sort((a, b) => (b.und[3] - b.und[1]) - (a.und[3] - a.und[1]));   // nearest first
  for (const p of peds) {
    if (!p.und || !scored(p.id)) continue;
    const b = toCrop(p.und);
    if (k === "gt") {
      rect(ctx, b, labelCol(p.id), 6);
      const dt = (ped(p.id).crossing_point - f) / c.fps;
      const text = dt <= 0 ? "crossing" : `crosses in ${dt.toFixed(1)} s`;
      if (ped(p.id).crossing === 1 && dt >= -1 && dt <= 3 && !overlaps(tagBox(ctx, text, b[0], b[1] - 8, 34), placed))
        placed.push(tag(ctx, text, b[0], b[1] - 8, C.orange, 34));
      continue;
    }
    const s = latest[p.id];
    if (!s) { rect(ctx, b, C.gray, 3, [12, 9]); continue; }
    const ok = right(s.preds[k], s.label);
    rect(ctx, b, ok ? C.green : C.red, 6);
    badges.push([(b[0] + b[2]) / 2, b[1], b[2] - b[0], ok]);
  }
  for (const [x, y, w, ok] of badges) { const r = clamp(0.3 * w, 20, 30); badge(ctx, x, Math.max(y - r - 6, r + 4), r, ok); }
  if (k === "gt") return;
  const [ok, n] = tally(k);
  T.v.textContent = n ? `${ok}/${n} right` : "";
}

// ------------------------------------------------------------------ timeline + playback
function drawTimeline() {
  const cv = $("#timeline"), cw = cv.clientWidth, ch = 36, r = window.devicePixelRatio || 1, c = S.clip;
  cv.width = Math.round(cw * r); cv.height = Math.round(ch * r);
  const ctx = cv.getContext("2d"); ctx.setTransform(r, 0, 0, r, 0, 0);
  const X = (f) => 6 + ((f - c.f0) / Math.max(1, c.n - 1)) * (cw - 12);
  ctx.fillStyle = "#161921"; ctx.fillRect(0, 0, cw, ch);
  ctx.fillStyle = "#2a2f3b"; ctx.fillRect(6, ch / 2 - 2, cw - 12, 4);
  ctx.fillStyle = "#5a6172"; ctx.fillRect(6, ch / 2 - 2, X(curF()) - 6, 4);
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X(curF()), ch / 2, 7, 0, 7); ctx.fill();
}
function seek(e) {
  const b = $("#timeline").getBoundingClientRect(), c = S.clip;
  S.k = clamp(Math.round(((e.clientX - b.left - 6) / (b.width - 12)) * (c.n - 1)), 0, c.n - 1);
  draw();
}
function play() { if (!S.clip || S.playing) return; S.playing = true; S.last = performance.now(); S.acc = 0; requestAnimationFrame(tick); draw(); }
function pause() { S.playing = false; if (S.clip) draw(); }
function tick(now) {
  if (!S.playing) return;
  S.acc += ((now - S.last) / 1000) * S.clip.fps * SPEED; S.last = now;
  if (S.acc >= 1) { const n = Math.floor(S.acc); S.acc -= n; S.k = (S.k + n) % S.clip.n; draw(); }
  requestAnimationFrame(tick);
}
function step(d) { S.userPaused = true; pause(); S.k = clamp(S.k + d, 0, S.clip.n - 1); draw(); }

// ------------------------------------------------------------------ upload + simulated inference
// Every number is precomputed by build.py: a dropped file is matched to a built clip (by content hash, else by
// name) and its results are replayed stage by stage, with short pauses standing in for inference time.
const STAGES = [
  { id: "undistort", t: "Undistort", c: "fisheye → pinhole", say: "Undistorting frames", ms: 1300 },
  { id: "motion", t: "Motion", c: "boxes · trajectory · ego speed", say: "Tracking pedestrians", ms: 2000 },
  { id: "depth", t: "Depth", c: "metric depth per pedestrian", say: "Estimating depth", ms: 1800 },
  { id: "traffic", t: "Traffic lights", c: "light state · crosswalks", say: "Reading traffic lights", ms: 1800 },
  { id: "compare", t: "Compare", c: "vs ground truth and baselines", say: "", ms: 0 },
];
const R = { token: 0, stage: -1, t0: 0, dur: 1, trails: null, url: null };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ease = (u) => 1 - (1 - clamp(u, 0, 1)) ** 3;

function renderSamples() {
  const box = $("#samples"); box.replaceChildren();
  for (const c of S.clips.filter((c) => c.sample)) {
    const url = `data/${c.id}/${c.sample}`;
    box.append(h("span", { class: "chip" },
      h("button", { type: "button", onclick: async () => handleFile(new File([await (await fetch(url)).blob()], c.sample, { type: "video/mp4" })) }, c.title),
      h("a", { href: url, download: c.sample, title: "Download the sample video", "aria-label": `Download ${c.sample}` }, "↓")));
  }
}

async function sha256(file) {
  if (!crypto.subtle || file.size > 300e6) return null;
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()));
  return [...d].map((b) => b.toString(16).padStart(2, "0")).join("");
}
async function matchClip(file) {
  const hex = await sha256(file);
  let c = hex && S.clips.find((x) => x.sha256 === hex);
  if (c) return { c, seek: 0 };
  const name = file.name.toLowerCase();
  c = S.clips.find((x) => name.includes(x.id.toLowerCase()));
  if (c) return { c, seek: 0 };
  const m = name.match(/video_(\d{4})/);   // a full PIE video: preview from the clip's start
  c = m && S.clips.find((x) => x.video.endsWith(`video_${m[1]}`));
  return c ? { c, seek: c.start / 30 } : null;
}

async function handleFile(file) {
  const msg = $("#dropMsg"); msg.classList.remove("err");
  if (!/^video\//.test(file.type) && !/\.(mp4|mov|avi|mkv|webm)$/i.test(file.name)) {
    msg.classList.add("err"); msg.textContent = `${file.name} is not a video.`; return;
  }
  msg.textContent = "Reading video…";
  const hit = await matchClip(file);
  if (!hit) {
    msg.classList.add("err");
    msg.textContent = `No precomputed results for ${file.name}. Try one of these clips:`;
    return;
  }
  msg.textContent = "";
  runInference(hit.c, file, hit.seek);
}

function runLayout() {
  if (S.mode !== "run") return;
  const avail = window.innerHeight - $(".top").offsetHeight - 48 - 50;
  const w = clamp(Math.min((avail * 16) / 9, window.innerWidth - 48 - 300 - 32), 320, 1400);
  $("#runView").style.setProperty("--sw", `${w}px`);
}

async function runInference(meta, file, seek) {
  const token = ++R.token;
  setMode("run"); R.token = token; runLayout();
  if (R.url) URL.revokeObjectURL(R.url);
  const v = $("#runVideo"); R.url = URL.createObjectURL(file);
  v.hidden = false; v.onerror = () => { v.hidden = true; };
  v.onloadedmetadata = () => { if (seek) v.currentTime = seek; v.play().catch(() => {}); };
  v.src = R.url;
  $("#runFile").textContent = file.name;
  $("#stepper").replaceChildren(...STAGES.map((st) => h("li", {}, h("span", { class: "st" }),
    h("span", {}, h("span", { class: "t" }, st.t), h("span", { class: "c" }, st.c)))));
  R.stage = -1; $("#runCaption").textContent = "Reading video"; $("#runProgress").style.width = "0";
  const t0 = performance.now();
  await loadClip(meta.id);
  await S.ready;
  if (token !== R.token) return;
  prepRun();
  // keep the whole run within ~10 s whatever the loading took
  const total = STAGES.reduce((a, st) => a + st.ms, 0), scale = clamp((8500 - (performance.now() - t0)) / total, 0.6, 1);
  requestAnimationFrame(runFrame);
  let done = 0;
  for (let i = 0; i < STAGES.length - 1; i++) {
    R.stage = i; R.t0 = performance.now(); R.dur = STAGES[i].ms * scale;
    stepperState(i);
    $("#runCaption").textContent = STAGES[i].say;
    await sleep(R.dur);   // simulated inference time: the results are already computed
    if (token !== R.token) return;
    done += STAGES[i].ms; $("#runProgress").style.width = `${(100 * done) / total}%`;
  }
  stepperState(STAGES.length - 1, true);
  await sleep(350);
  if (token !== R.token) return;
  R.stage = -1; S.k = 0; S.userPaused = false;
  setMode("result"); history.replaceState(null, "", `#clip=${meta.id}`);
  play();
}
function stepperState(i, all = false) {
  [...$("#stepper").children].forEach((li, j) => { li.className = j < i || all ? "done" : j === i ? "now" : ""; li.firstChild.textContent = j < i || all ? "✓" : ""; });
}

function prepRun() {
  const c = S.clip;
  R.trails = {};   // bottom-centre of each scored pedestrian's box, per frame
  c.frames.forEach((f, k) => { for (const p of f.peds) if (p.und && scored(p.id)) (R.trails[p.id] ||= []).push([k, (p.und[0] + p.und[2]) / 2, p.und[3]]); });
}

function imgAt(layer, k) { const i = S.imgs[layer] && S.imgs[layer][k]; return i && i.complete && i.naturalWidth ? i : null; }

function runFrame(now) {
  if (S.mode !== "run") return;
  if (R.stage >= 0) {
    const ctx = $("#runCanvas").getContext("2d"), u = clamp((now - R.t0) / R.dur, 0, 1), st = STAGES[R.stage].id;
    const k = Math.min(S.clip.n - 1, Math.floor(u * S.clip.n));
    ({ undistort: runUndistort, motion: runMotion, depth: runDepth, traffic: runTraffic })[st](ctx, u, k, now);
    $("#runCaption").textContent = `${STAGES[R.stage].say} · frame ${k + 1}/${S.clip.n}`;
  }
  requestAnimationFrame(runFrame);
}

function runUndistort(ctx, u, k) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  const raw = imgAt("raw", k), und = imgAt("und", k), x = ease(u * 1.15) * W;
  if (raw) ctx.drawImage(raw, 0, 0, W, H);
  if (und) { ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x, H); ctx.clip(); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, x, H); ctx.drawImage(und, 0, 0, W, H); ctx.restore(); }
  ctx.fillStyle = "#7aa7ff"; ctx.fillRect(x - 2, 0, 4, H);
}

function runMotion(ctx, u, k) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  const und = imgAt("und", k); if (und) ctx.drawImage(und, 0, 0, W, H);
  ctx.fillStyle = "rgba(0,0,0,.25)"; ctx.fillRect(0, 0, W, H);
  const f = S.clip.frames[k], placed = [];
  for (const [pid, pts] of Object.entries(R.trails)) {   // trajectory so far
    const seen = pts.filter((q) => q[0] <= k && q[0] >= k - 60);
    ctx.save(); ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (let i = 1; i < seen.length; i++) {
      ctx.globalAlpha = 0.25 + (0.75 * i) / seen.length; ctx.strokeStyle = C.tf; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(seen[i - 1][1], seen[i - 1][2]); ctx.lineTo(seen[i][1], seen[i][2]); ctx.stroke();
    }
    ctx.restore();
    const p = f.peds.find((q) => q.id === pid);
    if (!p || !p.und) continue;
    rect(ctx, p.und, "#fff", 3);
    const prev = seen.find((q) => q[0] >= k - 8);   // velocity arrow from the last ~0.25 s
    const cur = seen[seen.length - 1];
    if (prev && cur && cur[0] > prev[0]) {
      const dx = (cur[1] - prev[1]) * 4, dy = (cur[2] - prev[2]) * 4, L = Math.hypot(dx, dy);
      if (L > 6) {
        const x1 = cur[1] + dx, y1 = cur[2] + dy, a = Math.atan2(dy, dx);
        ctx.save(); ctx.strokeStyle = ctx.fillStyle = "#ffcf4a"; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.moveTo(cur[1], cur[2]); ctx.lineTo(x1, y1); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - 14 * Math.cos(a - 0.5), y1 - 14 * Math.sin(a - 0.5));
        ctx.lineTo(x1 - 14 * Math.cos(a + 0.5), y1 - 14 * Math.sin(a + 0.5)); ctx.closePath(); ctx.fill(); ctx.restore();
      }
    }
    if (!overlaps(tagBox(ctx, short(pid), p.und[0], p.und[1] - 6, 26), placed)) placed.push(tag(ctx, short(pid), p.und[0], p.und[1] - 6, "#fff", 26));
  }
  // ego speed over time
  const sp = S.clip.frames.map((x) => x.speed ?? 0), mx = Math.max(10, ...sp), y0 = H - 16, hh = 70;
  ctx.fillStyle = "rgba(0,0,0,.6)"; ctx.fillRect(0, H - hh - 30, W, hh + 30);
  ctx.strokeStyle = "#7aa7ff"; ctx.lineWidth = 3; ctx.beginPath();
  for (let i = 0; i <= k; i++) { const X = 150 + (i / (S.clip.n - 1)) * (W - 170), Y = y0 - (sp[i] / mx) * hh; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
  ctx.stroke();
  ctx.font = font(26); ctx.fillStyle = "#e8eaf0"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
  ctx.fillText(`${(sp[k] || 0).toFixed(0)} km/h`, 18, y0 - hh / 2);
}

function runTraffic(ctx, u, k, now) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  const und = imgAt("und", k); if (und) ctx.drawImage(und, 0, 0, W, H);
  ctx.fillStyle = "rgba(0,0,0,.3)"; ctx.fillRect(0, 0, W, H);
  drawTrafficObjects(ctx, S.clip.frames[k].traffic || [], (now / 900) % 1);
}

function runDepth(ctx, u, k) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  const und = imgAt("und", k), dep = imgAt("depth", k), scan = ease(u * 1.4) * H;
  if (und) ctx.drawImage(und, 0, 0, W, H);
  if (dep) { ctx.save(); ctx.beginPath(); ctx.rect(0, 0, W, scan); ctx.clip(); ctx.drawImage(dep, 0, 0, W, H); ctx.restore(); }
  if (scan < H) { const g = ctx.createLinearGradient(0, scan - 30, 0, scan); g.addColorStop(0, "rgba(122,167,255,0)"); g.addColorStop(1, "rgba(122,167,255,.9)"); ctx.fillStyle = g; ctx.fillRect(0, scan - 30, W, 30); }
  const placed = [];
  const peds = S.clip.frames[k].peds.filter((p) => p.und && scored(p.id)).sort((a, b) => (b.und[3] - b.und[1]) - (a.und[3] - a.und[1]));
  for (const p of peds) {
    if (p.und[3] > scan) continue;
    rect(ctx, p.und, "#fff", 3);
    if (p.d == null) continue;
    const text = `${p.d.toFixed(1)} m`;
    if (overlaps(tagBox(ctx, text, p.und[0], p.und[1] - 6, 34), placed)) continue;
    placed.push(tag(ctx, text, p.und[0], p.und[1] - 6, "#fff", 34));
  }
}


// ------------------------------------------------------------------ new clip dialog
async function openNewClip() {
  const dlg = $("#newClipDlg"), sel = $("#dlgVideo");
  dlg.showModal();
  try {
    const vids = await (await fetch("api/videos")).json();
    sel.innerHTML = "";
    for (const v of vids) sel.append(h("option", { value: v.video }, `${v.video} · ${v.peds} pedestrians${v.local ? "" : " · download"}`));
    sel.onchange = () => loadEvents(sel.value);
    if (S.clip) sel.value = S.clip.video;
    loadEvents(sel.value);
    pollBuild(true);
  } catch {
    $("#dlgEvents").replaceChildren(h("div", { class: "empty" }, "Start the app with demo/app/serve.py to build clips."));
  }
}
async function loadEvents(v) {
  const box = $("#dlgEvents"); box.replaceChildren(h("div", { class: "empty" }, "…"));
  const ev = await (await fetch(`api/video?v=${encodeURIComponent(v)}`)).json();
  box.replaceChildren();
  if (!ev.length) { box.append(h("div", { class: "empty" }, "No predictions in this video.")); return; }
  for (const e of ev) {
    const word = e.label ? "will cross" : "won't cross";
    box.append(h("button", { type: "button", onclick: () => {
      $("#dlgStart").value = Math.max(0, e.first - 45);
      $("#dlgSeconds").value = clamp(Math.ceil((e.last - e.first + 45 + 20) / 15) / 2, 2, 12);
      $("#dlgTitle").value = `Pedestrian ${short(e.pid)} (${word})`;
    } }, h("span", { class: "mono" }, `${e.first}–${e.last}`),
    h("span", { style: `color:${e.label ? C.orange : C.blue}` }, `${short(e.pid)} · ${word}`),
    h("span", {}, `${e.tfc != null ? `+traffic ${e.tfc} · ` : ""}Transformer ${e.tf} · PCPA ${e.pcpa} (of ${e.n})`)));
  }
}
async function startBuild() {
  if (!$("#dlgStart").value) { $("#dlgStart").focus(); return; }
  const body = { video: $("#dlgVideo").value, start: +$("#dlgStart").value, seconds: +$("#dlgSeconds").value, title: $("#dlgTitle").value };
  const r = await fetch("api/build", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) { const l = $("#dlgLog"); l.hidden = false; l.textContent = j.error || "failed"; return; }
  pollBuild();
}
let polling = null;
async function pollBuild(once = false) {
  const st = await (await fetch("api/build")).json(), l = $("#dlgLog"), btn = $("#dlgBuild");
  if (st.running || st.log.length) { l.hidden = false; l.textContent = st.log.join("\n"); l.scrollTop = l.scrollHeight; }
  btn.disabled = st.running; btn.textContent = st.running ? "Building…" : "Build";
  if (st.running) { clearTimeout(polling); polling = setTimeout(() => pollBuild(), 2000); }
  else if (!once && st.returncode === 0) { await loadIndex(st.id); $("#newClipDlg").close(); }
}

// ------------------------------------------------------------------ boot
function boot() {
  $("#clipSelect").addEventListener("change", (e) => { setMode("result"); loadClip(e.target.value); });
  $("#uploadBtn").addEventListener("click", () => setMode("upload"));
  const drop = $("#drop"), input = $("#fileInput");
  input.addEventListener("change", () => { if (input.files[0]) handleFile(input.files[0]); input.value = ""; });
  for (const ev of ["dragover", "drop"]) window.addEventListener(ev, (e) => e.preventDefault());   // don't open dropped files
  drop.addEventListener("dragover", () => drop.classList.add("over"));
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { drop.classList.remove("over"); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });
  $("#playBtn").addEventListener("click", togglePlay);
  const tl = $("#timeline");
  tl.addEventListener("pointerdown", (e) => { if (!S.clip) return; tl.setPointerCapture(e.pointerId); S.userPaused = true; pause(); seek(e); });
  tl.addEventListener("pointermove", (e) => { if (e.buttons && S.clip) seek(e); });
  $("#newClipBtn").addEventListener("click", openNewClip);
  $("#dlgBuild").addEventListener("click", startBuild);
  window.addEventListener("resize", () => { if (S.clip) { layout(); draw(); } runLayout(); });
  window.addEventListener("keydown", (e) => {
    if (!S.clip || S.mode !== "result" || e.target.closest("input, select, textarea, dialog")) return;
    if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowLeft") step(e.shiftKey ? -10 : -1);
    else if (e.key === "ArrowRight") step(e.shiftKey ? 10 : 1);
  });
  loadIndex();
}
boot();
