// Air65 Pilot: live flight and review. Plain JS, no build step.
"use strict";

const $ = (id) => document.getElementById(id);
const tok = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const PHASES = ["ground", "arming", "takeoff", "race", "land", "done"];
const BAD_WORDS = /kill|refused|lost|fence|ceiling|too fast|uncertain|time limit|video stopped|abort|crash/i;
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ───────────────────────── settings: Photon's background tint ───────────────────────── */
function applyTint(h, s) {
  document.documentElement.style.setProperty("--hue", h);
  document.documentElement.style.setProperty("--sat", s + "%");
  $("set-hue").value = h; $("set-sat").value = s;
  $("set-hue-val").textContent = h + "°"; $("set-sat-val").textContent = s + "%";
  localStorage.setItem("air65.tint", JSON.stringify([h, s]));
}
{
  const [h, s] = JSON.parse(localStorage.getItem("air65.tint") || "[0,0]");
  applyTint(h, s);
  $("set-hue").oninput = () => applyTint(+$("set-hue").value, +$("set-sat").value);
  $("set-sat").oninput = () => applyTint(+$("set-hue").value, +$("set-sat").value);
  $("set-reset").onclick = () => applyTint(0, 0);
}

/* ───────────────────────── screens ───────────────────────── */
let screen = "live";
function show(name) {
  screen = name;
  document.body.dataset.screen = name;
  for (const b of document.querySelectorAll(".screen-btn")) b.classList.toggle("active", b.dataset.screen === name);
  $("screen-live").hidden = name !== "live";
  $("screen-review").hidden = name !== "review";
  if (name === "review" && !flights) loadFlights();
  requestAnimationFrame(resizeAll);
}
for (const b of document.querySelectorAll(".screen-btn")) b.onclick = () => show(b.dataset.screen);

/* ───────────────────────── canvas helpers ───────────────────────── */
function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return dpr;
}

// Detected corner as a viewfinder bracket. Corner types: 0-3 inner TL TR BR BL, 4-7 the same, outer.
function bracket(g, u, v, type, size) {
  const k = type % 4;
  const sx = k === 0 || k === 3 ? 1 : -1, sy = k <= 1 ? 1 : -1;
  g.beginPath();
  g.moveTo(u + sx * size, v); g.lineTo(u, v); g.lineTo(u, v + sy * size);
  g.stroke();
}

function quad(g, pts, off) {
  g.beginPath();
  for (let i = 0; i < 4; i++) { const p = pts[off + i]; i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); }
  g.closePath(); g.stroke();
}

// One camera frame with what the estimator thinks: estimated gates as cyan outlines, detections as brackets.
function drawCamera(canvas, img, ov) {
  const W = ov.w || 720, H = ov.h || 480;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = canvas.getContext("2d");
  g.drawImage(img, 0, 0, W, H);
  const accent = tok("--accent"), text = tok("--text"), muted = tok("--muted");
  if (ov.gates) {
    ov.gates.forEach((pts, i) => {
      if (!pts) return;
      const next = i === ov.next;
      g.strokeStyle = accent; g.globalAlpha = next ? 1 : 0.45; g.lineWidth = next ? 2 : 1;
      quad(g, pts, 0); quad(g, pts, 4);
    });
    g.globalAlpha = 1;
  }
  if (ov.dets) {
    g.lineWidth = 2;
    for (const [u, v, t] of ov.dets) {
      g.strokeStyle = t >= 4 ? muted : text;
      bracket(g, u, v, t, 9);
    }
  }
}

// Top-down course map. Room frame: x forward (up the screen), y right, z down.
function drawMap(canvas, course, o) {
  const dpr = fitCanvas(canvas);
  const g = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  g.clearRect(0, 0, W, H);
  if (!course) return;
  let xs = [], ys = [];
  for (const gt of course.gates) for (const c of gt.outer) { xs.push(c[0]); ys.push(c[1]); }
  if (o.fence) { xs.push(o.fence[0], o.fence[1]); ys.push(o.fence[2], o.fence[3]); }
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = 18 * dpr;
  // x forward points up the screen, unless the room's long side fits better across a wide pane
  const turn = (x1 - x0 > y1 - y0) === (W > H);
  const spanW = turn ? x1 - x0 : y1 - y0, spanH = turn ? y1 - y0 : x1 - x0;
  const s = Math.min((W - 2 * pad) / (spanW || 1), (H - 2 * pad) / (spanH || 1));
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const P = turn ? (x, y) => [W / 2 + (x - mx) * s, H / 2 + (y - my) * s]
                 : (x, y) => [W / 2 + (y - my) * s, H / 2 - (x - mx) * s];

  // 1 m grid
  g.strokeStyle = tok("--line-soft"); g.lineWidth = 1;
  g.beginPath();
  for (let y = Math.ceil(y0); y <= y1; y++) { const [a, b] = P(x0, y), [c, d] = P(x1, y); g.moveTo(a, b); g.lineTo(c, d); }
  for (let x = Math.ceil(x0); x <= x1; x++) { const [a, b] = P(x, y0), [c, d] = P(x, y1); g.moveTo(a, b); g.lineTo(c, d); }
  g.stroke();
  // fence
  if (o.fence) {
    const [a, b] = P(o.fence[1], o.fence[2]), [c, d] = P(o.fence[0], o.fence[3]);
    g.setLineDash([4 * dpr, 4 * dpr]); g.strokeStyle = tok("--line"); g.lineWidth = dpr;
    g.strokeRect(Math.min(a, c), Math.min(b, d), Math.abs(c - a), Math.abs(d - b)); g.setLineDash([]);
  }
  // start pad
  if (course.start) {
    const [a, b] = P(course.start.position[0], course.start.position[1]);
    g.strokeStyle = tok("--muted"); g.lineWidth = dpr; g.strokeRect(a - 6 * dpr, b - 6 * dpr, 12 * dpr, 12 * dpr);
  }
  // gates: the board, then the opening; the next one in the accent
  g.font = `${10 * dpr}px ${tok("--mono")}`; g.textAlign = "center"; g.textBaseline = "middle";
  course.gates.forEach((gt, i) => {
    const seg = (c, w, col) => {
      const [a, b] = P(c[0][0], c[0][1]), [e, f] = P(c[1][0], c[1][1]);
      g.strokeStyle = col; g.lineWidth = w; g.beginPath(); g.moveTo(a, b); g.lineTo(e, f); g.stroke();
    };
    const next = i === o.next;
    seg(gt.outer, 3 * dpr, next ? tok("--accent") : tok("--muted"));
    seg(gt.inner, 3 * dpr, tok("--panel-deep"));
    const yaw = (gt.yaw_deg * Math.PI) / 180;
    const [lx, ly] = P(gt.position[0] - Math.cos(yaw) * 0.32, gt.position[1] - Math.sin(yaw) * 0.32);
    g.fillStyle = next ? tok("--accent") : tok("--muted");
    g.fillText(String(gt.id), lx, ly);
  });
  const trail = (pts, col, dash, w) => {
    if (!pts || pts.length < 2) return;
    g.strokeStyle = col; g.lineWidth = w * dpr; g.setLineDash(dash.map((d) => d * dpr));
    g.beginPath();
    pts.forEach((p, i) => { const [a, b] = P(p[0], p[1]); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    g.stroke(); g.setLineDash([]);
  };
  if (o.trackAll) { g.globalAlpha = 0.3; trail(o.trackAll, tok("--accent"), [], 1); g.globalAlpha = 1; }
  trail(o.truth, tok("--muted"), [3, 3], 1.5);
  trail(o.track, tok("--accent"), [], 1.5);
  const drone = (d, col, filled) => {
    if (!d) return;
    const [a, b] = P(d.p[0], d.p[1]);
    const yaw = (d.yaw * Math.PI) / 180;
    const r = 8 * dpr;
    // nose along the heading, through the same mapping as the course
    const [na, nb] = P(d.p[0] + Math.cos(yaw), d.p[1] + Math.sin(yaw));
    const hn = Math.hypot(na - a, nb - b) || 1, hx = (na - a) / hn, hy = (nb - b) / hn;
    g.beginPath();
    g.moveTo(a + hx * r, b + hy * r);
    g.lineTo(a - hx * r * 0.6 - hy * r * 0.55, b - hy * r * 0.6 + hx * r * 0.55);
    g.lineTo(a - hx * r * 0.6 + hy * r * 0.55, b - hy * r * 0.6 - hx * r * 0.55);
    g.closePath();
    if (filled) { g.fillStyle = col; g.fill(); } else { g.strokeStyle = col; g.lineWidth = 1.5 * dpr; g.stroke(); }
  };
  drone(o.truthDrone, tok("--muted"), false);
  drone(o.drone, tok("--accent"), true);
}

/* ───────────────────────── chart cards ───────────────────────── */
const SVGNS = "http://www.w3.org/2000/svg";
function makeChart(parent, spec) {
  const card = document.createElement("div");
  card.className = "chart-card";
  card.innerHTML = `<div class="chart-card-header"><span>${esc(spec.label)}</span><span class="chart-card-current">—</span></div>`;
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("class", "chart-card-svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  const range = document.createElement("div");
  range.className = "chart-card-range";
  card.append(svg, range);
  parent.append(card);
  const cur = card.querySelector(".chart-card-current");
  const el = (name, cls) => { const e = document.createElementNS(SVGNS, name); e.setAttribute("class", cls); svg.append(e); return e; };
  const phaseG = document.createElementNS(SVGNS, "g"); svg.append(phaseG);
  const base = el("line", "base"), limit = el("line", "limit"), line = el("polyline", "line"), cursor = el("line", "cursor");
  return {
    card, svg,
    // ts, vs: arrays; t0..t1 the window; at: cursor time (or null: the last value)
    update(ts, vs, t0, t1, at = null, phases = null) {
      let lo = spec.min ?? Infinity, hi = spec.max ?? -Infinity;
      for (const v of vs) if (v !== null) { if (spec.min === undefined) lo = Math.min(lo, v); if (spec.max === undefined) hi = Math.max(hi, v); }
      if (spec.limit !== undefined) hi = Math.max(hi, spec.limit * 1.1);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) { line.setAttribute("points", ""); cur.textContent = "—"; return; }
      if (hi - lo < (spec.span || 1e-6)) { const m = (hi + lo) / 2, h = (spec.span || 1e-6) / 2; lo = m - h; hi = m + h; }
      const X = (t) => ((t - t0) / (t1 - t0 || 1)) * 100, Y = (v) => 100 - ((v - lo) / (hi - lo)) * 96 - 2;
      const step = Math.max(1, Math.floor(ts.length / 600));
      let pts = "";
      for (let i = 0; i < ts.length; i += step) if (vs[i] !== null) pts += `${X(ts[i]).toFixed(2)},${Y(vs[i]).toFixed(2)} `;
      line.setAttribute("points", pts);
      const set = (e, a) => { for (const k in a) e.setAttribute(k, a[k]); };
      set(base, { x1: 0, x2: 100, y1: Y(lo), y2: Y(lo) });
      if (spec.limit !== undefined) set(limit, { x1: 0, x2: 100, y1: Y(spec.limit), y2: Y(spec.limit) });
      else limit.setAttribute("x2", 0);
      phaseG.replaceChildren();
      if (phases) for (const [t] of phases.slice(1)) {
        const l = document.createElementNS(SVGNS, "line");
        set(l, { class: "phase", x1: X(t), x2: X(t), y1: 0, y2: 100 }); phaseG.append(l);
      }
      let i = ts.length - 1;
      if (at !== null) { i = bisect(ts, at); set(cursor, { x1: X(at), x2: X(at), y1: 0, y2: 100 }); }
      else cursor.setAttribute("x2", cursor.getAttribute("x1") || 0);
      cur.textContent = i >= 0 && vs[i] !== null ? spec.fmt(vs[i]) : "—";
      range.textContent = `${spec.fmt(lo)} to ${spec.fmt(hi)}`;
    },
  };
}
function bisect(a, x) { // last index with a[i] <= x
  let lo = 0, hi = a.length - 1;
  if (hi < 0 || x < a[0]) return 0;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (a[m] <= x) lo = m; else hi = m - 1; }
  return lo;
}

/* ───────────────────────── live ───────────────────────── */
const live = { hello: null, state: null, age: null, hist: [], trail: [], truth: [], frameBusy: false };
const LIVE_SPECS = [
  { key: "h", label: "height", fmt: (v) => v.toFixed(2) + " m", span: 0.5, min: 0 },
  { key: "speed", label: "speed", fmt: (v) => v.toFixed(1) + " m/s", span: 1, min: 0 },
  { key: "sigma", label: "position ±", fmt: (v) => (v * 100).toFixed(0) + " cm", span: 0.05, min: 0, limit: 0.35 },
  { key: "vbat", label: "battery", fmt: (v) => v.toFixed(2) + " V", span: 0.2 },
];
const liveCharts = LIVE_SPECS.map((s) => makeChart($("live-charts"), s));

function connected() { return live.age !== null && live.age < 1.5; }

const es = new EventSource("/api/events");
es.addEventListener("hello", (e) => { live.hello = JSON.parse(e.data); renderLive(); });
es.addEventListener("status", (e) => { live.age = JSON.parse(e.data).age; renderConn(); renderButtons(); });
es.addEventListener("state", (e) => {
  const s = JSON.parse(e.data);
  if (live.state && s.t < live.state.t - 0.5) { live.hist = []; live.trail = []; live.truth = []; } // a new flight
  live.state = s;
  live.age = 0;
  if (!s.final && s.p) {
    live.hist.push({ t: s.t, h: -s.p[2], speed: s.speed, sigma: s.sigma, vbat: s.v_bat });
    while (live.hist.length && live.hist[0].t < s.t - 10) live.hist.shift();
    if (s.phase !== "ground" || !live.trail.length) live.trail.push([s.p[0], s.p[1], s.t]);
    if (s.truth) live.truth.push([s.truth.p[0], s.truth.p[1], s.t]);
    for (const a of [live.trail, live.truth]) while (a.length && a[0][2] < s.t - 4) a.shift();
  }
  renderLive();
});
es.addEventListener("frame", (e) => {
  if (live.frameBusy || screen !== "live") return;
  const ov = JSON.parse(e.data);
  const img = new Image();
  live.frameBusy = true;
  img.onload = () => { drawCamera($("video"), img, ov); live.frameBusy = false; $("video-empty").hidden = true; };
  img.onerror = () => { live.frameBusy = false; };
  img.src = "data:image/jpeg;base64," + ov.jpeg;
  $("video-meta").innerHTML = `<span><b>${ov.dets.length}</b> corners</span><span><b>${ov.matched}</b> matched</span>`;
});

function renderConn() {
  const on = connected();
  const s = live.state, h = live.hello;
  $("conn-dot").className = "dot " + (on ? "on" : "off");
  let text = "waiting for a flight process";
  if (on && h) {
    const name = (h.log_dir || "").split(/[\\/]/).pop();
    text = `${h.sim ? "simulator" + (h.time_scale !== 1 ? ` at ${h.time_scale}×` : "") : "drone"}  ${name}`;
  } else if (on) text = "flight process connected";
  else if (s && s.final) text = "flight finished: " + (s.reason || "done");
  else if (s) text = "flight process stopped";
  $("conn-text").textContent = text;
  const bar = $("conn-bar");
  const f = live.age === null ? 0 : Math.max(0, 1 - live.age / 1.5);
  bar.style.transform = `scaleX(${f})`;
  if (!on) $("video-empty").hidden = false;
}

function renderButtons() {
  const s = live.state, on = connected() && s && !s.final;
  const canGo = on && s.wait_go && !s.go && s.phase === "ground" && s.ready;
  const goBtn = $("btn-go");
  goBtn.disabled = !canGo;
  goBtn.classList.toggle("ready", !!canGo);
  goBtn.title = !on ? "no flight running" : !s.wait_go ? "this flight was started without --wait-go: it takes off on its own"
    : s.go ? "go already given" : s.ready ? "arm, take off and race" : "every check must pass first";
  $("btn-abort").disabled = !(on && s.phase !== "done");
  $("btn-kill").disabled = !(on && s.phase !== "done");
}

function renderLive() {
  const s = live.state, h = live.hello;
  renderConn(); renderButtons();
  if (!s) return;
  // phase strip
  const done = s.phase === "done";
  const badEnd = done && s.reason && !/^landed$|laps done/.test(s.reason);
  const idx = PHASES.indexOf(s.phase);
  for (const li of $("phases").children) {
    const i = PHASES.indexOf(li.dataset.p);
    li.className = i < idx ? "past" : i === idx ? "now" + (badEnd ? " bad" : "") : "";
  }
  const big = $("phase-big");
  const waiting = s.phase === "ground" && s.wait_go && !s.go;
  big.textContent = waiting ? "ready?" : s.phase;
  big.className = "phase-big" + (badEnd ? " bad" : waiting ? " idle" : "");
  const lastEvent = s.events && s.events.length ? s.events[s.events.length - 1][1] : "";
  $("phase-why").textContent = done ? s.reason : waiting ? (s.ready ? "all checks pass: press go" : "waiting for every check to pass") : lastEvent;
  $("flight-clock").innerHTML = `t <b>${fmt(s.t, 1)} s</b>`;

  // checks before go; numbers once flying
  const showChecks = s.phase === "ground" && s.checks;
  $("checks-block").hidden = !showChecks;
  if (showChecks) {
    $("checks").innerHTML = s.checks.map((c) =>
      `<li class="${c.ok ? "" : "fail"}"><span class="dot ${c.ok ? "on" : "bad"}"></span><span class="k">${esc(c.label)}</span><span class="v">${esc(c.value)}</span></li>`).join("");
  }
  if (!s.final && s.p) {
    const lost = h ? h.lost_s : 0.5;
    const rows = [
      ["lap", `${Math.min(s.laps.length + (s.phase === "race" ? 1 : 0), s.laps_target)} / ${s.laps_target}`],
      ["gates passed", s.gates_passed],
      ["height", fmt(-s.p[2], 2) + " m"],
      ["speed", fmt(s.speed, 1) + " m/s"],
      ["position ±", fmt(s.sigma * 100, 0) + " cm", s.sigma > 0.2 ? "bad" : ""],
      ["battery", fmt(s.v_bat, 2) + " V", s.v_bat < 3.5 ? "bad" : ""],
      ["detector", s.det_ms === null ? "—" : fmt(s.det_ms, 1) + " ms"],
      ["late ticks", s.overruns, s.overruns ? "bad" : ""],
    ];
    if (s.truth) rows.push(["estimate error", fmt(Math.hypot(s.p[0] - s.truth.p[0], s.p[1] - s.truth.p[1], s.p[2] - s.truth.p[2]) * 100, 0) + " cm"]);
    $("numbers").innerHTML = rows.map(([k, v, c]) => `<div class="key">${k}</div><div class="val ${c || ""}">${v}</div>`).join("");
    // fix bar: full just after a correction, empty at the lost-gates limit
    const f = Math.max(0, 1 - s.since_fix / lost);
    $("fix-bar").style.transform = `scaleX(${f})`;
    $("fix-bar").parentElement.classList.toggle("bad", s.since_fix > lost * 0.6);
    $("fix-val").textContent = s.since_fix > 9 ? "no fix" : `${fmt(s.since_fix * 1000, 0)} ms ago`;
    // sticks (mode 2): left yaw / throttle, right roll / pitch
    const knob = (id, x, y) => { const k = $(id).querySelector(".knob"); k.setAttribute("x", 46 + x * 46); k.setAttribute("y", 46 - y * 46); };
    const [r, p, y, t] = s.sticks;
    knob("stick-l", y, t * 2 - 1); knob("stick-r", r, p);
    $("s-yaw").textContent = fmt(y, 2); $("s-thr").textContent = fmt(t, 2);
    $("s-roll").textContent = fmt(r, 2); $("s-pitch").textContent = fmt(p, 2);
    document.querySelector(".pane-sticks").classList.toggle("armed", s.armed);
    $("armed-line").textContent = s.armed ? "armed" : "disarmed";
    $("armed-line").className = "armed-line" + (s.armed ? " on" : "");
  }
  // laps
  const laps = s.laps || [];
  if (laps.length) {
    const best = Math.min(...laps);
    $("laps").innerHTML = laps.map((v, i) => `<li class="${v === best ? "best" : ""}"><span>${i + 1}</span>${v.toFixed(2)}</li>`).join("");
  } else $("laps").innerHTML = `<li class="muted">none yet</li>`;
  // events
  if (s.events) {
    const box = $("events");
    const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
    box.innerHTML = s.events.map(([t, e]) => `<div><span class="t">${t.toFixed(2)}</span><span class="e ${BAD_WORDS.test(e) ? "bad" : ""}">${esc(e)}</span></div>`).join("");
    if (stick) box.scrollTop = box.scrollHeight;
  }
  // charts
  if (live.hist.length) {
    const ts = live.hist.map((r) => r.t), t1 = ts[ts.length - 1];
    LIVE_SPECS.forEach((sp, i) => liveCharts[i].update(ts, live.hist.map((r) => r[sp.key]), t1 - 10, t1));
  }
  drawLiveMap();
}

function drawLiveMap() {
  const s = live.state, h = live.hello;
  if (!h || screen !== "live") return;
  const truthOn = s && s.truth;
  $("map-legend").innerHTML = `<span class="sw sw-track"></span>estimate` + (truthOn ? `<span class="sw sw-truth"></span>truth` : "");
  drawMap($("map"), h.course, {
    fence: h.fence, next: s ? s.next_gate : null,
    track: live.trail, truth: live.truth,
    drone: s && s.p ? { p: s.p, yaw: s.yaw_deg } : null,
    truthDrone: truthOn ? { p: s.truth.p, yaw: s.truth.yaw_deg } : null,
  });
}

function cmd(c) {
  return fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cmd: c }) });
}
$("btn-go").onclick = () => cmd("go");
$("btn-abort").onclick = () => cmd("abort");
$("btn-kill").onclick = () => cmd("kill");

/* ───────────────────────── review ───────────────────────── */
let flights = null;
const rv = { f: null, t: 0, t0: 0, t1: 1, playing: false, loading: false, pending: null, lastFrame: -1, charts: [], img: null };

async function loadFlights() {
  flights = await (await fetch("/api/flights")).json();
  const box = $("flight-list");
  if (!flights.length) { box.innerHTML = `<div class="empty"><p>No flights in the logs folder yet.</p></div>`; return; }
  box.innerHTML = flights.map((f) => {
    const when = f.created.replace(/^\d{4}-/, "").replace("_", "  ").replace(/(\d\d)(\d\d)(\d\d)$/, "$1:$2:$3");
    const good = f.end && /^landed$|laps done/.test(f.end);
    const best = f.laps && f.laps.length ? Math.min(...f.laps).toFixed(2) + " s" : "";
    return `<div class="list-row" tabindex="0" data-name="${esc(f.name)}">
      <span class="when">${esc(when)}</span><span class="tag">${f.sim ? "sim" : f.kind}${f.label ? " " + esc(f.label) : ""}</span>
      <span class="end ${f.end ? (good ? "ok" : "bad") : ""}">${esc(f.end || (f.kind === "record" ? "hand flight" : "no summary"))}</span><span class="best">${best}</span></div>`;
  }).join("");
  for (const row of box.querySelectorAll(".list-row")) {
    row.onclick = () => openFlight(row.dataset.name);
    row.onkeydown = (e) => { if (e.key === "Enter") openFlight(row.dataset.name); };
  }
}
$("btn-refresh").onclick = loadFlights;

const REVIEW_SPECS = [
  { label: "height", fmt: (v) => v.toFixed(2) + " m", span: 0.5, min: 0, get: (c, i) => (c.z[i] === null ? null : -c.z[i]) },
  { label: "speed", fmt: (v) => v.toFixed(1) + " m/s", span: 1, min: 0, get: (c, i) => (c.vx[i] === null ? null : Math.hypot(c.vx[i], c.vy[i], c.vz[i])) },
  { label: "position ±", fmt: (v) => (v * 100).toFixed(0) + " cm", span: 0.05, min: 0, limit: 0.35, get: (c, i) => c.sigma_m[i] },
  { label: "since last fix", fmt: (v) => (v * 1000).toFixed(0) + " ms", span: 0.1, min: 0, limit: 0.5, get: (c, i) => (c.since_fix_s[i] > 5 ? null : c.since_fix_s[i]) },
  { label: "throttle", fmt: (v) => v.toFixed(2), span: 0.2, min: 0, max: 1, get: (c, i) => c.thr[i] },
  { label: "battery", fmt: (v) => v.toFixed(2) + " V", span: 0.2, get: (c, i) => c.v_bat[i] },
];

async function openFlight(name) {
  for (const r of $("flight-list").querySelectorAll(".list-row")) r.classList.toggle("selected", r.dataset.name === name);
  const f = await (await fetch("/api/flight?name=" + encodeURIComponent(name))).json();
  if (f.error) return;
  const c = f.cols;
  f.ts = c.t_s || [];
  f.series = REVIEW_SPECS.map((sp) => f.ts.map((_, i) => sp.get(c, i)));
  f.track = f.ts.map((_, i) => [c.x[i], c.y[i]]);
  f.truthTrack = c.true_x ? f.ts.map((_, i) => [c.true_x[i], c.true_y[i]]).filter((p) => p[0] !== null) : null;
  f.frameT = f.frames.map((r) => r[0]);
  f.detT = f.dets.map((r) => r[0]);
  rv.f = f;
  rv.t0 = f.ts.length ? f.ts[0] : 0;
  const armed = f.phases.find(([, p]) => p !== "ground");      // skip the wait on the pad
  if (armed) rv.t0 = Math.max(rv.t0, armed[0] - 1);
  rv.t1 = f.ts.length ? f.ts[f.ts.length - 1] : 1;
  rv.t = rv.t0; rv.lastFrame = -1; rv.playing = false;
  $("btn-play").disabled = false; $("btn-play").textContent = "play";
  $("scrub").disabled = false;
  $("rv-title").textContent = f.meta.label || "recording";
  $("rv-meta").innerHTML = `<span>${f.meta.sim ? "simulator" : "drone"}</span><span><b>${f.frames.length}</b> frames</span>`;
  $("rv-empty").hidden = !!f.frames.length;
  if (!f.frames.length) $("rv-empty").innerHTML = "<p>This flight has no video.</p>";
  $("rmap-legend").innerHTML = `<span class="sw sw-track"></span>estimate` + (f.truthTrack ? `<span class="sw sw-truth"></span>truth` : "");
  const sm = f.summary || {};
  const rows = [["end", sm.end || "—", sm.end ? (/^landed$|laps done/.test(sm.end) ? "ok" : "bad") : ""],
    ["laps", (sm.laps || []).map((v) => v.toFixed(2)).join("  ") || "—"],
    ["gates counted", sm.gates_counted ?? "—"]];
  if (sm.sim_gates_true !== undefined) rows.push(["gates, true", sm.sim_gates_true, sm.sim_gates_true === sm.gates_counted ? "ok" : "bad"]);
  rows.push(["late ticks", sm.loop_overruns ?? "—", sm.loop_overruns ? "bad" : ""], ["detector", sm.detector_ms_median ? sm.detector_ms_median + " ms" : "—"]);
  $("summary").innerHTML = rows.map(([k, v, cl]) => `<div class="key">${k}</div><div class="val ${cl || ""}">${esc(v)}</div>`).join("");
  const box = $("review-charts");
  box.replaceChildren();
  rv.charts = REVIEW_SPECS.map((sp) => {
    const ch = makeChart(box, sp);
    const seek = (e) => {
      const r = ch.svg.getBoundingClientRect();
      setT(rv.t0 + ((e.clientX - r.left) / r.width) * (rv.t1 - rv.t0));
    };
    ch.svg.addEventListener("pointerdown", (e) => { ch.svg.setPointerCapture(e.pointerId); seek(e); });
    ch.svg.addEventListener("pointermove", (e) => { if (e.buttons) seek(e); });
    return ch;
  });
  renderReview();
}

function setT(t) {
  rv.t = Math.min(rv.t1, Math.max(rv.t0, t));
  renderReview();
}

function renderReview() {
  const f = rv.f;
  if (!f) return;
  $("scrub").value = Math.round(((rv.t - rv.t0) / (rv.t1 - rv.t0 || 1)) * 1000);
  const i = bisect(f.ts, rv.t);
  const ph = f.cols.phase ? f.cols.phase[i] : "";
  $("scrub-time").innerHTML = `${fmt(rv.t - rv.t0, 2)} s  <span class="muted">${esc(ph || "")}</span>`;
  REVIEW_SPECS.forEach((_, k) => rv.charts[k].update(f.ts, f.series[k], rv.t0, rv.t1, rv.t, f.phases));
  const c = f.cols;
  const yaw = (j) => (j > 0 && c.x[j] !== null && c.x[j - 1] !== null ? (Math.atan2(c.y[j] - c.y[j - 1], c.x[j] - c.x[j - 1]) * 180) / Math.PI : 0);
  const j = Math.max(1, i);
  const moving = c.vx && c.vx[i] !== null && Math.hypot(c.vx[i], c.vy[i]) > 0.2;
  drawMap($("rmap"), f.course, {
    trackAll: f.track, track: f.track.slice(Math.max(0, i - 300), i + 1),
    truth: f.truthTrack ? f.truthTrack.slice(Math.max(0, i - 300), i + 1) : null,
    drone: c.x[i] !== null ? { p: [c.x[i], c.y[i]], yaw: moving ? (Math.atan2(c.vy[i], c.vx[i]) * 180) / Math.PI : yaw(j) } : null,
    truthDrone: c.true_x && c.true_x[i] !== null ? { p: [c.true_x[i], c.true_y[i]], yaw: moving ? (Math.atan2(c.vy[i], c.vx[i]) * 180) / Math.PI : 0 } : null,
  });
  if (f.frames.length) {
    const k = bisect(f.frameT, rv.t);
    if (k !== rv.lastFrame) requestFrame(k);
  }
}

function requestFrame(k) {
  if (rv.loading) { rv.pending = k; return; }
  const f = rv.f, [tf, fileFrame] = f.frames[k];
  rv.loading = true; rv.lastFrame = k;
  const img = new Image();
  img.onload = () => {
    const d = f.dets.length ? f.dets[bisect(f.detT, tf + 1e-4)] : null;
    const dets = d && Math.abs(d[0] - tf) < 0.02 && d[1] ? d[1].split(" ").map((s) => s.split(",").map(Number)) : [];
    const cam = f.meta.camera || {};
    drawCamera($("rvideo"), img, { w: cam.width || 720, h: cam.height || 480, dets });
    rv.loading = false;
    if (rv.pending !== null && rv.pending !== k) { const p = rv.pending; rv.pending = null; requestFrame(p); } else rv.pending = null;
  };
  img.onerror = () => { rv.loading = false; };
  img.src = `/api/frame?name=${encodeURIComponent(f.name)}&i=${fileFrame}`;
}

$("scrub").oninput = () => setT(rv.t0 + ($("scrub").value / 1000) * (rv.t1 - rv.t0));
function togglePlay() {
  if (!rv.f) return;
  rv.playing = !rv.playing;
  if (rv.playing && rv.t >= rv.t1) rv.t = rv.t0;
  $("btn-play").textContent = rv.playing ? "pause" : "play";
  let last = performance.now();
  const step = (now) => {
    if (!rv.playing) return;
    setT(rv.t + (now - last) / 1000); last = now;
    if (rv.t >= rv.t1) { rv.playing = false; $("btn-play").textContent = "play"; return; }
    requestAnimationFrame(step);
  };
  if (rv.playing) requestAnimationFrame(step);
}
$("btn-play").onclick = togglePlay;

/* ───────────────────────── keys ───────────────────────── */
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input[type=text], select, textarea")) return;
  if (screen === "live") {
    if (e.key === " " || e.key === "Escape") { e.preventDefault(); if (!$("btn-kill").disabled) cmd("kill"); }
    else if (e.key === "g" || e.key === "G") { if (!$("btn-go").disabled) cmd("go"); }
    else if (e.key === "a" || e.key === "A") { if (!$("btn-abort").disabled) cmd("abort"); }
  } else if (rv.f) {
    if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const k = Math.max(0, Math.min(rv.f.frames.length - 1, rv.lastFrame + (e.key === "ArrowRight" ? 1 : -1)));
      if (rv.f.frames.length) setT(rv.f.frames[k][0]); else setT(rv.t + (e.key === "ArrowRight" ? 0.05 : -0.05));
    }
  }
});

function resizeAll() { if (screen === "live") drawLiveMap(); else renderReview(); }
window.addEventListener("resize", resizeAll);
renderConn(); renderButtons();
