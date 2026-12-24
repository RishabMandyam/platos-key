(async function () {
  const TEXT = window.TEXT;
  const LIMIT = 10; // percent change above which a model "notices" in the guessing game
  const C = 2, T = 60, H = 18, W = 16, SIZE = C * T * H * W, FRAME = H * W;
  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
  };
  const percent = (v) => `${v < 1 ? v.toFixed(2) : v < 10 ? v.toFixed(1) : Math.round(v)}%`;

  // Static text.
  const lookup = (path) => path.split(".").reduce((o, k) => o[k], TEXT);
  document.title = TEXT.title;
  for (const node of document.querySelectorAll("[data-text]")) node.textContent = lookup(node.dataset.text);
  $("intro").append(...TEXT.intro.map((p) => el("p", { className: "lede" }, p)));
  $("table").append(
    el("tr", {}, ...TEXT.findings.columns.map((c) => el("th", {}, c))),
    ...TEXT.findings.rows.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, c)))));
  $("more").append(...TEXT.findings.more.map((p) => el("p", {}, p)));
  $("unknown").append(...TEXT.findings.unknown.map((p) => el("li", {}, p)));
  $("credit").append(...TEXT.about.credit.map((p) =>
    typeof p === "string" ? p : el("a", { href: p.href }, p.text)));
  $("status").textContent = TEXT.loading;

  const get = async (path, type) => {
    const response = await fetch(`data/${path}`);
    if (!response.ok) throw new Error(path);
    return response[type]();
  };

  let manifest, info, originals, workers;
  const sets = new Map(); // "kind|builder" -> Promise of Int8Array
  const delta = (kind, builder) => {
    const key = `${kind}|${builder}`;
    if (!sets.has(key)) {
      const promise = get(manifest.sets[kind][builder].file, "arrayBuffer").then((b) => new Int8Array(b));
      promise.catch(() => sets.delete(key));
      sets.set(key, promise);
    }
    return sets.get(key);
  };

  const failed = () => {
    $("status").hidden = false;
    $("status").textContent = TEXT.loadError;
  };

  try {
    [manifest, info] = await Promise.all([get("clips.json", "json"), get("models.json", "json")]);
    const [weights, clips] = await Promise.all([get("models.bin", "arrayBuffer"), get("originals.bin", "arrayBuffer")]);
    originals = new Int16Array(clips);
    workers = info.map((_, index) => {
      const worker = new Worker("model.js");
      worker.onerror = failed;
      worker.postMessage({ type: "load", info, weights, index, examples: manifest.examples });
      return worker;
    });
  } catch {
    failed();
    return;
  }

  const state = { kind: Object.keys(manifest.sets)[0], builder: manifest.models[0].id, clip: 0 };
  const originalClip = (i) => Float32Array.from(originals.subarray(i * SIZE, (i + 1) * SIZE), (v) => v * manifest.originalStep);
  const alteredClip = async ({ kind, builder, clip }) => {
    const d = await delta(kind, builder);
    const scale = manifest.sets[kind][builder].scale[clip];
    const x = originalClip(clip);
    for (let n = 0; n < SIZE; n++) x[n] += d[clip * SIZE + n] * scale;
    return x;
  };

  // Send one clip to the three workers and collect their answers.
  let nextId = 0;
  const waiting = workers.map((worker) => {
    const map = new Map();
    worker.onmessage = ({ data }) => { map.get(data.id)(data); map.delete(data.id); };
    return map;
  });
  const evaluate = async (clip, input) => {
    const id = nextId++;
    const original = originalClip(clip);
    const began = performance.now();
    const results = await Promise.all(workers.map((worker, i) => new Promise((resolve) => {
      waiting[i].set(id, resolve);
      worker.postMessage({ type: "run", id, clip, input, original });
    })));
    return { results, ms: performance.now() - began };
  };

  // ---------- drawing ----------
  const TOP = [2.4, 3.6]; // brightest value shown for green and ultraviolet
  const shade = (v, c) => 255 * Math.pow(Math.min(1, Math.max(0, (v - manifest.lo[c]) / (TOP[c] - manifest.lo[c]))), 0.8);
  const draw = (canvas, clip, frame) => {
    const context = canvas.getContext("2d");
    const image = context.createImageData(W, H);
    for (let p = 0; p < FRAME; p++) {
      const green = shade(clip[frame * FRAME + p], 0);
      const uv = shade(clip[(T + frame) * FRAME + p], 1);
      image.data.set([uv, green, uv, 255], 4 * p);
    }
    context.putImageData(image, 0, 0);
  };

  // ---------- bars ----------
  const bars = (container, withLimit) => manifest.models.map((model) => {
    const tag = el("span", { className: "muted small" });
    const value = el("span", { className: "value" }, "…");
    const fill = el("div", { className: "fill" });
    const track = el("div", { className: "track" }, fill);
    if (withLimit) {
      const mark = el("div", { className: "mark" });
      mark.style.left = `${LIMIT}%`;
      track.append(mark);
    }
    const verdict = el("div", { className: "verdict" });
    container.append(el("div", { className: "bar" },
      el("div", { className: "label" }, el("span", {}, el("strong", {}, model.label), " ", tag), value), track, verdict));
    return {
      tag, verdict,
      set(score) {
        value.textContent = score === null ? "…" : percent(score);
        fill.style.width = score === null ? "0" : `${Math.min(100, score)}%`;
      },
    };
  });
  const answerBars = bars($("answerBars"), true);
  const liveBars = bars($("liveBars"), false);

  // ---------- selection and game ----------
  let original, altered = null, guesses = {}, selection = 0;
  const tally = new Map(); // one entry per revealed clip and model

  const segmented = (container, options, current, choose) => {
    const buttons = options.map(([value, label]) => {
      const button = el("button", { type: "button" }, label);
      button.onclick = () => { choose(value); paintPressed(); };
      container.append(button);
      return [value, button];
    });
    const paintPressed = () => buttons.forEach(([v, b]) => b.setAttribute("aria-pressed", v === current()));
    paintPressed();
  };

  async function select(change) {
    const clipChanged = change.clip !== undefined && change.clip !== state.clip;
    Object.assign(state, change);
    const mine = ++selection;
    original = originalClip(state.clip);
    altered = mixed = null;
    if (clipChanged) paintLayer.fill(0);
    guesses = {};
    const builder = manifest.models.find((m) => m.id === state.builder);
    $("clipName").textContent = TEXT.game.clipName(state.clip + 1, manifest.starts.length);
    $("kindAbout").textContent = TEXT.clipKinds[state.kind].about;
    $("question").textContent = TEXT.game.question(builder.label);
    $("answer").hidden = true;
    $("hint").textContent = "";
    $("reveal").hidden = false;
    $("reveal").disabled = false;
    $("guesses").replaceChildren(...manifest.models.filter((m) => m.id !== state.builder).map((m) => {
      const row = el("div", { className: "guess" }, el("strong", {}, m.label));
      const choices = el("div", { className: "segmented" });
      segmented(choices, [[true, TEXT.game.yes], [false, TEXT.game.no]], () => guesses[m.id],
        (v) => { guesses[m.id] = v; $("hint").textContent = ""; });
      row.append(choices);
      return row;
    }));
    liveBars.forEach((bar) => bar.set(null));
    try {
      const clip = await alteredClip(state);
      if (mine !== selection) return;
      altered = clip;
      $("status").hidden = true;
      update();
    } catch {
      failed();
    }
  }

  $("reveal").onclick = async () => {
    const others = manifest.models.filter((m) => m.id !== state.builder);
    if (!altered || others.some((m) => guesses[m.id] === undefined)) {
      $("hint").textContent = altered ? TEXT.game.pickFirst : TEXT.loading;
      return;
    }
    const mine = selection, key = `${state.kind}|${state.builder}|${state.clip}`;
    const made = { ...guesses };
    $("reveal").disabled = true;
    $("hint").textContent = TEXT.game.working;
    const { results } = await evaluate(state.clip, altered);
    if (mine !== selection) return;
    manifest.models.forEach((m, i) => {
      const bar = answerBars[i], score = results[i].score, noticed = score > LIMIT;
      bar.set(score);
      if (m.id === state.builder) {
        bar.tag.textContent = TEXT.game.builtTag;
        bar.verdict.textContent = "";
        return;
      }
      const right = made[m.id] === noticed;
      if (!tally.has(`${key}|${m.id}`)) tally.set(`${key}|${m.id}`, right);
      bar.tag.textContent = noticed ? TEXT.game.noticed : TEXT.game.missed;
      bar.verdict.textContent = `${right ? "✓ " + TEXT.game.right : "✗ " + TEXT.game.wrong}`;
    });
    $("tally").textContent = TEXT.game.tally([...tally.values()].filter(Boolean).length, tally.size);
    $("hint").textContent = "";
    $("reveal").hidden = true;
    $("answer").hidden = false;
  };

  const stepClip = (by) => select({ clip: (state.clip + by + manifest.starts.length) % manifest.starts.length });
  $("prev").onclick = () => stepClip(-1);
  $("next").onclick = () => stepClip(1);
  $("nextAfter").onclick = () => { stepClip(1); $("game").scrollIntoView({ behavior: "smooth" }); };
  $("prev").ariaLabel = TEXT.game.previous;
  $("next").ariaLabel = TEXT.game.next;
  $("rule").textContent = TEXT.game.rule(LIMIT);
  $("thresholdNote").textContent = TEXT.game.threshold(LIMIT);
  $("method").textContent = TEXT.about.method(manifest.neurons);
  segmented($("kinds"), Object.keys(manifest.sets).map((k) => [k, TEXT.clipKinds[k].name]), () => state.kind, (kind) => select({ kind }));
  segmented($("builders"), manifest.models.map((m) => [m.id, m.label]), () => state.builder, (builder) => select({ builder }));

  // ---------- live playground ----------
  const paintLayer = new Float32Array(C * FRAME);
  let brush = "brighter", mixed = null, busy = false, dirty = false;
  const BRUSHES = { brighter: [1, 1], darker: [-1, -1], green: [1, -1], uv: [-1, 1] };

  function compose() {
    const a = $("blend").value / 100;
    const x = new Float32Array(SIZE);
    for (let c = 0; c < C; c++)
      for (let t = 0; t < T; t++)
        for (let p = 0; p < FRAME; p++) {
          const n = (c * T + t) * FRAME + p;
          let v = original[n] + a * (altered[n] - original[n]);
          const extra = paintLayer[c * FRAME + p];
          if (extra) v = Math.min(manifest.hi[c], Math.max(manifest.lo[c], v + extra));
          x[n] = v;
        }
    return x;
  }

  // Recompute. While the models are busy, remember only that something changed.
  async function update() {
    $("blendValue").textContent = `${$("blend").value}%`;
    if (!altered) return;
    mixed = compose();
    if (busy) { dirty = true; return; }
    busy = true;
    do {
      dirty = false;
      const mine = selection;
      const { results, ms } = await evaluate(state.clip, mixed);
      if (mine !== selection) { dirty = altered !== null; continue; }
      results.forEach((r, i) => liveBars[i].set(r.score));
      drawTraces(results);
      $("timing").textContent = TEXT.live.timing(ms);
    } while (dirty);
    busy = false;
  }

  const svg = (tag, attributes) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
    return node;
  };
  const traces = manifest.examples.map((_, n) => manifest.models.map((model) => {
    const before = svg("path", { class: "before" }), after = svg("path", { class: "after" });
    const cursor = svg("line", { y1: 0, y2: 60, visibility: "hidden" });
    const chart = svg("svg", { viewBox: "0 0 100 60", preserveAspectRatio: "none", role: "img", "aria-label": `${model.label}, ${TEXT.live.cell(n + 1)}` });
    chart.append(before, after, cursor);
    const cell = { chart, before, after, data: null };
    const point = (event) => {
      if (!cell.data) return;
      const box = chart.getBoundingClientRect();
      const count = cell.data.original.length;
      const i = Math.round(Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * (count - 1));
      const x = (100 * i) / (count - 1);
      cursor.setAttribute("x1", x);
      cursor.setAttribute("x2", x);
      cursor.setAttribute("visibility", "visible");
      $("readout").textContent = `${model.label}, ${TEXT.live.cell(n + 1)} · ` +
        TEXT.live.readout(i / manifest.fps, cell.data.original[i], cell.data.now[i]);
    };
    chart.addEventListener("pointermove", point);
    chart.addEventListener("pointerdown", point);
    chart.addEventListener("pointerleave", () => cursor.setAttribute("visibility", "hidden"));
    return cell;
  }));
  $("traces").append(el("span"), ...manifest.models.map((m) => el("strong", {}, m.label)));
  traces.forEach((row, n) => $("traces").append(el("span", {}, TEXT.live.cell(n + 1)), ...row.map((c) => c.chart)));

  function drawTraces(results) {
    traces.forEach((row, n) => {
      const top = Math.max(0.1, ...results.flatMap((r) => [...r.traces[n].original, ...r.traces[n].now]));
      row.forEach((cell, i) => {
        cell.data = results[i].traces[n];
        const path = (values) => values.map((v, t) =>
          `${t ? "L" : "M"}${(100 * t) / (values.length - 1)} ${58 - (56 * v) / top}`).join("");
        cell.before.setAttribute("d", path(cell.data.original));
        cell.after.setAttribute("d", path(cell.data.now));
      });
    });
  }

  segmented($("brushes"), Object.entries(TEXT.live.brushes), () => brush, (v) => { brush = v; });
  $("blend").oninput = update;
  $("clear").onclick = () => { paintLayer.fill(0); update(); };

  const canvas = $("paint");
  let stroke = null;
  const dab = (event) => {
    const box = canvas.getBoundingClientRect();
    const x = Math.floor(((event.clientX - box.left) / box.width) * W);
    const y = Math.floor(((event.clientY - box.top) / box.height) * H);
    let changed = false;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const px = x + dx, py = y + dy, p = py * W + px;
        if (Math.abs(dx) + Math.abs(dy) > 1 || px < 0 || px >= W || py < 0 || py >= H || stroke.has(p)) continue;
        stroke.add(p);
        changed = true;
        for (let c = 0; c < C; c++)
          paintLayer[c * FRAME + p] = Math.max(-4, Math.min(4, paintLayer[c * FRAME + p] + 0.8 * BRUSHES[brush][c]));
      }
    if (changed) update();
  };
  canvas.onpointerdown = (event) => { canvas.setPointerCapture(event.pointerId); stroke = new Set(); dab(event); };
  canvas.onpointermove = (event) => { if (stroke) dab(event); };
  canvas.onpointerup = canvas.onpointercancel = () => { stroke = null; };

  // ---------- playback ----------
  let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let time = 0.5 * T, last = performance.now();
  const label = () => { $("play").textContent = playing ? TEXT.game.pause : TEXT.game.play; };
  $("play").onclick = () => { playing = !playing; label(); };
  label();
  const tick = (now) => {
    if (playing) time = (time + (Math.min(100, now - last) / 1000) * manifest.fps * ($("slow").checked ? 0.2 : 1)) % T;
    last = now;
    const frame = Math.floor(time);
    draw($("original"), original, frame);
    draw($("altered"), altered || original, frame);
    draw(canvas, mixed || original, frame);
    $("playhead").style.left = `calc(${(100 * frame) / (T - 1)}% - 2px)`;
    requestAnimationFrame(tick);
  };

  $("game").hidden = $("live").hidden = false;
  select({});
  requestAnimationFrame(tick);
})();
