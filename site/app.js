(async function () {
  const TEXT = window.TEXT;
  const C = 2, T = 60, H = 18, W = 16, SIZE = C * T * H * W, FRAME = H * W;
  const GAIN = 10; // how much the "change" picture amplifies differences
  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
  };

  // ---------- static text ----------
  const lookup = (path) => path.split(".").reduce((o, k) => o[k], TEXT);
  document.title = TEXT.title;
  for (const node of document.querySelectorAll("[data-text]")) node.textContent = lookup(node.dataset.text);
  const F = TEXT.findings;
  $("body").append(...F.body.map((p) => el("p", {}, p)));
  $("table").append(
    el("tr", {}, ...F.columns.map((c) => el("th", {}, c))),
    ...F.rows.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, c)))));
  $("more").append(...F.more.map((p) => el("p", {}, p)));
  $("limits").append(...F.limits.map((p) => el("li", {}, p)));
  $("credit").append(...TEXT.about.credit.map((p) =>
    typeof p === "string" ? p : el("a", { href: p.href }, p.text)));
  $("status").textContent = TEXT.loading;

  // ---------- data and models ----------
  const get = async (path, type) => {
    const response = await fetch(`data/${path}`);
    if (!response.ok) throw new Error(path);
    return response[type]();
  };
  const failed = () => {
    $("status").hidden = false;
    $("status").textContent = TEXT.loadError;
  };

  let manifest, info, originals, edits, workers, random = null;
  try {
    [manifest, info] = await Promise.all([get("clips.json", "json"), get("models.json", "json")]);
    const [weights, clips, changes] = await Promise.all(
      ["models.bin", "originals.bin", "edits.bin"].map((f) => get(f, "arrayBuffer")));
    originals = new Int16Array(clips);
    edits = new Int8Array(changes);
    // Two workers per network: one for right-eye cells, one for left-eye cells.
    workers = info.flatMap((_, index) => [0, 1].map((side) => {
      const worker = new Worker("model.js");
      worker.onerror = failed;
      worker.postMessage({ type: "load", info, weights, index, side, left: manifest.left });
      return worker;
    }));
  } catch {
    failed();
    return;
  }

  let nextId = 0;
  const waiting = workers.map((worker) => {
    const map = new Map();
    worker.onmessage = ({ data }) => { map.get(data.id)(data); map.delete(data.id); };
    return map;
  });
  // Score one clip against its original with all three networks.
  const evaluate = async (clip, input) => {
    const id = nextId++;
    const original = originalClip(clip);
    const began = performance.now();
    const parts = await Promise.all(workers.map((worker, i) => new Promise((resolve) => {
      waiting[i].set(id, resolve);
      worker.postMessage({ type: "run", id, clip, input, original });
    })));
    const scores = Object.fromEntries(info.map((m, i) => {
      const [a, b] = [parts[2 * i], parts[2 * i + 1]];
      return [m.id, (100 * (a.total + b.total)) / (a.times * manifest.neurons) / m.reference[clip]];
    }));
    return { scores, ms: performance.now() - began };
  };

  const originalClip = (i) => Float32Array.from(originals.subarray(i * SIZE, (i + 1) * SIZE), (v) => v * manifest.originalStep);
  const addChange = (data, example, scale) => {
    const x = originalClip(example.clip);
    for (let n = 0; n < SIZE; n++) x[n] += data[example.block * SIZE + n] * scale;
    return x;
  };

  // ---------- examples ----------
  const all = manifest.examples;
  const strength = (e) => e.scores[e.aimed];
  const ranked = [...all].sort((a, b) => strength(b) - strength(a));
  const median = (strength(ranked[Math.floor((all.length - 1) / 2)]) + strength(ranked[Math.ceil((all.length - 1) / 2)])) / 2;
  const typical = [...all].sort((a, b) => Math.abs(strength(a) - median) - Math.abs(strength(b) - median))[0];
  // The strongest comes first; the rest follow in a fixed mixed-up order.
  const order = [ranked[0], ...all.filter((e) => e !== ranked[0]).sort((a, b) => ((a.block * 17) % 31) - ((b.block * 17) % 31))];

  // ---------- pictures ----------
  let view = "grey";
  const TOP = [2.4, 3.6]; // brightest value shown for green and ultraviolet
  const shade = (v, c) => 255 * Math.pow(Math.min(1, Math.max(0, (v - manifest.lo[c]) / (TOP[c] - manifest.lo[c]))), 0.65);
  const screens = [];
  const makeScreen = (container) => {
    const screen = { container, canvases: [] };
    screen.layout = () => {
      const labels = view === "grey" ? [TEXT.channels.green, TEXT.channels.uv] : [TEXT.channels.both];
      screen.canvases = labels.map((label) => el("canvas", { width: W, height: H, role: "img", ariaLabel: label }));
      container.replaceChildren(...screen.canvases.map((canvas, i) => el("figure", {}, canvas, el("figcaption", {}, labels[i]))));
    };
    // With `reference`, draw the amplified difference from it instead of the clip.
    screen.draw = (clip, frame, reference) => {
      const value = (p, c) => {
        const n = (c * T + frame) * FRAME + p;
        return reference
          ? 128 + (GAIN * 255 * (clip[n] - reference[n])) / (TOP[c] - manifest.lo[c])
          : shade(clip[n], c);
      };
      screen.canvases.forEach((canvas, i) => {
        const context = canvas.getContext("2d");
        const image = context.createImageData(W, H);
        for (let p = 0; p < FRAME; p++) {
          const g = value(p, view === "grey" ? i : 0);
          const other = view === "grey" ? g : value(p, 1);
          image.data.set([other, g, other, 255], 4 * p);
        }
        context.putImageData(image, 0, 0);
      });
    };
    screen.layout();
    screens.push(screen);
    return screen;
  };
  const stage = makeScreen($("stage"));
  const paintScreen = makeScreen($("canvasScreens"));

  const segmented = (container, options, current, choose) => {
    const buttons = options.map(([value, label]) => {
      const button = el("button", { type: "button" }, label);
      button.onclick = () => { choose(value); paint(); };
      container.append(button);
      return [value, button];
    });
    const paint = () => buttons.forEach(([v, b]) => b.setAttribute("aria-pressed", v === current()));
    paint();
    return paint;
  };

  // ---------- bars ----------
  const bar = (container) => {
    const name = el("strong"), tag = el("span", { className: "note" }), value = el("span", { className: "value" });
    const fill = el("div", { className: "fill" }), mark = el("div", { className: "mark" });
    const note = el("div", { className: "note" });
    container.append(el("div", { className: "bar" },
      el("div", { className: "label" }, el("span", {}, name, " ", tag), value),
      el("div", { className: "track" }, fill, mark), note));
    return {
      name, tag, note,
      set(score, top = 100) {
        value.textContent = score === null ? "…" : TEXT.percent(score);
        fill.style.width = score === null ? "0" : `${(100 * score) / top}%`;
        mark.style.left = `${(100 * 100) / top}%`;
      },
    };
  };
  const answerBars = manifest.models.map(() => bar($("answerBars")));
  const copyBars = manifest.copies.map(() => bar($("copyBars")));
  const liveBars = manifest.models.map((id) => {
    const b = bar($("liveBars"));
    b.name.textContent = TEXT.names[id];
    return b;
  });

  // ---------- the question ----------
  const answers = new Map(); // example -> the visitor's answer
  let index = 0, example, original, edited, token = 0;
  let shown = "original", held = false;

  const paintWhich = segmented($("which"), [["original", TEXT.game.original], ["edited", TEXT.game.edited]],
    () => (held ? (shown === "original" ? "edited" : "original") : shown), (v) => { shown = v; });
  const hold = (on) => { if (held !== on) { held = on; paintWhich(); } };
  $("stage").onpointerdown = (e) => { if (e.target.tagName === "CANVAS") hold(true); };
  for (const type of ["pointerup", "pointercancel"]) addEventListener(type, () => hold(false));
  $("stage").onpointerleave = () => hold(false);
  $("stage").oncontextmenu = (e) => e.preventDefault();

  const paintAnswers = segmented($("answers"), Object.entries(TEXT.game.answers),
    () => answers.get(example), (v) => { answers.set(example, v); reveal(); });

  function show(i) {
    index = (i + order.length) % order.length;
    example = order[index];
    token++;
    original = originalClip(example.clip);
    edited = addChange(edits, example, example.editScale);
    shown = "original";
    paintWhich();
    paintAnswers();
    paintLayer.fill(0);
    $("strength").value = 100;
    mixed = null;
    $("exampleName").textContent = TEXT.game.example(index + 1, order.length);
    $("answer").hidden = true;
    $("live").hidden = true;
    $("locked").hidden = false;
    $("hint").textContent = "";
    if (answers.has(example)) reveal();
  }

  async function reveal() {
    const mine = ++token, current = example;
    $("hint").textContent = TEXT.game.working;
    const { scores } = await evaluate(current.clip, edited);
    if (mine !== token) return;
    $("hint").textContent = "";
    $("youSaid").textContent = TEXT.game.youSaid[answers.get(current)];
    $("verdict").textContent = TEXT.game.verdict(current.hidden, scores[current.hidden], current.aimed, scores[current.aimed]);
    const top = Math.max(100, ...Object.values(scores), ...manifest.copies.map((id) => current.scores[id]));
    manifest.models.forEach((id, i) => {
      const b = answerBars[i];
      b.name.textContent = TEXT.names[id];
      b.tag.textContent = TEXT.game.roles[id === current.aimed ? "aimed" : id === current.hidden ? "hidden" : "other"];
      b.note.textContent = TEXT.game.random(current.randomScores[id]);
      b.set(scores[id], top);
    });
    manifest.copies.forEach((id, i) => {
      copyBars[i].name.textContent = TEXT.names[id];
      copyBars[i].note.textContent = TEXT.game.random(current.randomScores[id]);
      copyBars[i].set(current.scores[id], top);
    });
    $("rank").textContent = TEXT.game.rank(ranked.indexOf(current) + 1, all.length);
    $("answer").hidden = false;
    $("findings").hidden = false;
    $("locked").hidden = true;
    $("live").hidden = false;
    update();
  }

  const jump = (target) => {
    show(order.indexOf(target));
    $("game").scrollIntoView({ behavior: "smooth" });
  };
  $("prev").onclick = () => show(index - 1);
  $("next").onclick = () => show(index + 1);
  $("nextAfter").onclick = () => jump(order[(index + 1) % order.length]);
  $("typical").onclick = () => jump(typical);
  $("weakest").onclick = () => jump(ranked[ranked.length - 1]);
  $("prev").ariaLabel = TEXT.game.previous;
  $("next").ariaLabel = TEXT.game.next;
  $("method").textContent = TEXT.about.method(manifest.neurons);

  // ---------- playground ----------
  const paintLayer = new Float32Array(C * FRAME);
  let brush = "brighter", editKind = "aimed", shows = "clip", mixed = null, busy = false, dirty = false;
  const BRUSHES = { brighter: [1, 1], darker: [-1, -1], green: [1, -1], uv: [-1, 1] };

  function compose(change) {
    const a = $("strength").value / 100;
    const x = new Float32Array(SIZE);
    for (let c = 0; c < C; c++)
      for (let t = 0; t < T; t++)
        for (let p = 0; p < FRAME; p++) {
          const n = (c * T + t) * FRAME + p;
          let v = original[n] + a * (change[n] - original[n]);
          const extra = paintLayer[c * FRAME + p];
          if (extra) v = Math.min(manifest.hi[c], Math.max(manifest.lo[c], v + extra));
          x[n] = v;
        }
    return x;
  }

  const randomClip = async () => {
    random ??= get("random.bin", "arrayBuffer").then((b) => new Int8Array(b));
    try {
      return addChange(await random, example, example.randomScale);
    } catch (error) {
      random = null;
      throw error;
    }
  };

  // Recompute. While the models are busy, remember only that something changed.
  async function update() {
    $("strengthValue").textContent = `${$("strength").value}%`;
    if ($("live").hidden) return;
    if (busy) { dirty = true; return; }
    busy = true;
    try {
      do {
        dirty = false;
        const mine = token;
        const change = editKind === "aimed" ? edited : await randomClip();
        if (mine !== token) { dirty = !$("live").hidden; continue; }
        mixed = compose(change);
        const { scores, ms } = await evaluate(example.clip, mixed);
        if (mine !== token) { dirty = !$("live").hidden; continue; }
        const top = Math.max(100, ...Object.values(scores));
        manifest.models.forEach((id, i) => liveBars[i].set(scores[id], top));
        $("timing").textContent = TEXT.live.timing(ms);
      } while (dirty);
    } catch {
      failed();
    }
    busy = false;
  }

  segmented($("shows"), [["clip", TEXT.live.showClip], ["diff", TEXT.live.showDiff(GAIN)]], () => shows,
    (v) => { shows = v; $("diffNote").hidden = v !== "diff"; });
  segmented($("editKinds"), [["aimed", TEXT.live.aimed], ["random", TEXT.live.random]], () => editKind,
    (v) => { editKind = v; update(); });
  segmented($("brushes"), Object.entries(TEXT.live.brushes), () => brush, (v) => { brush = v; });
  segmented($("views"), [["grey", TEXT.view.grey], ["colour", TEXT.view.colour]], () => view,
    (v) => { view = v; screens.forEach((s) => s.layout()); });
  $("views").ariaLabel = TEXT.view.label;
  $("strength").oninput = update;
  $("clear").onclick = () => { paintLayer.fill(0); update(); };

  let stroke = null;
  const dab = (event) => {
    const box = stroke.box;
    const x = Math.floor(((event.clientX - box.left) / box.width) * W);
    const y = Math.floor(((event.clientY - box.top) / box.height) * H);
    let changed = false;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const px = x + dx, py = y + dy, p = py * W + px;
        if (Math.abs(dx) + Math.abs(dy) > 1 || px < 0 || px >= W || py < 0 || py >= H || stroke.done.has(p)) continue;
        stroke.done.add(p);
        changed = true;
        for (let c = 0; c < C; c++)
          paintLayer[c * FRAME + p] = Math.max(-4, Math.min(4, paintLayer[c * FRAME + p] + 0.8 * BRUSHES[brush][c]));
      }
    if (changed) update();
  };
  const surface = $("canvasScreens");
  surface.onpointerdown = (event) => {
    if (event.target.tagName !== "CANVAS") return;
    surface.setPointerCapture(event.pointerId);
    stroke = { box: event.target.getBoundingClientRect(), done: new Set() };
    dab(event);
  };
  surface.onpointermove = (event) => { if (stroke) dab(event); };
  surface.onpointerup = surface.onpointercancel = () => { stroke = null; };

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
    const which = held ? (shown === "original" ? "edited" : "original") : shown;
    stage.draw(which === "original" ? original : edited, frame);
    if (!$("live").hidden) paintScreen.draw(mixed || original, frame, shows === "diff" ? original : null);
    $("playhead").style.left = `calc(${(100 * frame) / (T - 1)}% - 2px)`;
    requestAnimationFrame(tick);
  };

  $("status").hidden = true;
  $("game").hidden = false;
  show(0);
  requestAnimationFrame(tick);
})();
