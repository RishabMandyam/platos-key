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
    $("findings").hidden = false;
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
  const kinds = new Map([[typical, "typical"], [ranked[0], "strongest"], [ranked[ranked.length - 1], "weakest"]]);
  // A typical one comes first; the rest follow in a fixed mixed-up order.
  const order = [typical, ...all.filter((e) => e !== typical).sort((a, b) => ((a.block * 17) % 31) - ((b.block * 17) % 31))];

  // ---------- pictures ----------
  let view = "grey";
  const TOP = [2.4, 3.6]; // brightest value shown for green and ultraviolet
  const shade = (v, c) => 255 * Math.pow(Math.min(1, Math.max(0, (v - manifest.lo[c]) / (TOP[c] - manifest.lo[c]))), 0.65);
  const screens = [];
  const ids = new WeakMap(); // numbers each clip, so an unchanged picture is not redrawn
  let lastId = 0;
  // `version` names what is on screen, so the two light channels are not mistaken for two versions.
  const makeScreen = (container, version, paintable = false) => {
    const screen = { container, canvases: [], drawn: "" };
    let labels, captions, frames;
    screen.layout = () => {
      labels = view === "grey" ? [TEXT.channels.green, TEXT.channels.uv] : [TEXT.channels.both];
      screen.canvases = labels.map(() => el("canvas", { width: W, height: H }));
      captions = labels.map(() => el("figcaption"));
      frames = screen.canvases.map((canvas, i) => el("div", { className: "frame", role: paintable ? "application" : "img" },
        canvas, ...(paintable ? [el("div", { className: "cursor" })] : [])));
      if (paintable) frames.forEach((frame, i) => { frame.tabIndex = 0; frame.ariaLabel = TEXT.live.surface(labels[i]); });
      container.replaceChildren(...frames.map((frame, i) => el("figure", {}, frame, captions[i])));
      screen.drawn = "";
      screen.name();
    };
    screen.name = () => captions.forEach((caption, i) => {
      caption.textContent = TEXT.game.caption(version(), labels[i]);
      if (!paintable) frames[i].ariaLabel = caption.textContent;
    });
    // With `reference`, draw the amplified difference from it instead of the clip.
    screen.draw = (clip, frame, reference) => {
      const key = [ids.get(clip) ?? ids.set(clip, ++lastId).get(clip), frame, !!reference].join();
      if (key === screen.drawn) return;
      screen.drawn = key;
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
  let shown = "original", held = false, shows = "clip";
  const visible = () => (held ? (shown === "original" ? "edited" : "original") : shown);
  const stage = makeScreen($("stage"), () => TEXT.game[visible()]);
  const paintScreen = makeScreen($("canvasScreens"), () => TEXT.live[shows === "diff" ? "change" : "yours"], true);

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
  // The scale runs to 125% and only grows, in steps, if a score passes the end of it.
  const scaleEnd = (scores) => {
    const highest = Math.max(...scores);
    return [125, 250, 500, 1000, 2500, 5000].find((end) => highest <= end) ?? highest;
  };
  const axis = (container) => {
    const hundred = el("span", {}, "100%"), end = el("span", { className: "end" });
    container.append(el("div", { className: "axis", ariaHidden: "true" }, el("span", { className: "start" }, "0"), hundred, end));
    return (top) => {
      hundred.style.left = `${10000 / top}%`;
      hundred.hidden = top > 1000;
      end.textContent = `${Math.round(top)}%`;
    };
  };
  const bar = (container) => {
    const name = el("strong"), tag = el("span", { className: "note" }), value = el("span", { className: "value" });
    const fill = el("div", { className: "fill" }), mark = el("div", { className: "mark" });
    const note = el("div", { className: "note" });
    container.append(el("div", { className: "bar" },
      el("div", { className: "label" }, el("span", {}, name, " ", tag), value),
      el("div", { className: "track" }, fill, mark), note));
    return {
      name, tag, note,
      set(score, top) {
        value.textContent = TEXT.percent(score);
        fill.style.width = `${(100 * score) / top}%`;
        mark.style.left = `${(100 * 100) / top}%`;
      },
    };
  };
  const answerBars = manifest.models.map(() => bar($("answerBars")));
  const answerAxis = axis($("answerBars"));
  const copyBars = manifest.copies.map(() => bar($("copyBars")));
  const copyAxis = axis($("copyBars"));
  const liveBars = manifest.models.map((id) => {
    const b = bar($("liveBars"));
    b.name.textContent = TEXT.names[id];
    return b;
  });
  const liveAxis = axis($("liveBars"));

  // ---------- the question ----------
  const answers = new Map(); // example -> the visitor's answer
  let index = 0, example, original, edited, token = 0;

  const paintWhich = segmented($("which"), [["original", TEXT.game.original], ["edited", TEXT.game.edited]],
    visible, (v) => { shown = v; stage.name(); });
  $("which").ariaLabel = TEXT.game.which;
  const hold = (on) => { if (held !== on) { held = on; paintWhich(); stage.name(); } };
  $("stage").onpointerdown = (e) => { if (e.target.tagName === "CANVAS") hold(true); };
  for (const type of ["pointerup", "pointercancel"]) addEventListener(type, () => hold(false));
  $("stage").onpointerleave = () => hold(false);
  $("stage").oncontextmenu = (e) => e.preventDefault();

  const paintAnswers = segmented($("answers"), Object.entries(TEXT.game.answers),
    () => answers.get(example), (v) => { answers.set(example, v); reveal(); });
  $("skip").onclick = () => { answers.set(example, "skip"); paintAnswers(); reveal(); };

  function show(i) {
    index = (i + order.length) % order.length;
    example = order[index];
    token++;
    original = originalClip(example.clip);
    edited = addChange(edits, example, example.editScale);
    shown = "original";
    paintWhich();
    stage.name();
    paintAnswers();
    paintLayer.fill(0);
    $("strength").value = 100;
    mixed = null;
    const kind = kinds.get(example);
    $("exampleName").textContent = TEXT.game.example(index + 1, order.length) + (kind ? ` (${TEXT.game.kinds[kind]})` : "");
    $("skip").hidden = false;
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
    const top = scaleEnd([...Object.values(scores), ...manifest.copies.map((id) => current.scores[id])]);
    answerAxis(top);
    copyAxis(top);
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
    $("skip").hidden = true;
    $("findings").hidden = false;
    $("locked").hidden = true;
    $("live").hidden = false;
    update();
  }

  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const jump = (target) => {
    show(order.indexOf(target));
    $("exampleName").focus({ preventScroll: true }); // also announces the new example
    $("game").scrollIntoView({ behavior: still ? "auto" : "smooth" });
  };
  $("prev").onclick = () => show(index - 1);
  $("next").onclick = () => show(index + 1);
  $("nextAfter").onclick = () => jump(order[(index + 1) % order.length]);
  $("strongest").onclick = () => jump(ranked[0]);
  $("weakest").onclick = () => jump(ranked[ranked.length - 1]);
  $("prev").ariaLabel = TEXT.game.previous;
  $("next").ariaLabel = TEXT.game.next;
  $("method").textContent = TEXT.about.method(manifest.neurons);

  // ---------- playground ----------
  const paintLayer = new Float32Array(C * FRAME);
  let brush = "brighter", editKind = "aimed", mixed = null, busy = false, dirty = false;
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

  // Tell screen readers the scores once they settle, not on every step of a slider.
  let speaking;
  const speak = (text) => {
    clearTimeout(speaking);
    speaking = setTimeout(() => { $("spoken").textContent = text; }, 700);
  };

  // Recompute. While the models are busy, remember only that something changed.
  async function update() {
    $("strengthValue").textContent = TEXT.live.strengthValue($("strength").value);
    $("strength").ariaValueText = $("strengthValue").textContent;
    if ($("live").hidden) return;
    $("liveBars").classList.add("stale");
    $("timing").textContent = TEXT.live.updating;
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
        const top = scaleEnd(Object.values(scores));
        liveAxis(top);
        manifest.models.forEach((id, i) => liveBars[i].set(scores[id], top));
        if (!dirty) {
          $("liveBars").classList.remove("stale");
          $("timing").textContent = TEXT.live.timing(ms);
          speak(TEXT.live.spoken(manifest.models.map((id) => [id, scores[id]])));
        }
      } while (dirty);
    } catch {
      failed();
    }
    busy = false;
  }

  segmented($("shows"), [["clip", TEXT.live.showClip], ["diff", TEXT.live.showDiff(GAIN)]], () => shows,
    (v) => { shows = v; $("diffNote").hidden = v !== "diff"; paintScreen.name(); });
  segmented($("editKinds"), [["aimed", TEXT.live.aimed], ["random", TEXT.live.random]], () => editKind,
    (v) => { editKind = v; update(); });
  segmented($("brushes"), Object.entries(TEXT.live.brushes), () => brush, (v) => { brush = v; });
  segmented($("views"), [["grey", TEXT.view.grey], ["colour", TEXT.view.colour]], () => view,
    (v) => { view = v; screens.forEach((s) => s.layout()); });
  $("views").ariaLabel = TEXT.view.label;
  $("strength").oninput = update;
  $("clear").onclick = () => { paintLayer.fill(0); update(); };

  // One dab: the chosen square and its four neighbours, each once per stroke.
  const dab = (x, y, done) => {
    let changed = false;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const px = x + dx, py = y + dy, p = py * W + px;
        if (Math.abs(dx) + Math.abs(dy) > 1 || px < 0 || px >= W || py < 0 || py >= H || done.has(p)) continue;
        done.add(p);
        changed = true;
        for (let c = 0; c < C; c++)
          paintLayer[c * FRAME + p] = Math.max(-4, Math.min(4, paintLayer[c * FRAME + p] + 0.8 * BRUSHES[brush][c]));
      }
    if (changed) update();
  };
  const surface = $("canvasScreens");
  let stroke = null;
  const drag = (event) => dab(
    Math.floor(((event.clientX - stroke.box.left) / stroke.box.width) * W),
    Math.floor(((event.clientY - stroke.box.top) / stroke.box.height) * H), stroke.done);
  surface.onpointerdown = (event) => {
    if (event.target.tagName !== "CANVAS") return;
    surface.setPointerCapture(event.pointerId);
    stroke = { box: event.target.getBoundingClientRect(), done: new Set() };
    drag(event);
  };
  surface.onpointermove = (event) => { if (stroke) drag(event); };
  surface.onpointerup = surface.onpointercancel = () => { stroke = null; };

  // The same with the keyboard: arrow keys move a square, Space or Enter paints.
  const spot = { x: W / 2, y: H / 2 };
  const moveCursor = () => surface.querySelectorAll(".cursor").forEach((cursor) => {
    cursor.style.left = `${(100 * spot.x) / W}%`;
    cursor.style.top = `${(100 * spot.y) / H}%`;
  });
  surface.addEventListener("focusin", moveCursor);
  surface.onkeydown = (event) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (step) {
      spot.x = Math.min(W - 1, Math.max(0, spot.x + step[0]));
      spot.y = Math.min(H - 1, Math.max(0, spot.y + step[1]));
      moveCursor();
    } else if (event.key === " " || event.key === "Enter") dab(spot.x, spot.y, new Set());
    else return;
    event.preventDefault();
  };

  // ---------- playback ----------
  let playing = !still;
  let time = 0.5 * T, last = performance.now();
  const label = () => { $("play").textContent = playing ? TEXT.game.pause : TEXT.game.play; };
  $("play").onclick = () => { playing = !playing; label(); };
  label();
  // Dragging the position slider pauses, so single frames can be compared.
  $("frame").max = T - 1;
  $("frame").ariaLabel = TEXT.game.frame;
  $("frame").oninput = () => { playing = false; time = +$("frame").value; label(); };
  const tick = (now) => {
    if (playing) time = (time + (Math.min(100, now - last) / 1000) * manifest.fps * ($("slow").checked ? 0.2 : 1)) % T;
    last = now;
    const frame = Math.floor(time);
    stage.draw(visible() === "original" ? original : edited, frame);
    if (!$("live").hidden) paintScreen.draw(mixed || original, frame, shows === "diff" ? original : null);
    if (playing) $("frame").value = frame;
    requestAnimationFrame(tick);
  };

  $("status").hidden = true;
  $("game").hidden = false;
  show(0);
  requestAnimationFrame(tick);
})();
