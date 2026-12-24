// The three networks, in plain JavaScript. Runs as a Web Worker in the page and
// is imported by tools/check.mjs, which compares it with PyTorch.
(function () {
  const C = 2, T = 60, H = 18, W = 16;

  function load(info, buffer) {
    const all = new Float32Array(buffer);
    const get = (e) => all.subarray(e.offset, e.offset + e.shape.reduce((a, b) => a * b, 1));
    return info.map((m) => {
      const [neurons, channels] = m.features.shape;
      const pixels = m.masks.shape[1];
      const masks = get(m.masks);
      // Each neuron looks at only some positions; skip the exact zeros.
      const where = [];
      for (let n = 0; n < neurons; n++) {
        const list = [];
        for (let p = 0; p < pixels; p++) if (masks[n * pixels + p] !== 0) list.push(p);
        where.push(list);
      }
      return {
        id: m.id, neurons, channels, pixels, masks, where, cut: m.cut,
        cells: Array.from({ length: neurons }, (_, n) => n),
        features: get(m.features), bias: get(m.bias), sd: get(m.sd), reference: m.reference,
        layers: m.layers.map((l) =>
          l.type === "mix"
            ? { type: "mix", out: l.weight.shape[0], weight: get(l.weight) }
            : {
                type: "conv", pad: l.pad, out: l.spatial.shape[0], k: l.spatial.shape[2],
                kt: l.temporal.shape[2], spatial: get(l.spatial), temporal: get(l.temporal),
                scale: get(l.scale), shift: get(l.shift),
              }),
      };
    });
  }

  const elu = (v) => (v > 0 ? v : Math.exp(v) - 1);

  function conv(layer, x) {
    const { pad, out, k, kt, spatial, temporal, scale, shift } = layer;
    const { data, channels, frames } = x;
    const h = x.h + 2 * pad, w = x.w + 2 * pad;
    const oh = h - k + 1, ow = w - k + 1, ot = frames - kt + 1, area = oh * ow;
    let input = data;
    if (pad) {
      input = new Float32Array(channels * frames * h * w);
      for (let c = 0; c < channels; c++)
        for (let t = 0; t < frames; t++)
          for (let y = 0; y < x.h; y++) {
            const from = ((c * frames + t) * x.h + y) * x.w;
            input.set(data.subarray(from, from + x.w), ((c * frames + t) * h + y + pad) * w + pad);
          }
    }
    const result = new Float32Array(out * ot * area);
    const maps = new Float32Array(frames * area);
    for (let o = 0; o < out; o++) {
      for (let i = 0; i < channels; i++) {
        const sAt = (o * channels + i) * k * k;
        for (let t = 0, at = 0; t < frames; t++)
          for (let y = 0; y < oh; y++) {
            const row = ((i * frames + t) * h + y) * w;
            for (let xx = 0; xx < ow; xx++) {
              let sum = 0;
              for (let ky = 0, s = sAt; ky < k; ky++) {
                const from = row + ky * w + xx;
                for (let kx = 0; kx < k; kx++) sum += spatial[s++] * input[from + kx];
              }
              maps[at++] = sum;
            }
          }
        const tAt = (o * channels + i) * kt;
        for (let lag = 0; lag < kt; lag++) {
          const weight = temporal[tAt + lag];
          let to = o * ot * area;
          let from = lag * area;
          for (let n = 0; n < ot * area; n++) result[to++] += weight * maps[from++];
        }
      }
      for (let n = o * ot * area, end = n + ot * area; n < end; n++)
        result[n] = elu(scale[o] * result[n] + shift[o]);
    }
    return { data: result, channels: out, frames: ot, h: oh, w: ow };
  }

  function mix(layer, x) {
    const size = x.frames * x.h * x.w;
    const result = new Float32Array(layer.out * size);
    for (let o = 0; o < layer.out; o++) {
      for (let i = 0; i < x.channels; i++) {
        const weight = layer.weight[o * x.channels + i];
        for (let n = 0; n < size; n++) result[o * size + n] += weight * x.data[i * size + n];
      }
      for (let n = o * size; n < (o + 1) * size; n++) result[n] = elu(result[n]);
    }
    return { ...x, data: result, channels: layer.out };
  }

  // Recordings from left eyes saw the movie mirrored left to right.
  function mirror(clip) {
    const out = new Float32Array(clip.length);
    for (let row = 0; row < clip.length; row += W)
      for (let x = 0; x < W; x++) out[row + x] = clip[row + W - 1 - x];
    return out;
  }

  // clip: Float32Array [colour, frame, row, column], as the cells in `cells` saw it.
  // Returns [time, index into cells].
  function run(model, clip, cells = model.cells) {
    let x = { data: clip, channels: C, frames: T, h: H, w: W };
    for (const layer of model.layers) x = layer.type === "mix" ? mix(layer, x) : conv(layer, x);
    const { channels, pixels, masks, where, features, bias } = model;
    const times = x.frames - model.cut;
    const result = new Float32Array(times * cells.length);
    cells.forEach((n, k) => {
      const list = where[n];
      for (let t = 0; t < times; t++) {
        let sum = bias[n];
        for (let c = 0; c < channels; c++) {
          const base = (c * x.frames + t + model.cut) * pixels;
          let pooled = 0;
          for (let j = 0; j < list.length; j++)
            pooled += masks[n * pixels + list[j]] * x.data[base + list[j]];
          sum += features[n * channels + c] * pooled;
        }
        result[t * cells.length + k] = sum > 30 ? sum : Math.log1p(Math.exp(sum));
      }
    });
    return result;
  }

  // Summed squared change over some cells, each scaled by its variation over the test scenes.
  function change(model, response, original, cells = model.cells) {
    let total = 0;
    for (let n = 0; n < response.length; n++) {
      const d = (response[n] - original[n]) / model.sd[cells[n % cells.length]];
      total += d * d;
    }
    return total;
  }

  // Mean squared change as a percentage of the change to the other clips.
  const percent = (model, clipIndex, total, times) =>
    (100 * total) / (times * model.neurons) / model.reference[clipIndex];

  // Split the cells by which way round they saw the movie.
  function sides(model, left) {
    const mirrored = new Set(left);
    return [model.cells.filter((n) => !mirrored.has(n)), left];
  }

  const api = { load, run, change, percent, mirror, sides };
  globalThis.Retina = api;

  // Each worker holds one network and one side, so all of them can run at once.
  if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
    let model, cells, flipped;
    const originals = new Map(); // clip index -> response to the untouched clip
    globalThis.onmessage = ({ data }) => {
      if (data.type === "load") {
        model = load(data.info, data.weights)[data.index];
        cells = sides(model, data.left)[data.side];
        flipped = data.side === 1;
        return;
      }
      const see = (clip) => run(model, flipped ? mirror(clip) : clip, cells);
      if (!originals.has(data.clip)) originals.set(data.clip, see(data.original));
      const base = originals.get(data.clip);
      const response = see(data.input);
      globalThis.postMessage({
        id: data.id,
        total: change(model, response, base, cells),
        times: response.length / cells.length,
      });
    };
  }
})();
