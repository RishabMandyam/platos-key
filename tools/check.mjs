// Compare model.js with PyTorch and the page's scores with results.json.
// Usage: .venv/bin/python site/tools/export.py --check DIR && node site/tools/check.mjs DIR
import { readFileSync } from "node:fs";
import "../model.js";

const data = new URL("../data/", import.meta.url);
const bytes = (url) => { const b = readFileSync(url); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const json = (name) => JSON.parse(readFileSync(new URL(name, data)));
const manifest = json("clips.json");
const models = Retina.load(json("models.json"), bytes(new URL("models.bin", data)));
const size = manifest.shape.reduce((a, b) => a * b);

const dir = process.argv[2];
if (dir) {
  const inputs = new Float32Array(bytes(`${dir}/inputs.bin`));
  for (const model of models) {
    const expected = new Float32Array(bytes(`${dir}/${model.id}.bin`));
    let worst = 0, rel = 0, at = 0, ms = 0;
    const count = inputs.length / size;
    for (let c = 0; c < count; c++) {
      const began = performance.now();
      const got = Retina.run(model, inputs.subarray(c * size, (c + 1) * size));
      ms += performance.now() - began;
      for (let n = 0; n < got.length; n++) worst = Math.max(worst, Math.abs(got[n] - expected[at + n]));
      at += got.length;
    }
    if (at !== expected.length) throw new Error("size mismatch");
    console.log(`${model.id}: largest difference from PyTorch ${worst.toExponential(2)} over ${count} clips; ${(ms / count).toFixed(1)} ms per clip in Node`);
  }
}

const originals = new Int16Array(bytes(new URL("originals.bin", data)));
const original = (i) => Float32Array.from(originals.subarray(i * size, (i + 1) * size), (v) => v * manifest.originalStep);
const base = Array.from({ length: 12 }, (_, i) => models.map((m) => Retina.run(m, original(i))));
for (const [kind, builders] of Object.entries(manifest.sets)) {
  for (const [builder, set] of Object.entries(builders)) {
    const delta = new Int8Array(bytes(new URL(set.file, data)));
    const worst = {}, means = {};
    for (let i = 0; i < 12; i++) {
      const x = original(i);
      for (let n = 0; n < size; n++) x[n] += delta[i * size + n] * set.scale[i];
      models.forEach((m, j) => {
        const got = Retina.score(m, i, Retina.run(m, x), base[i][j]);
        const want = set.published[m.id][i];
        const drift = Math.abs(got - want);
        if (!worst[m.id] || drift > worst[m.id].drift) worst[m.id] = { drift, rel: drift / want, got, want };
        means[m.id] = (means[m.id] || 0) + (got - want) / 12;
      });
    }
    console.log(kind, "built on", builder);
    for (const id in worst) {
      const w = worst[id];
      console.log(`   scored by ${id}: largest drift ${w.drift.toFixed(4)} points (page ${w.got.toFixed(3)}%, results.json ${w.want.toFixed(3)}%), mean drift ${means[id].toExponential(1)}`);
    }
  }
}
