// Compare model.js with PyTorch, and the page's live scores with the research scores.
// Usage: .venv/bin/python site/tools/export.py --check DIR && node site/tools/check.mjs DIR
import { readFileSync } from "node:fs";
import "../model.js";

const data = new URL("../data/", import.meta.url);
const bytes = (url) => { const b = readFileSync(url); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const json = (name) => JSON.parse(readFileSync(new URL(name, data)));
const manifest = json("clips.json");
const models = Retina.load(json("models.json"), bytes(new URL("models.bin", data)));
const size = manifest.shape.reduce((a, b) => a * b);

// What each cell predicts, using the mirrored clip for left-eye recordings.
function respond(model, clip) {
  const [right, left] = Retina.sides(model, manifest.left);
  const parts = [[right, Retina.run(model, clip, right)], [left, Retina.run(model, Retina.mirror(clip), left)]];
  const times = parts[0][1].length / right.length;
  const all = new Float32Array(times * model.neurons);
  for (const [cells, part] of parts)
    for (let t = 0; t < times; t++) cells.forEach((n, k) => { all[t * model.neurons + n] = part[t * cells.length + k]; });
  return all;
}

const dir = process.argv[2];
if (dir) {
  const inputs = new Float32Array(bytes(`${dir}/inputs.bin`));
  const count = inputs.length / size;
  for (const model of models) {
    const expected = new Float32Array(bytes(`${dir}/${model.id}.bin`));
    let worst = 0, at = 0, ms = 0;
    for (let c = 0; c < count; c++) {
      const began = performance.now();
      const got = respond(model, inputs.subarray(c * size, (c + 1) * size));
      ms += performance.now() - began;
      for (let n = 0; n < got.length; n++) worst = Math.max(worst, Math.abs(got[n] - expected[at + n]));
      at += got.length;
    }
    if (at !== expected.length) throw new Error("size mismatch");
    console.log(`${model.id}: largest difference from PyTorch ${worst.toExponential(2)} over ${count} clips; ${(ms / count).toFixed(0)} ms per clip (both eyes) in Node`);
  }
}

const originals = new Int16Array(bytes(new URL("originals.bin", data)));
const original = (i) => Float32Array.from(originals.subarray(i * size, (i + 1) * size), (v) => v * manifest.originalStep);
const base = Array.from({ length: originals.length / size }, (_, i) => models.map((m) => respond(m, original(i))));

for (const [file, scaleKey, scoreKey] of [["edits.bin", "editScale", "scores"], ["random.bin", "randomScale", "randomScores"]]) {
  const delta = new Int8Array(bytes(new URL(file, data)));
  let worst = { points: -1 }, worstRelative = { relative: -1 }, compared = 0;
  for (const example of manifest.examples) {
    const x = original(example.clip);
    for (let n = 0; n < size; n++) x[n] += delta[example.block * size + n] * example[scaleKey];
    models.forEach((m, j) => {
      const response = respond(m, x);
      const got = Retina.percent(m, example.clip, Retina.change(m, response, base[example.clip][j]), response.length / m.neurons);
      const want = example[scoreKey][m.id];
      const points = Math.abs(got - want), relative = points / want;
      const where = `${example.hidden}-${example.aimed} clip ${example.clip}, scored by ${m.id}: page ${got.toFixed(3)}%, research ${want.toFixed(3)}%`;
      if (points > worst.points) worst = { points, where };
      if (relative > worstRelative.relative) worstRelative = { relative, where };
      compared++;
    });
  }
  console.log(`${file}: ${compared} scores compared with who_sees_it.json`);
  console.log(`   largest difference ${worst.points.toFixed(3)} points (${worst.where})`);
  console.log(`   largest relative difference ${(100 * worstRelative.relative).toFixed(2)}% (${worstRelative.where})`);
}
