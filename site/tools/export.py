"""Write the page's data files from the checkpoints and saved clips.

Run from the repository root:  .venv/bin/python site/tools/export.py
Add --check DIR to also save PyTorch reference outputs for tools/check.mjs.
"""

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/seed-control"))

import numpy as np
import torch
import torch.nn.functional as F
from openretina.modules.layers.convolutions import compute_temporal_kernel

from impostors import freeze_readout
from train import CACHE, MOVIE, RESULTS, load_shipped

OUT = ROOT / "site/data"
# Checkpoint name -> (id used on the page and in data files, label).
MODELS = {"cnn": ("cnn1", "CNN 1"), "cnn_old": ("cnn2", "CNN 2"), "gru": ("cnn3", "CNN 3")}
# To add a new kind of clip: add it here (files CACHE/<id>-<builder>-0.npz) and in content.js.
SETS = ["smooth_large", "noise"]


class Blob:
    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, tensor):
        a = np.asarray(tensor.detach().numpy(), dtype="<f4")
        entry = {"offset": self.size, "shape": list(a.shape)}
        self.parts.append(a.tobytes())
        self.size += a.size
        return entry


def readout_parts(model, example):
    """Per-neuron channel weights and spatial masks, as in impostors.freeze_readout."""
    channels, _, height, width = model.core(example).shape[1:]
    pixels = height * width
    feats, masks, biases = [], [], []
    for key in model.readout.readout_keys():
        layer = model.readout[key]
        features = layer.features.reshape(channels, -1)
        if hasattr(layer, "sample_grid"):
            image = torch.eye(pixels).reshape(1, pixels, height, width)
            grid = layer.sample_grid(1, sample=False)
            spatial = F.grid_sample(image, grid, align_corners=layer.align_corners)[0, :, :, 0]
        else:
            spatial = layer.masks.reshape(pixels, -1)
            if layer.positive:
                features = features.clamp_min(0)
            features = features * layer.scale_param
        feats.append(features)
        masks.append(spatial)
        biases.append(layer.bias)
    return torch.cat(feats, 1), torch.cat(masks, 1), torch.cat(biases)


def layers(model, blob):
    out = []
    for name, block in model.core.features.named_children():
        if name == "projection":
            conv = block[0].conv
            assert conv.bias is None
            out.append({"type": "mix", "weight": blob.add(conv.weight[:, :, 0, 0, 0])})
            continue
        conv, norm = block.conv, block.norm
        assert conv.bias is None and conv.stride == 1
        temporal = compute_temporal_kernel(conv._log_speed_default, conv.sin_weights, conv.cos_weights,
                                           conv.temporal_kernel_size, conv.subsampling_factor)
        scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        shift = norm.bias - norm.running_mean * scale
        if hasattr(block, "bias"):
            shift = shift + block.bias.bias.flatten()
        padding = conv.padding if isinstance(conv.padding, (list, tuple)) else [conv.padding] * 3
        assert padding[0] == 0 and padding[1] == padding[2]
        out.append({"type": "conv", "pad": padding[1],
                    "spatial": blob.add(conv.weight_spatial[:, :, 0]),
                    "temporal": blob.add(temporal[..., 0, 0]),
                    "scale": blob.add(scale), "shift": blob.add(shift)})
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("ignore", message="No data key provided")
    OUT.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text())
    starts = results["clip_start_frames"]

    models = {name: load_shipped(name).eval() for name in MODELS}
    order = models["cnn"].readout.readout_keys()
    perf = torch.stack([torch.cat([m.data_info["pretrained_performance"][k].flatten() for k in order])
                        for m in models.values()])
    cells = torch.where(perf.amin(0) > 0.5)[0]
    cells = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))]
    held = cells[1::2]
    assert len(held) == results["cells"]["score"]

    with MOVIE.open("rb") as file:
        movie = torch.as_tensor(pickle.load(file)["test"], dtype=torch.float32)
    clips = torch.stack([movie[:, s:s + 60] for s in starts])

    blob, info, examples = Blob(), [], None
    predict = {}
    for name, (ident, label) in MODELS.items():
        model = models[name]
        predict[name] = freeze_readout(model, clips)
        sd = predict[name](movie[None])[0].std(0) + 1e-3
        base = predict[name](clips)
        reference = torch.stack([((base - base.roll(i, 0)) / sd).square().mean(1) for i in (1, 2, 3)]).mean(0)
        if examples is None:
            # Three scoring neurons the first model finds most lively on these clips, shown as traces.
            examples = torch.argsort(base[..., held].std(1).mean(0), descending=True)[:3]
        feats, masks, bias = readout_parts(model, clips[:1])
        info.append({
            "id": ident, "label": label, "cut": int(getattr(model.core, "_cut_first_n_frames", 0)),
            "layers": layers(model, blob),
            "features": blob.add(feats[:, held].T), "masks": blob.add(masks[:, held].T),
            "bias": blob.add(bias[held]), "sd": blob.add(sd[held]),
            "reference": [float(v) for v in reference[:, held].mean(1)],
        })
    (OUT / "models.bin").write_bytes(b"".join(blob.parts))

    lo, hi = movie.amin((1, 2, 3)), movie.amax((1, 2, 3))
    # Originals: int16. Altered clips: int8 difference from the original, one scale per clip.
    step = float(clips.abs().max()) / 32767
    original_q = np.round(clips.numpy() / step).astype("<i2")
    (OUT / "originals.bin").write_bytes(original_q.tobytes())
    original = original_q.astype(np.float32) * np.float32(step)
    manifest = {
        "shape": [2, 60, 18, 16], "fps": 30, "originalStep": step,
        "lo": lo.tolist(), "hi": hi.tolist(), "starts": starts,
        "neurons": int(len(held)), "examples": examples.tolist(),
        "models": [{"id": i, "label": l} for i, l in MODELS.values()], "sets": {},
    }
    for kind in SETS:
        manifest["sets"][kind] = {}
        for name, (ident, _) in MODELS.items():
            with np.load(CACHE / f"{kind}-{name}-0.npz") as bundle:
                assert np.array_equal(bundle["original"], clips.numpy())
                delta = bundle["impostor"] - original
            scale = np.abs(delta).max((1, 2, 3, 4)) / 127
            q = np.round(delta / scale[:, None, None, None, None]).astype(np.int8)
            path = f"{kind}-{ident}.bin"
            (OUT / path).write_bytes(q.tobytes())
            batch = results["impostors"][kind][name]["batches"][0]
            manifest["sets"][kind][ident] = {
                "file": path, "scale": [float(s) for s in scale],
                "published": {i: batch["held_pct"][o] for o, (i, _) in MODELS.items()},
            }
    (OUT / "models.json").write_text(json.dumps(info, separators=(",", ":")))
    (OUT / "clips.json").write_text(json.dumps(manifest, separators=(",", ":")))

    if args.check:
        args.check.mkdir(parents=True, exist_ok=True)
        x = torch.cat([clips[[0, 4, 9]]] + [torch.from_numpy(np.load(CACHE / f"{k}-{n}-0.npz")["impostor"][[2]])
                                            for k in SETS for n in MODELS])
        x.numpy().astype("<f4").tofile(args.check / "inputs.bin")
        for name, model in models.items():
            model(x)[..., held].numpy().astype("<f4").tofile(args.check / f"{MODELS[name][0]}.bin")
    print("frames out", predict["cnn"](clips[:1]).shape[1], "weights bytes", blob.size * 4)


if __name__ == "__main__":
    main()
