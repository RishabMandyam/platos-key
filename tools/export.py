"""Write the page's data files from the checkpoints and saved clips.

Run from the repository root:  .venv/bin/python site/tools/export.py
Add --check DIR to also save PyTorch reference outputs for tools/check.mjs.
Scoring follows research/divisive-clips/who_sees_it.py.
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
sys.path.insert(0, str(ROOT / "research/divisive-clips"))

import numpy as np
import torch
import torch.nn.functional as F
from openretina.modules.layers.convolutions import compute_temporal_kernel

from train import CACHE, MOVIE, load_shipped

CLIPS = ROOT / ".data/divisive-clips"
STORED = ROOT / "research/divisive-clips/who_sees_it.json"
OUT = ROOT / "site/data"
# Id used on the page -> checkpoint name.
MODELS = {"cnn1": "cnn", "cnn2": "cnn_old", "cnn3": "gru"}
COPIES = ["s17", "s29", "s41"]  # retrained copies of cnn1, shown from stored scores only
TIER = "near"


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
    """Per-neuron channel weights and spatial masks."""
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


def random_edit(x, original):
    """Same as who_sees_it.py: same spectrum and size as the edit, random phases."""
    axes = (2, 3, 4)
    d = (x - original).numpy()
    phase = np.angle(np.fft.fftn(np.random.default_rng(0).standard_normal(d.shape), axes=axes))
    z = np.fft.ifftn(np.abs(np.fft.fftn(d, axes=axes)) * np.exp(1j * phase), axes=axes).real
    z *= np.sqrt((d ** 2).mean(axes, keepdims=True) / (z ** 2).mean(axes, keepdims=True))
    return original + torch.tensor(z).float()


def quantize(delta):
    scale = np.abs(delta).max((1, 2, 3, 4)) / 127
    q = np.round(delta / scale[:, None, None, None, None]).astype(np.int8)
    return q, scale


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    stored = json.loads(STORED.read_text())

    models = {ident: load_shipped(name).eval() for ident, name in MODELS.items()}
    order = models["cnn1"].readout.readout_keys()
    perf = torch.stack([torch.cat([m.data_info["pretrained_performance"][k].flatten() for k in order])
                        for m in models.values()]).amin(0)
    cells = torch.where(perf > 0.5)[0]
    held = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))][1::2]
    with (CACHE / "responses.pkl").open("rb") as file:
        records = pickle.load(file)
    left = torch.tensor([records[k].session_kwargs["eye"] == "left"
                         for k in order for _ in records[k].test_response])
    with MOVIE.open("rb") as file:
        movie = torch.as_tensor(pickle.load(file)["test"]).float()
    scenes = torch.stack([movie[:, s:s + 150] for s in range(0, 750, 150)])
    original = torch.tensor(np.load(CLIPS / "original.npy")).float()

    def rate(model, x):  # left-eye recordings saw the mirrored movie
        return torch.where(left, model(x.flip(-1)), model(x))[..., held]

    blob, info = Blob(), []
    for number, (ident, model) in enumerate(models.items(), 1):
        sd = rate(model, scenes).flatten(0, 1).std(0) + 0.001
        base = rate(model, original) / sd
        reference = (base[:, None] - base).square().mean((2, 3)).sum(1) / 4
        feats, masks, bias = readout_parts(model, original[:1])
        info.append({
            "id": ident, "cut": int(getattr(model.core, "_cut_first_n_frames", 0)),
            "layers": layers(model, blob),
            "features": blob.add(feats[:, held].T), "masks": blob.add(masks[:, held].T),
            "bias": blob.add(bias[held]), "sd": blob.add(sd), "reference": reference.tolist(),
        })
    (OUT / "models.bin").write_bytes(b"".join(blob.parts))

    lo, hi = movie.amin((1, 2, 3)), movie.amax((1, 2, 3))
    # Originals: int16. Edits: int8 difference from the original, one scale per clip.
    step = float(original.abs().max()) / 32767
    original_q = np.round(original.numpy() / step).astype("<i2")
    (OUT / "originals.bin").write_bytes(original_q.tobytes())
    decoded = original_q.astype(np.float32) * np.float32(step)

    examples, blobs = [], {"edits": [], "random": []}
    for hidden in MODELS:
        for aimed in MODELS:
            if hidden == aimed:
                continue
            key = f"{hidden}-{aimed}-{TIER}"
            x = torch.tensor(np.load(CLIPS / f"{key}.npy")).float()
            edit_q, edit_scale = quantize(x.numpy() - decoded)
            random_q, random_scale = quantize(random_edit(x, original).numpy() - decoded)
            blobs["edits"].append(edit_q.tobytes())
            blobs["random"].append(random_q.tobytes())
            record = stored[key]
            for clip in range(len(original)):
                examples.append({
                    "hidden": hidden, "aimed": aimed, "clip": clip,
                    "editScale": float(edit_scale[clip]), "randomScale": float(random_scale[clip]),
                    "scores": {m: round(v[clip], 4) for m, v in record["edit_pct"].items()},
                    "randomScores": {m: round(v[clip], 4) for m, v in record["random_pct"].items()},
                })
    for name, parts in blobs.items():
        (OUT / f"{name}.bin").write_bytes(b"".join(parts))

    manifest = {
        "shape": [2, 60, 18, 16], "fps": 30, "originalStep": step,
        "lo": lo.tolist(), "hi": hi.tolist(), "neurons": int(len(held)),
        "left": torch.where(left[held])[0].tolist(),
        "models": list(MODELS), "copies": COPIES,
        # "block" is the position of the example's frames in edits.bin and random.bin.
        "examples": [dict(e, block=i) for i, e in enumerate(examples)],
    }
    (OUT / "models.json").write_text(json.dumps(info, separators=(",", ":")))
    (OUT / "clips.json").write_text(json.dumps(manifest, separators=(",", ":")))

    if args.check:
        args.check.mkdir(parents=True, exist_ok=True)
        x = torch.cat([original[[0, 3]],
                       torch.tensor(np.load(CLIPS / f"cnn3-cnn2-{TIER}.npy")[[0]]).float(),
                       torch.tensor(np.load(CLIPS / f"cnn1-cnn3-{TIER}.npy")[[2]]).float()])
        x.numpy().astype("<f4").tofile(args.check / "inputs.bin")
        for ident, model in models.items():
            rate(model, x).numpy().astype("<f4").tofile(args.check / f"{ident}.bin")
    print("examples", len(examples), "left-eye cells", int(left[held].sum()), "of", len(held))


if __name__ == "__main__":
    main()
