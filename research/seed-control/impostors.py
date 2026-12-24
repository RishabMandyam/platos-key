"""Generate noise and smooth movie impostors with disjoint fitting and scoring cells."""

import argparse
import json
import math
import pickle
import time
import warnings
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from train import CACHE, MOVIE, RESULTS, build_model, load_shipped, save_json

SHIPPED = ("cnn", "cnn_old", "gru")
AXES = (2, 3, 4)


def rms(x):
    return x.square().mean(AXES, keepdim=True).sqrt()


@torch.no_grad()
def freeze_readout(model, example):
    """Fold the evaluation-mode Gaussian readouts into a single affine map."""
    model.eval().requires_grad_(False)
    core = model.core
    readout = model.readout
    channels, _, height, width = core(example[:1]).shape[1:]
    pixels = height * width
    weights, biases = [], []
    for key in readout.readout_keys():
        layer = readout[key]
        if hasattr(layer, "sample_grid"):
            image = torch.eye(pixels, device=example.device).reshape(1, pixels, height, width)
            grid = layer.sample_grid(1, sample=False)
            spatial = F.grid_sample(image, grid, align_corners=layer.align_corners)[0, :, :, 0]
            features = layer.features.reshape(channels, -1)
        else:
            spatial = layer.masks.reshape(pixels, -1)
            features = layer.features.reshape(channels, -1)
            if layer.positive:
                features = features.clamp_min(0)
            features = features * layer.scale_param
        weights.append((features[:, None, :] * spatial[None, :, :]).reshape(channels * pixels, -1))
        biases.append(layer.bias)
    weight = torch.cat(weights, dim=1)
    bias = torch.cat(biases)

    def predict(x, select=None):
        values = core(x).transpose(1, 2).flatten(2)
        if select is None:
            return F.softplus(values @ weight + bias)
        return F.softplus(values @ weight[:, select] + bias[select])

    expected = model(example[:1])
    torch.testing.assert_close(predict(example[:1]), expected, atol=1e-5, rtol=1e-4)
    return predict


def statistics(x, target):
    x_centered = x - x.mean(AXES, keepdim=True)
    target_centered = target - target.mean(AXES, keepdim=True)
    pixel_r = (x_centered * target_centered).mean(AXES, keepdim=True) / (
        rms(x_centered) * rms(target_centered)).clamp_min(1e-8)
    return {
        "pixel_r": pixel_r.flatten(1).mean(1).tolist(),
        "relative_pixel_rms": (rms(x - target) / rms(target_centered)).flatten(1).mean(1).tolist(),
        "gradient_rms_ratio": {
            name: (rms(x.diff(dim=axis)) / rms(target.diff(dim=axis))).flatten(1).mean(1).tolist()
            for axis, name in zip(AXES, ("time", "height", "width"))
        },
    }


def matched_noise(x, target, lo, hi):
    """Shuffle phase, retain the perturbation spectrum, then match RMS after clipping."""
    delta = (x - target).cpu().numpy()
    spectrum = np.abs(np.fft.fftn(delta, axes=AXES))
    noise = np.random.default_rng(1).standard_normal(delta.shape)
    phase = np.angle(np.fft.fftn(noise, axes=AXES))
    phase[..., 0, 0, 0] = np.angle(np.fft.fftn(delta, axes=AXES)[..., 0, 0, 0])
    shuffled = np.fft.ifftn(spectrum * np.exp(1j * phase), axes=AXES).real
    noise = torch.as_tensor(shuffled, dtype=x.dtype, device=x.device)
    size = rms(x - target)
    lower, upper = torch.zeros_like(size), torch.full_like(size, 4.0)
    for _ in range(18):
        scale = (lower + upper) / 2
        trial = (target + scale * noise).clamp(lo, hi)
        smaller = rms(trial - target) < size
        lower = torch.where(smaller, scale, lower)
        upper = torch.where(smaller, upper, scale)
    return (target + (lower + upper) / 2 * noise).clamp(lo, hi)


def fit(mode, predict, target, estimate, lo, hi, opt, batch, steps, deadline, relative_rms):
    generator = torch.Generator().manual_seed(371)
    if mode != "noise":
        initial = torch.randn((len(target), 2, 20, 10, 9), generator=generator)
    else:
        initial = 0.5 * torch.randn(target.shape, generator=generator)
    source = target[batch]
    # Index the same seeded bank so splitting the clips into batches never repeats initializations.
    x = initial[batch].to(target.device).requires_grad_(True)
    size = relative_rms * rms(source - source.mean(AXES, keepdim=True))
    source_gradients = [rms(source.diff(dim=axis)) for axis in AXES]

    def candidate():
        if mode == "noise":
            return x.clamp(lo, hi)
        delta = F.interpolate(x, size=source.shape[-3:], mode="trilinear", align_corners=False)
        delta = delta - delta.mean(AXES, keepdim=True)
        return (source + size * delta / rms(delta).clamp_min(1e-8)).clamp(lo, hi)

    rate = 0.06 if mode == "noise" else 0.12
    optimizer = torch.optim.Adam([x], lr=rate)

    def errors(value):
        z = (predict(value, opt) - estimate["base"][batch][..., opt]) / estimate["sd"][opt]
        return z.square().mean((1, 2)) / estimate["reference"][batch][:, opt].mean(1)

    with torch.no_grad():
        before = errors(candidate()).tolist()
    for step in range(steps):
        if time.monotonic() >= deadline:
            raise TimeoutError("Compute budget reached")
        optimizer.param_groups[0]["lr"] = rate * (0.1 + 0.9 * (1 + math.cos(math.pi * step / steps)) / 2)
        optimizer.zero_grad(set_to_none=True)
        value = candidate()
        loss = errors(value)
        if mode != "noise":
            for axis, original in zip(AXES, source_gradients):
                ratio = rms(value.diff(dim=axis)) / original
                loss = loss + 0.1 * (ratio.log().abs() - math.log(1.10)).clamp_min(0).square().flatten(1).mean(1)
        loss.mean().backward()
        optimizer.step()
        if mode == "noise":
            with torch.no_grad():
                x.clamp_(lo, hi)
    return candidate().detach(), before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", default=list(SHIPPED))
    parser.add_argument("--seed-models", nargs="*", default=[])
    parser.add_argument("--modes", nargs="+", choices=("smooth", "smooth_large", "noise"), default=["smooth"])
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--clips", type=int, default=12, choices=range(8, 13))
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--minutes", type=float, default=12)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("ignore", message="No data key provided")
    deadline = time.monotonic() + 60 * args.minutes

    models = {name: load_shipped(name) for name in SHIPPED}
    config = OmegaConf.load(CACHE / "cnn_config.yaml")
    for name in args.seed_models:
        state = torch.load(CACHE / (name + "-best.pt"), map_location="cpu", weights_only=False)
        models[name] = build_model(config, state["info"])
        models[name].load_state_dict(state["model"])

    order = models["cnn"].readout.readout_keys()
    assert all(model.readout.readout_keys() == order for model in models.values())
    perf = {
        name: torch.cat([models[name].data_info["pretrained_performance"][key].flatten() for key in order])
        for name in SHIPPED
    }
    cells = torch.where(torch.stack(list(perf.values())).amin(0) > 0.5)[0]
    cells = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))]
    opt, held = cells[::2], cells[1::2]
    with MOVIE.open("rb") as file:
        movie = torch.as_tensor(pickle.load(file)["test"], dtype=torch.float32)
    starts = list(range(12, 12 + 60 * args.clips, 60))
    clips = torch.stack([movie[:, start:start + 60] for start in starts])
    lo = movie.amin((1, 2, 3)).reshape(1, 2, 1, 1, 1)
    hi = movie.amax((1, 2, 3)).reshape(1, 2, 1, 1, 1)
    predict = {name: freeze_readout(model, clips) for name, model in models.items()}
    estimates = {}
    natural_predictions = {}
    with torch.no_grad():
        for name, forward in predict.items():
            full = forward(movie[None])[0]
            sd = full.std(0) + 1e-3
            natural_predictions[name] = full[:, cells]
            base = forward(clips)
            reference = torch.stack([((base - base.roll(i, 0)) / sd).square().mean(1)
                                     for i in (1, 2, 3)]).mean(0)
            estimates[name] = {"sd": sd, "base": base, "reference": reference}

    @torch.no_grad()
    def score(name, value, index, batch):
        entry = estimates[name]
        diff = (predict[name](value, index) - entry["base"][batch][..., index]) / entry["sd"][index]
        return (100 * diff.square().mean((1, 2)) / entry["reference"][batch][:, index].mean(1)).tolist()

    out = {
        "clip_start_frames": starts, "clip_frames": 60,
        "cells": {"fit": len(opt), "score": len(held)},
        "shipped_test_r_on_pilot_cells": {name: float(values[cells].mean()) for name, values in perf.items()},
        "impostors": {},
    }
    if RESULTS.exists():
        out = json.loads(RESULTS.read_text())
        if out["clip_start_frames"] != starts:
            raise ValueError("The results file uses different clips")
    agreement = out.setdefault("median_natural_prediction_r", {})
    # The published CNN models and GRU can trim different amounts of initial context.
    for a, b in combinations(models, 2):
        frames = min(len(natural_predictions[a]), len(natural_predictions[b]))
        first, second = (natural_predictions[name][-frames:] for name in (a, b))
        first = F.normalize(first - first.mean(0), dim=0)
        second = F.normalize(second - second.mean(0), dim=0)
        agreement[f"{a}|{b}"] = float((first * second).sum(0).median())
    save_json(RESULTS, out)
    for mode in args.modes:
        relative_rms = {"smooth": 0.35, "smooth_large": 0.70, "noise": None}[mode]
        out["impostors"].setdefault(mode, {})
        for name in args.sources:
            result = out["impostors"][mode].setdefault(name, {"batches": []})
            print(f"{mode}: {name}", flush=True)
            start = 0
            while start < len(clips):
                began = time.monotonic()
                arrays = CACHE / f"{mode}-{name}-{start}.npz"
                saved = next((row for row in result["batches"] if row["start_index"] == start), None)
                if saved is not None:
                    end = start + len(saved["fit_pct"])
                    missing = [observer for observer in models if observer not in saved["held_pct"]]
                    if missing:
                        with np.load(arrays) as bundle:
                            candidate = torch.from_numpy(bundle["impostor"])
                            control = torch.from_numpy(bundle["control"])
                        for observer in missing:
                            saved["held_pct"][observer] = score(observer, candidate, held, slice(start, end))
                            saved["control_pct"][observer] = score(observer, control, held, slice(start, end))
                        save_json(RESULTS, out)
                    start = end
                    continue
                batch = slice(start, start + args.batch)
                candidate, before = fit(mode, predict[name], clips, estimates[name], lo, hi, opt,
                                        batch, args.steps, deadline, relative_rms or 0.0)
                control = matched_noise(candidate, clips[batch], lo, hi)
                row = {
                    "start_index": start, "steps": args.steps,
                    "target_relative_rms": relative_rms,
                    "initial_fit_pct": [100 * value for value in before],
                    "fit_pct": score(name, candidate, opt, batch),
                    "held_pct": {n: score(n, candidate, held, batch) for n in models},
                    "control_pct": {n: score(n, control, held, batch) for n in models},
                    "image": statistics(candidate, clips[batch]),
                    "control_image": statistics(control, clips[batch]),
                    "seconds": round(time.monotonic() - began, 2),
                }
                np.savez_compressed(arrays, original=clips[batch].numpy(),
                                    impostor=candidate.numpy(), control=control.numpy())
                result["batches"].append(row)
                save_json(RESULTS, out)
                print({n: round(float(np.mean(v)), 2) for n, v in row["held_pct"].items()},
                      f"in {row['seconds']}s", flush=True)
                start += len(candidate)


if __name__ == "__main__":
    main()
