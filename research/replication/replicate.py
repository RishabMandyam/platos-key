"""Repeat the 12% movie-edit search with a matched single-target control."""

import argparse
import json
import pickle
from pathlib import Path
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "divisive-clips"))
from divide import (CACHE, DIMS, FIT_A, MOVIE, ROOT, SEEDS, SHIPPED, Naturalness,
                    load_shipped, model_forward, rms, save_array, save_json)

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F

ARRAYS = ROOT / ".data/replication"
RESULTS = HERE / "results.json"
BATCH = 3
GROUPS = (tuple(SHIPPED), tuple(SEEDS))
CNNS = (*SHIPPED, *SEEDS)


def lnp_forward(example):
    model = load_shipped("lnp").eval().requires_grad_(False)
    layers = [model.readout[key].inner_product_kernel for key in model.readout.readout_keys()]
    weight = torch.cat([layer.weight.flatten(1) for layer in layers])
    bias = torch.cat([layer.bias for layer in layers])

    def forward(x, cells=None):
        features = model.core(x).transpose(1, 2).flatten(2)
        if cells is not None:
            return F.softplus(F.linear(features, weight[cells], bias[cells]))
        return F.softplus(F.linear(features, weight, bias))

    with torch.no_grad():
        torch.testing.assert_close(forward(example), model(example), atol=1e-5, rtol=1e-4)
    return model, forward


class Scorer:
    def __init__(self, predict, original, scale_movies):
        self.predict = predict
        with torch.no_grad():
            self.base = predict(original)
            self.scale = predict(scale_movies).flatten(0, 1).std(0) + 0.001
            scaled = self.base / self.scale
            cross = (scaled[:, None] - scaled[None, :]).square().mean((2, 3))
            self.reference = cross.sum(1) / (len(original) - 1)

    def score(self, x, scenes):
        delta = self.predict(x) - self.base[scenes]
        raw = delta.square().mean((1, 2))
        normalized = (delta / self.scale).square().mean((1, 2)) / self.reference[scenes]
        return normalized, raw.sqrt()


def setup():
    config = OmegaConf.load(CACHE / "cnn_config.yaml")
    with MOVIE.open("rb") as file:
        movies = pickle.load(file)
    train = torch.as_tensor(movies["train"]).float()
    test = torch.as_tensor(movies["test"]).float()
    scenes = sorted(config.dataloader.validation_clip_indices)
    original = torch.stack([train[:, 150 * i + 60:150 * i + 120] for i in scenes])
    scale_movies = torch.stack([test[:, i:i + 150] for i in range(0, 750, 150)])
    metric = Naturalness(train, scenes)
    models = {n: model_forward(n, config, original) for n in CNNS}
    models["lnp"] = lnp_forward(original[:1])
    order = models["cnn1"][0].readout.readout_keys()
    assert all(m.readout.readout_keys() == order for m, _ in models.values())
    info = models["cnn1"][0].data_info
    eye = torch.tensor([info["sessions_kwargs"][k]["eye"] == "left" for k in order
                        for _ in range(info["n_neurons_dict"][k])])
    with (CACHE / "responses.pkl").open("rb") as file:
        records = pickle.load(file)
    expected_eye = [records[k].session_kwargs["eye"] == "left" for k in order
                    for _ in records[k].test_response]
    assert eye.tolist() == expected_eye
    perf = torch.stack([torch.cat([models[n][0].data_info["pretrained_performance"][k].flatten()
                                  for k in order]) for n in SHIPPED])
    eligible = torch.where(perf.amin(0) > 0.5)[0]
    eligible = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(0))]
    splits = {key: (cells[~eye[cells]].sort().values, cells[eye[cells]].sort().values)
              for key, cells in (("fit", eligible[::2]), ("held", eligible[1::2]))}
    with torch.no_grad():
        common = min(forward(original[:1]).shape[1] for _, forward in models.values())

    def predictor(forward, right, left):
        def predict(x):
            trim = x.shape[2] - (60 - common)
            return torch.cat((forward(x, right)[:, -trim:],
                              forward(x.flip(-1), left)[:, -trim:]), dim=2)
        return predict

    scores = {}
    for split, (right, left) in splits.items():
        predict = {n: predictor(f, right, left) for n, (_, f) in models.items()}

        def mean_prediction(x, members=tuple(predict[n] for n in CNNS)):
            return torch.stack([p(x) for p in members]).mean(0)

        predict["mean6"] = mean_prediction
        scores[split] = {n: Scorer(p, original, scale_movies) for n, p in predict.items()}
    return scenes, original, metric, scores, common


def search(original, scene_indices, metric, fit, target, source, steps):
    lo, hi = metric.bounds
    contrast = rms(original - original.mean(DIMS, keepdim=True))
    radius = 0.12 * contrast
    with torch.no_grad():
        limit = torch.maximum(metric.reference.quantile(0.95), metric.distance(original) + 0.01)
        noise = torch.stack([torch.randn(original.shape[1:], generator=torch.Generator().manual_seed(411 + i))
                             for i in scene_indices.tolist()])
        x = (original + noise * contrast * 0.01).clamp(lo, hi).requires_grad_()
        best = original.clone()
        best_score = torch.zeros(len(original))
        weight = torch.full_like(best_score, 1.5)
    optimizer = torch.optim.Adam([x], lr=0.014)
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        target_score, _ = fit[target].score(x, scene_indices)
        distance = metric.distance(x)
        loss = -torch.log1p(target_score / 0.01) + 20 * (distance / limit - 0.98).clamp_min(0).square()
        feasible = distance <= limit
        if source is not None:
            source_score, _ = fit[source].score(x, scene_indices)
            slack = (source_score / (FIT_A * 0.75)).clamp_min(1e-12).sqrt() - 1
            loss = loss + weight * slack.clamp_min(0).square()
            feasible = feasible & (source_score <= FIT_A)
        with torch.no_grad():
            update = feasible & (target_score > best_score)
            best[update] = x[update]
            best_score[update] = target_score[update]
            if source is not None and step % 10 == 9:
                weight = (weight * (1 + 0.4 * slack).clamp(0.8, 1.6)).clamp(0.5, 20)
        if step == steps:
            break
        loss.mean().backward()
        optimizer.param_groups[0]["lr"] *= 0.993
        optimizer.step()
        with torch.no_grad():
            delta = x - original
            x.copy_((original + delta * (radius / rms(delta).clamp_min(1e-8)).clamp(max=1)).clamp(lo, hi))
    return best


def shuffled_edit(original, edited, indices):
    axes = (1, 2, 3)
    shuffled = []
    for x, d, index in zip(original, edited - original, indices.tolist()):
        rng = np.random.default_rng(2001 + index)
        transform = np.fft.fftn(d.numpy(), axes=axes)
        phase = np.angle(np.fft.fftn(rng.standard_normal(d.shape), axes=axes))
        phase[:, 0, 0, 0] = np.angle(transform[:, 0, 0, 0])
        shuffled.append(x + torch.from_numpy(np.fft.ifftn(np.abs(transform) * np.exp(1j * phase), axes=axes).real).float())
    return torch.stack(shuffled)


@torch.no_grad()
def measure(clip, indices, scores):
    measured = {name: scorer.score(clip, indices) for name, scorer in scores.items()}
    return {
        "pct": {n: (100 * p).tolist() for n, (p, _) in measured.items()},
        "response_rms": {n: r.tolist() for n, (_, r) in measured.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--minutes", type=float, default=25)
    parser.add_argument("--groups", nargs="+", choices=("shipped", "seeds", "extra"),
                        default=("shipped", "seeds", "extra"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore", message="No data key provided")
    deadline = time.monotonic() + args.minutes * 60
    scenes, original, metric, scores, common = setup()
    print(f"Ready: {len(scenes)} validation scenes {scenes}, {common} scored frames", flush=True)
    metadata = {"scenes": scenes, "offset": 60, "frames": 60, "scored_frames": common,
                "fit_cells": 698, "score_cells": 698, "contrast_cap": 0.12,
                "fit_source_ceiling_pct": 100 * FIT_A, "steps": args.steps}
    result = json.loads(RESULTS.read_text()) if RESULTS.exists() else {**metadata, "rows": {}}
    assert all(result[k] == v for k, v in metadata.items())
    ARRAYS.mkdir(parents=True, exist_ok=True)
    save_array(ARRAYS / "original.npy", original)
    for group, names in zip(("shipped", "seeds", "extra"), (*GROUPS, ("lnp", "mean6"))):
        if group not in args.groups:
            continue
        jobs = [(None, n) for n in names]
        if group != "extra":
            jobs += [(a, b) for a in names for b in names if a != b]
        for source, target in jobs:
            for start in range(0, len(scenes), BATCH):
                end = min(start + BATCH, len(scenes))
                job = f"{source or 'single'}-{target}-{start:02d}-{end:02d}"
                path = ARRAYS / f"{job}.npy"
                if job in result["rows"] and path.exists():
                    continue
                if time.monotonic() >= deadline:
                    return
                began = time.monotonic()
                indices = torch.arange(start, end)
                x = original[indices]
                edit = search(x, indices, metric, scores["fit"], target, source, args.steps)
                random = shuffled_edit(x, edit, indices)
                row = {
                    "source": source, "target": target, "scenes": scenes[start:end],
                    "array": str(path.relative_to(ROOT)),
                    "fit_target_pct": (100 * scores["fit"][target].score(edit, indices)[0]).tolist(),
                    "edit": measure(edit, indices, scores["held"]),
                    "random": measure(random, indices, scores["held"]),
                    "pixel_rms_over_contrast": (rms(edit - x) / rms(x - x.mean(DIMS, keepdim=True))).flatten(1).tolist(),
                    "seconds": time.monotonic() - began,
                }
                if source is not None:
                    with torch.no_grad():
                        row["fit_source_pct"] = (100 * scores["fit"][source].score(edit, indices)[0]).tolist()
                with torch.no_grad():
                    row.update(metric.summarize(edit))
                save_array(path, edit)
                result["rows"][job] = row
                save_json(RESULTS, result)
                print(job, f"{row['seconds']:.1f}s",
                      np.round(row["edit"]["pct"][target], 2).tolist(), flush=True)


if __name__ == "__main__":
    main()
