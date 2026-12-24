"""Find asymmetric response changes under training-movie feature constraints."""

import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from functools import partial
import json
from pathlib import Path
import pickle
import sys
import time
import warnings

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seed-control"))
from impostors import freeze_readout
from train import CACHE, MOVIE, ROOT, build_model, load_shipped, save_json
from openretina.modules.layers.convolutions import STSeparableBatchConv3d, compute_temporal_kernel

ARRAYS = ROOT / ".data" / HERE.name
RESULTS = HERE / "results.json"
SHIPPED = {"cnn1": "cnn", "cnn2": "cnn_old", "cnn3": "gru"}
SEEDS = {"s17": 17, "s29": 29, "s41": 41}
PAIRS = (
    ("cnn1", "cnn2"), ("cnn2", "cnn1"), ("cnn1", "cnn3"), ("cnn3", "cnn1"),
    ("cnn2", "cnn3"), ("cnn3", "cnn2"), ("s17", "s29"), ("s29", "s17"),
    ("s17", "s41"), ("s41", "s17"), ("s29", "s41"), ("s41", "s29"),
)
# Per-channel pixel RMS cap, relative to the original's contrast.
# The third column sets the maximum empirical percentile of train feature distance.
TIERS = (
    ("near", 0.12, 0.95), ("close", 0.28, 0.95), ("wide", 0.60, 0.99),
    ("free", 1.20, None), ("noise", None, None),
)
SMOOTH_TIER = ("smooth-near", 0.12, 0.95)
TINY_TIER = ("tiny", 0.04, 0.95)
FIT_A = 0.0065
DIMS = (2, 3, 4)


def rms(x):
    return x.square().mean(DIMS, keepdim=True).sqrt()


class Naturalness:
    """Whiten simple clip summaries against distinct groups of training scenes."""

    def __init__(self, train, validation):
        self.taper = torch.hann_window(60)
        self.time_band = F.one_hot(torch.bucketize(torch.arange(31), torch.tensor([2, 6, 14])), 4).float()
        radius = ((torch.fft.fftfreq(18)[:, None] * 18).square()
                  + (torch.fft.rfftfreq(16)[None, :] * 16).square()).sqrt()
        self.space_band = F.one_hot(torch.bucketize(radius.flatten(), torch.tensor([1.5, 3.5, 6.])), 4).float()
        scene_ids = np.array([i for i in range(108) if i not in validation])
        shuffled = np.random.default_rng(299).permutation(scene_ids)
        fit_ids, cal_ids = shuffled[:len(shuffled) // 2], shuffled[len(shuffled) // 2:]

        def clips(ids):
            return torch.stack([train[:, i * 150 + offset:i * 150 + offset + 60]
                                for i in ids for offset in (0, 75)])

        self.bounds = tuple(train.flatten(1).amin(1).reshape(1, 2, 1, 1, 1) if low
                            else train.flatten(1).amax(1).reshape(1, 2, 1, 1, 1)
                            for low in (True, False))
        fit, cal = clips(fit_ids), clips(cal_ids)
        f = self.features(fit)
        self.mean = f.mean(0)
        self.std = f.std(0).clamp_min(1e-5)
        z = (f - self.mean) / self.std
        covariance = z.T @ z / (len(z) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.whiten = eigenvectors * (0.85 * eigenvalues + 0.15).rsqrt()
        self.reference = self.distance(cal).sort().values
        # This per-patch audit is held out of the optimization objective.
        p = self.patches(fit)
        self.patch_center = p.mean(0)
        self.patch_std = p.std(0).clamp_min(1e-5)
        self.patch_reference = self.audit(cal).sort().values

    @staticmethod
    def patches(x):
        p = x.reshape(-1, 2, 5, 12, 2, 9, 2, 8).permute(0, 2, 4, 6, 1, 3, 5, 7)
        p = p.reshape(-1, 2, 12, 9, 8)
        features = [p.mean(DIMS), rms(p - p.mean(DIMS, keepdim=True)).flatten(1).clamp_min(1e-5).log()]
        for axis in DIMS:
            d = p.diff(dim=axis)
            sd = rms(d).clamp_min(1e-5)
            features.extend((sd.flatten(1).log(),
                             (d.abs().mean(DIMS) / sd.flatten(1)).clamp_min(1e-5).log()))
        return torch.cat(features, dim=1)

    def audit(self, x):
        z = (self.patches(x) - self.patch_center) / self.patch_std
        return z.square().mean(1).sqrt().reshape(len(x), -1).amax(1)

    def features(self, x):
        mean = x.mean(DIMS, keepdim=True)
        centered = x - mean
        contrast = rms(centered)
        spatial = torch.fft.rfft2(x - x.mean((3, 4), keepdim=True), norm="ortho")
        spatial = spatial.abs().square().flatten(3).mean(2) @ self.space_band
        temporal = torch.fft.rfft(centered * self.taper.view(1, 1, -1, 1, 1), dim=2, norm="ortho")
        temporal = temporal.abs().square().mean((3, 4)) @ self.time_band
        corr = (centered[:, 0] * centered[:, 1]).mean((1, 2, 3)) / contrast.flatten(1).prod(1).clamp_min(1e-8)
        gradients = [rms(x.diff(dim=axis)).flatten(1) for axis in DIMS]
        powers = torch.cat([contrast.flatten(1), *gradients, spatial.flatten(1), temporal.flatten(1)], dim=1)
        return torch.cat((mean.flatten(1), corr[:, None], powers.clamp_min(1e-9).log()), dim=1)

    def distance(self, x):
        z = ((self.features(x) - self.mean) / self.std) @ self.whiten
        return (z.square().mean(1) + 1e-12).sqrt()

    @staticmethod
    def rank(reference, values):
        return 100 * torch.searchsorted(reference, values.contiguous(), right=True).float() / len(reference)

    def summarize(self, x):
        d = self.distance(x)
        a = self.audit(x)
        return {
            "feature_distance": d.tolist(),
            "train_percentile": self.rank(self.reference, d).tolist(),
            "patch_audit_distance": a.tolist(),
            "patch_audit_percentile": self.rank(self.patch_reference, a).tolist(),
        }


def separated(x, spatial, temporal, padding, bias):
    """Evaluate a frozen separable 3-D convolution as spatial then temporal."""
    if isinstance(x, tuple):
        x, data_key = x
        assert data_key is None
    batch, inputs, frames, _, _ = x.shape
    outputs = temporal.shape[0]
    maps = F.conv2d(x.transpose(1, 2).flatten(0, 1), spatial, groups=inputs, padding=padding[1:])
    height, width = maps.shape[-2:]
    maps = maps.reshape(batch, frames, inputs, outputs, height, width)
    maps = maps.permute(0, 4, 5, 3, 2, 1).reshape(batch * height * width, outputs * inputs, frames)
    values = F.conv1d(maps, temporal, bias=bias, padding=padding[0], groups=outputs)
    return values.reshape(batch, height, width, outputs, -1).permute(0, 3, 4, 1, 2).contiguous()


def model_forward(name, config, original):
    if name in SHIPPED:
        model = load_shipped(SHIPPED[name])
    else:
        state = torch.load(CACHE / f"seed-{SEEDS[name]}-cpu-best.pt", map_location="cpu", weights_only=False)
        model = build_model(config, state["info"])
        model.load_state_dict(state["model"])

    forward = freeze_readout(model, original)
    with torch.no_grad():
        probe = torch.cat((original[:1], original[:1].flip(-1))).requires_grad_()
        indices = torch.arange(0, model(probe[:1]).shape[-1], 5)
    direction = torch.Generator().manual_seed(201)
    dense = forward(probe, indices)
    probe_weight = torch.randn(dense.shape, generator=direction)
    dense_grad, = torch.autograd.grad((dense * probe_weight).mean(), probe)
    with torch.no_grad():
        for layer in model.core.modules():
            if not isinstance(layer, STSeparableBatchConv3d):
                continue
            if layer.stride != 1:
                raise ValueError(f"{name} requires unit convolution stride")
            padding = (layer.padding,) * 3 if isinstance(layer.padding, int) else layer.padding
            spatial = layer.weight_spatial.squeeze(2).transpose(0, 1).reshape(
                layer.in_channels * layer.out_channels, 1, layer.spatial_kernel_size, layer.spatial_kernel_size2)
            temporal = compute_temporal_kernel(
                layer._log_speed_default, layer.sin_weights, layer.cos_weights,
                layer.temporal_kernel_size, layer.subsampling_factor)[..., 0, 0]
            layer.forward = partial(separated, spatial=spatial, temporal=temporal,
                                    padding=padding, bias=layer.bias)
    fast = forward(probe, indices)
    fast_grad, = torch.autograd.grad((fast * probe_weight).mean(), probe)
    torch.testing.assert_close(fast, dense, atol=4e-5, rtol=3e-4)
    torch.testing.assert_close(fast_grad, dense_grad, atol=2e-6, rtol=2e-3)
    return model, forward


class Prediction:
    """Session-order prediction for each eye, aligned to the same output frames."""

    def __init__(self, forward, left, right, opt, held, original, test, crop):
        self.forward = forward
        self.groups = {
            label: tuple(group[mask[group]] for group in (right, left))
            for label, mask in (("fit", opt), ("held", held))
        }
        self.crop = crop
        self.baseline = {}
        with torch.no_grad():
            natural = torch.cat([test[:, i * 150:(i + 1) * 150][None] for i in range(5)])
            for label in self.groups:
                baseline = self.predict(original, label)
                scale = self.predict(natural, label).flatten(0, 1).std(0) + 0.001
                ref = (baseline[:, None] - baseline[None, :]) / scale
                ref = ref.square().mean((2, 3)).sum(1) / (len(original) - 1)
                self.baseline[label] = baseline, scale, ref

    def predict(self, x, label):
        right, left = self.groups[label]
        return torch.cat((self.forward(x, right)[:, self.crop:],
                          self.forward(x.flip(-1), left)[:, self.crop:]), dim=-1)

    def change(self, x, label):
        baseline, scale, ref = self.baseline[label]
        delta = self.predict(x, label)[:, -baseline.shape[1]:] - baseline
        raw = delta.square().mean((1, 2))
        return (delta / scale).square().mean((1, 2)) / ref, raw, delta


def setup():
    config = OmegaConf.load(CACHE / "cnn_config.yaml")
    with MOVIE.open("rb") as stream:
        movies = pickle.load(stream)
    with (CACHE / "responses.pkl").open("rb") as stream:
        recordings = pickle.load(stream)
    test = torch.as_tensor(movies["test"]).float()
    train = torch.as_tensor(movies["train"]).float()
    metric = Naturalness(train, config.dataloader.validation_clip_indices)
    # Use one centered two-second excerpt per original scene, away from the cuts.
    starts = [60 + 150 * i for i in range(5)]
    original = torch.stack([test[:, i:i + 60] for i in starts])
    models = {name: model_forward(name, config, original) for name in (*SHIPPED, *SEEDS)}
    order = models["cnn1"][0].readout.readout_keys()
    assert all(model.readout.readout_keys() == order for model, _ in models.values())
    perf = torch.stack([torch.cat([models[name][0].data_info["pretrained_performance"][key].flatten()
                                   for key in order]) for name in SHIPPED])
    cells = torch.where(perf.amin(0) > 0.5)[0]
    cells = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))]
    opt, held = [torch.zeros(perf.shape[1], dtype=torch.bool) for _ in range(2)]
    opt[cells[::2]], held[cells[1::2]] = True, True
    eye = torch.as_tensor([recordings[key].session_kwargs["eye"] == "left" for key in order
                           for _ in range(len(recordings[key].test_response))])
    assert len(eye) == perf.shape[1]
    left, right = torch.where(eye)[0], torch.where(~eye)[0]
    output_lengths = {name: forward(original[:1]).shape[1] for name, (_, forward) in models.items()}
    common = min(output_lengths.values())
    predictions = {name: Prediction(forward, left, right, opt, held, original, test, output_lengths[name] - common)
                   for name, (_, forward) in models.items()}
    trials, session = [], []
    for k, key in enumerate(order):
        entry = recordings[key]
        t = entry.test_by_trial
        assert t.shape == (*entry.test_response.shape, 3)
        np.testing.assert_allclose(t.mean(-1), entry.test_response)
        trials.append(t)
        session.extend([k] * len(t))
    held_indices = torch.cat(predictions["cnn1"].groups["held"]).numpy()
    trials = np.concatenate(trials)[held_indices]
    indices = np.stack([np.arange(i + 60 - common, i + 60) for i in starts])
    noise = trials[:, indices, :].transpose(1, 3, 2, 0).copy()
    noise -= noise.mean(1, keepdims=True)
    return original, starts, metric, predictions, noise, np.array(session)[held_indices], output_lengths


def power(gap, repeat_noise, sessions):
    """Single-cell and same-session projected noise, retaining time/cell covariance."""
    gap = gap.numpy().astype(np.float64)
    # Fixed temporal matched filter per cell. Project five real response epochs.
    filter_ = gap / np.maximum(np.linalg.norm(gap, axis=1, keepdims=True), 1e-10)
    projection = np.einsum("jrtc,itc->ijrc", repeat_noise, filter_)
    variance = projection.var(axis=2, ddof=1)
    pooled = variance.mean(1)
    local = variance[np.arange(len(gap)), np.arange(len(gap))]
    separation = np.square(gap).sum(1)
    factor = 2 * (1.96 + 0.842) ** 2
    def repeat_counts(variance, signal_squared):
        return np.divide(factor * variance, signal_squared,
                         out=np.full_like(signal_squared, np.inf), where=signal_squared > 1e-12)

    def rounded_medians(estimates, axis):
        return [int(max(1, np.ceil(n))) if np.isfinite(n) else None
                for n in np.median(estimates, axis=axis)]

    cell_counts = repeat_counts(pooled, separation)
    local_counts = repeat_counts(local, separation)

    # A filter is normalized independently per recording, avoiding any assumption
    # that cells from different recordings can be measured together.
    population = []
    for s in np.unique(sessions):
        in_session = sessions == s
        if in_session.sum() < 5:
            continue
        session_gap = np.linalg.norm(gap[..., in_session], axis=(1, 2))
        w = gap[..., in_session] / np.maximum(session_gap[:, None, None], 1e-10)
        noise = np.einsum("jrtc,itc->ijr", repeat_noise[..., in_session], w)
        vp = noise.var(2, ddof=1).mean(1)
        population.append(repeat_counts(vp, session_gap ** 2))
    return {
        "median_repeats_per_condition_cell": rounded_medians(cell_counts, axis=1),
        "median_repeats_per_condition_cell_local": rounded_medians(local_counts, axis=1),
        "cells_powered_by_10_repeats_pct": (100 * (cell_counts <= 10).mean(1)).tolist(),
        "sessions_with_at_least_five_held_cells": len(population),
        "median_repeats_per_condition_session": rounded_medians(population, axis=0),
    }


def search(original, metric, a, b, tier, warm, steps, deadline, seed):
    name, radius, percentile = tier
    lo, hi = metric.bounds
    contrast = rms(original - original.mean(DIMS, keepdim=True))
    radius = None if radius is None else radius * contrast
    with torch.no_grad():
        limit = None if percentile is None else torch.maximum(
            metric.reference.quantile(percentile), metric.distance(original) + 0.01)
        shape = (len(original), 1, 1, 1, 1)
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(original.shape, generator=generator)
        initial = (noise * contrast + original.mean(DIMS, keepdim=True) if name == "noise"
                   else warm + noise * contrast * 0.01).clamp(lo, hi)
        if name == "noise":
            noise_floor = 0.85 * metric.distance(initial)
        else:
            noise_floor = None
        if name == "smooth-near":
            coefficients = torch.randn((len(original), 2, 20, 10, 9), generator=generator) * 0.01
            x = coefficients.requires_grad_()
        else:
            x = initial.clone().requires_grad_()
        best = original.clone() if noise_floor is None else initial.clone()
        best_score = torch.zeros(len(x)) if noise_floor is None else torch.full((len(x),), -1.)
        weight_a = torch.full((len(x),), 1.5)
    optimizer = torch.optim.Adam([x], lr=0.035 if name in ("free", "noise") else 0.014)
    did_steps = 0
    for step in range(steps):
        if time.monotonic() >= deadline:
            break
        optimizer.zero_grad(set_to_none=True)
        if name == "smooth-near":
            delta = F.interpolate(x, size=original.shape[-3:], mode="trilinear", align_corners=False)
            delta = delta - delta.mean(DIMS, keepdim=True)
            value = (original + delta * (radius / rms(delta).clamp_min(1e-8)).clamp(max=1)).clamp(lo, hi)
        else:
            value = x
        value_a, _, _ = a.change(value, "fit")
        value_b, _, _ = b.change(value, "fit")
        distance = metric.distance(value) if limit is not None or noise_floor is not None else None
        slack = (value_a / (FIT_A * 0.75)).clamp_min(1e-12).sqrt() - 1
        loss = -torch.log1p(value_b / 0.01) + weight_a * slack.clamp_min(0).square()
        feasible = value_a <= FIT_A
        if limit is not None:
            feasible = feasible & (distance <= limit)
            loss = loss + 20 * (distance / limit - 0.98).clamp_min(0).square()
        if noise_floor is not None:
            feasible = feasible & (distance >= noise_floor)
            loss = loss + 20 * (1 - distance / noise_floor).clamp_min(0).square()
        with torch.no_grad():
            update = feasible & (value_b > best_score)
            best = torch.where(update.reshape(shape), value.detach(), best)
            best_score = torch.where(update, value_b.detach(), best_score)
            if step % 10 == 9:
                weight_a = (weight_a * (1 + 0.4 * slack.detach()).clamp(0.8, 1.6)).clamp(0.5, 20)
        loss.mean().backward()
        optimizer.param_groups[0]["lr"] *= 0.993
        optimizer.step()
        if name != "smooth-near":
            with torch.no_grad():
                if radius is not None:
                    delta = x - original
                    x.copy_(original + delta * (radius / rms(delta).clamp_min(1e-8)).clamp(max=1))
                x.clamp_(lo, hi)
        did_steps += 1
    return best, did_steps, best_score >= 0, noise_floor


def save_array(path, value):
    temporary = path.with_stem(path.stem + ".tmp")
    np.save(temporary, value.numpy())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--minutes", type=float, default=28)
    parser.add_argument("--pairs", nargs="+", choices=["-".join(pair) for pair in PAIRS])
    parser.add_argument("--tiers", nargs="+", choices=[tier[0] for tier in (TINY_TIER, *TIERS, SMOOTH_TIER)])
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore", message="No data key provided")
    deadline = time.monotonic() + args.minutes * 60
    ARRAYS.mkdir(exist_ok=True)
    original, starts, metric, predict, noise, sessions, lengths = setup()
    print("Ready", lengths, metric.summarize(original), flush=True)
    result = {
        "starts": starts, "clip_frames": 60, "held_cells": len(sessions),
        "fit_cells": sum(len(cells) for cells in predict["cnn1"].groups["fit"]),
        "raw_model_output_frames": lengths, "scored_output_frames": noise.shape[2],
        "original": metric.summarize(original), "tiers": TIERS, "fit_source_ceiling_pct": 100 * FIT_A,
        "feature_calibration_distances": metric.reference.tolist(), "rows": {},
    }
    save_array(ARRAYS / "original.npy", original)
    if RESULTS.exists():
        result = json.loads(RESULTS.read_text())
    save_json(RESULTS, result)
    tiers = (TINY_TIER, *TIERS, SMOOTH_TIER) if args.tiers else TIERS
    for tier in tiers:
        tier_name = tier[0]
        if args.tiers and tier_name not in args.tiers:
            continue
        for a_name, b_name in PAIRS:
            pair = f"{a_name}-{b_name}"
            if args.pairs and pair not in args.pairs:
                continue
            key = f"{pair}-{tier_name}"
            path = ARRAYS / f"{key}.npy"
            if key in result["rows"] and result["rows"][key]["steps"] >= args.steps and path.exists():
                continue
            if time.monotonic() >= deadline:
                return
            earlier = [f"{pair}-{item[0]}" for item in TIERS[:TIERS.index(tier)]] if tier in TIERS else []
            warm_path = next((ARRAYS / f"{item}.npy" for item in reversed(earlier)
                              if item in result["rows"]), None)
            warm = original if warm_path is None else torch.from_numpy(np.load(warm_path))
            began = time.monotonic()
            a, b = predict[a_name], predict[b_name]
            candidate, steps, feasible, noise_floor = search(
                original, metric, a, b, tier, warm, args.steps, deadline, 411)
            if not steps:
                return
            with torch.no_grad():
                fa, _, _ = a.change(candidate, "fit")
                fb, _, _ = b.change(candidate, "fit")
                va, ma, da = a.change(candidate, "held")
                vb, mb, db = b.change(candidate, "held")
                gap = db - da
                row = {
                    "pair": [a_name, b_name], "tier": tier_name, "steps": steps, "seconds": time.monotonic() - began,
                    "pixel_cap": tier[1], "nominal_train_quantile_cap": tier[2],
                    "array": str(path.relative_to(ROOT)), "feasible_fit": feasible.tolist(),
                    "fit_a_pct": (100 * fa).tolist(), "fit_b_pct": (100 * fb).tolist(),
                    "a_pct": (100 * va).tolist(), "b_pct": (100 * vb).tolist(),
                    "a_response_rms": ma.sqrt().tolist(), "b_response_rms": mb.sqrt().tolist(),
                    "gap_response_rms": gap.square().mean((1, 2)).sqrt().tolist(),
                    "pixel_rms_over_contrast": (rms(candidate - original) /
                                               rms(original - original.mean(DIMS, keepdim=True))).flatten(1).tolist(),
                    **metric.summarize(candidate), **power(gap, noise, sessions),
                }
                if noise_floor is not None:
                    row["noise_distance_floor"] = noise_floor.tolist()
            save_array(path, candidate)
            result["rows"][key] = row
            save_json(RESULTS, result)
            print(f"{key} {steps} steps {row['seconds']:.1f}s",
                  "A/B", np.round(row["a_pct"], 2), np.round(row["b_pct"], 2),
                  "ranks", np.round(row["train_percentile"], 1), flush=True)


if __name__ == "__main__":
    main()
