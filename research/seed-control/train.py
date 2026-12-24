"""Time and train independently initialized copies of the published low-resolution CNN."""

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from openretina.data_io.base import compute_data_info
from openretina.data_io.cyclers import LongCycler, ShortCycler
from openretina.data_io.hoefling_2024.responses import filter_responses, make_final_responses
from openretina.data_io.hoefling_2024.stimuli import movies_from_pickle
from openretina.models.core_readout import UnifiedCoreReadout, load_core_readout_model

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / ".data/hoefling"
CACHE = ROOT / ".data/seed-control"
MOVIE = DATA / "rgc_natstim_18x16_joint_normalized_2024-01-11.pkl"
RESULTS = Path(__file__).with_name("results.json")
os.environ.setdefault("OPENRETINA_CACHE_DIRECTORY", str(CACHE))


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_shipped(name):
    return load_core_readout_model(str(DATA / f"{name}.ckpt"), "cpu")


def get_recordings(config):
    cache = CACHE / "responses.pkl"
    if cache.exists():
        with cache.open("rb") as file:
            return pickle.load(file)
    fields = ("group_assignment", "group_confidences", "chirp_qi", "d_qi", "roi_ids",
              "natural_spikes", "natural_traces_times", "natural_trigger_times")
    recordings = {}
    with h5py.File(DATA / "rgc_natstim_2024-08-14.h5", "r") as file:
        for key, group in file.items():
            raw = {field: group[field][...] for field in fields}
            raw.update({field: group.attrs[field] for field in ("eye", "scan_sequence_idx", "roi_mask")})
            filtered = filter_responses({key: raw}, **dict(config.quality_checks, verbose=False))
            recordings.update(make_final_responses(filtered, response_type="natural"))
    temp = cache.with_suffix(".tmp")
    with temp.open("wb") as file:
        pickle.dump(recordings, file)
    temp.replace(cache)
    return recordings


def build_model(config, info):
    config.model.n_neurons_dict = info["n_neurons_dict"]
    return UnifiedCoreReadout(data_info=info, **config.model)


def correlation(prediction, target, dim):
    target = target[:, -prediction.shape[1]:]
    prediction = prediction - prediction.mean(dim=dim, keepdim=True)
    target = target - target.mean(dim=dim, keepdim=True)
    norm = (prediction.square().sum(dim) * target.square().sum(dim)).sqrt()
    return (prediction * target).sum(dim) / norm.clamp_min(1e-8)


@torch.no_grad()
def evaluate(model, loaders, device, validation=False):
    model.eval()
    scores = {}
    shared_features = []
    for key, point in ShortCycler(loaders):
        # All sessions see the same validation and test movies, with two eye orientations.
        for movie, features in shared_features:
            if torch.equal(point.inputs, movie):
                break
        else:
            features = model.core(point.inputs.to(device))
            if len(shared_features) < 2:
                shared_features.append((point.inputs, features))
        prediction = model.readout(features, data_key=key)
        scores[key] = correlation(prediction, point.targets.to(device), dim=1).cpu()
    if validation:
        return float(torch.stack([score.mean() for score in scores.values()]).mean())
    return {key: value.squeeze(0) for key, value in scores.items()}


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def test_summary(model, loaders, device, info, pilot_cells, epoch):
    scores = evaluate(model, loaders["test"], device)
    scores = torch.cat([scores[key] for key in info["n_neurons_dict"]])
    return {
        "best_epoch": epoch,
        "test_r_pilot_cells": float(scores[pilot_cells].mean()),
        "test_r_all_cells": float(scores.mean()),
        "test_r_over_half": int((scores > 0.5).sum()),
    }


def train(seed, config, info, loaders, args, pilot_cells, deadline):
    log_path = CACHE / f"seed-{seed}-{args.device}.json"
    best_path = CACHE / f"seed-{seed}-{args.device}-best.pt"
    last_path = CACHE / f"seed-{seed}-{args.device}-last.pt"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(config, info).to(args.device)
    if args.separated:
        from fast import accelerate
        accelerate(model)
    optimizer = instantiate(config.optimizer, params=model.parameters())
    options = OmegaConf.to_container(config.lr_scheduler, resolve=True)
    for key in ("monitor", "interval", "frequency"):
        options.pop(key)
    scheduler = instantiate(options, optimizer=optimizer)
    batches = LongCycler(loaders["train"])
    log = {"seed": seed, "device": args.device, "batches_per_epoch": len(batches), "epochs": []}
    best = early_best = -1.0
    patience = 0
    start_epoch = 1
    if log_path.exists() and last_path.exists():
        log = json.loads(log_path.read_text())
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["random"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if args.device == "mps":
            torch.mps.set_rng_state(state["mps"])
        start_epoch = state["epoch"] + 1
        best, early_best, patience = state["best"], state["early_best"], state["patience"]
    if args.separated:
        log["separated_from_epoch"] = min(start_epoch, log.get("separated_from_epoch", start_epoch))
    for epoch in range(start_epoch, args.epochs + 1):
        if time.monotonic() >= deadline:
            break
        began = time.monotonic()
        model.train()
        print(f"seed {seed} epoch {epoch}, {len(batches)} batches", flush=True)
        for i, (key, point) in enumerate(batches, 1):
            if time.monotonic() >= deadline:
                print(f"Time limit reached on batch {i}", flush=True)
                break
            optimizer.zero_grad(set_to_none=True)
            prediction = model(point.inputs.to(args.device), data_key=key)
            loss = model.loss(prediction, point.targets.to(args.device))
            loss = loss + model.core.regularizer() + model.readout.regularizer(key)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if epoch == 1 and i % 25 == 0:
                print(f"  batch {i}, {time.monotonic() - began:.1f} s", flush=True)
        else:
            validation = evaluate(model, loaders["validation"], args.device, validation=True)
            scheduler.step(validation)
            if validation > early_best + 0.001:
                early_best, patience = validation, 0
            else:
                patience += 1
            if validation > best:
                best = validation
                checkpoint(best_path, {"model": model.state_dict(), "info": info, "epoch": epoch})
            row = {"epoch": epoch, "seconds": round(time.monotonic() - began, 2),
                   "validation_r": validation}
            log["epochs"].append(row)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best,
                     "early_best": early_best, "patience": patience, "random": random.getstate(),
                     "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
            if args.device == "mps":
                state["mps"] = torch.mps.get_rng_state()
            checkpoint(last_path, state)
            if args.test_each_epoch and validation == best:
                log.update(test_summary(model, loaders, args.device, info, pilot_cells, epoch))
                row["best_test_r_pilot_cells"] = log["test_r_pilot_cells"]
            save_json(log_path, log)
            print(row, flush=True)
            if patience < 10:
                continue
        break
    if best_path.exists():
        state = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        log.update(test_summary(model, loaders, args.device, info, pilot_cells, state["epoch"]))
        save_json(log_path, log)
        print({key: val for key, val in log.items() if key != "epochs"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--separated", action="store_true")
    parser.add_argument("--test-each-epoch", action="store_true")
    parser.add_argument("--verify-shipped", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = OmegaConf.load(CACHE / "cnn_config.yaml")
    movies = movies_from_pickle(MOVIE)
    recordings = get_recordings(config)
    shipped = [load_shipped(name) for name in ("cnn", "cnn_old", "gru")]
    keys = shipped[0].readout.readout_keys()
    info = compute_data_info(recordings, movies)
    assert info["n_neurons_dict"] == shipped[0].data_info["n_neurons_dict"]
    info["n_neurons_dict"] = {key: info["n_neurons_dict"][key] for key in keys}
    pilot_cells = torch.stack([
        torch.cat([model.data_info["pretrained_performance"][key].flatten() for key in keys])
        for model in shipped
    ]).amin(dim=0) > 0.5
    loaders = instantiate(config.dataloader, neuron_data_dictionary=recordings, movies_dictionary=movies)
    if args.verify_shipped:
        checks = {}
        for name, model in zip(("cnn", "cnn_old", "gru"), shipped):
            scores = evaluate(model, loaders["test"], "cpu")
            expected = model.data_info["pretrained_performance"]
            computed = torch.cat([scores[key] for key in keys])
            original = torch.cat([expected[key].flatten() for key in keys])
            checks[name] = {
                "test_r_pilot_cells": float(computed[pilot_cells].mean()),
                "test_r_all_cells": float(computed.mean()),
                "max_abs_cell_r_difference_vs_shipped": float((original - computed).abs().max()),
            }
            print(name, checks[name], flush=True)
        save_json(CACHE / "verified-shipped.json", checks)
        return
    deadline = time.monotonic() + 60 * args.minutes
    for seed in args.seeds:
        if time.monotonic() < deadline:
            train(seed, config, info, loaders, args, pilot_cells, deadline)


if __name__ == "__main__":
    main()
