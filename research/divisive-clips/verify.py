"""Independently score the headline clips with unmodified OpenRetina checkpoints."""

import json
from pathlib import Path
import pickle
import warnings

import numpy as np
import torch

from divide import ARRAYS, CACHE, MOVIE, RESULTS, SHIPPED, SMOOTH_TIER, TIERS, TINY_TIER, load_shipped, save_json

HEADLINES = {
    "cnn3-cnn2-near": 0, "cnn1-cnn2-near": 2, "cnn2-cnn1-near": 2, "cnn1-cnn2-smooth-near": 2,
}


def summarize(rows):
    curve = {}
    for tier in ("tiny", "near", "close", "wide", "free", "noise", "smooth-near"):
        for family, prefix in (("different_design", "cnn"), ("same_design", "s")):
            selected = [r for r in rows.values() if r["tier"] == tier and r["pair"][0].startswith(prefix)]
            if not selected:
                continue
            accepted = np.asarray([r["a_pct"] for r in selected]) < 1
            accepted &= np.asarray([r["feasible_fit"] for r in selected])
            summary = {"source_pass": int(accepted.sum()), "attempted": int(accepted.size)}
            for field in ("b_pct", "feature_distance", "train_percentile", "patch_audit_percentile",
                          "median_repeats_per_condition_session"):
                values = np.asarray([r[field] for r in selected], dtype=float)[accepted]
                values = values[np.isfinite(values)]
                summary[f"median_{field}"] = float(np.median(values)) if len(values) else None
            curve.setdefault(tier, {})[family] = summary
    return curve


def check_constraints(result, original):
    tiers = {key: (rms_cap, quantile) for key, rms_cap, quantile in (TINY_TIER, *TIERS, SMOOTH_TIER)}
    base_distance = np.asarray(result["original"]["feature_distance"])
    contrast = np.std(original.numpy(), axis=(2, 3, 4))
    for row in result["rows"].values():
        candidate = np.load(ARRAYS / Path(row["array"]).name)
        assert candidate.shape == original.shape and np.isfinite(candidate).all()
        feasible = np.asarray(row["feasible_fit"])
        assert (np.asarray(row["fit_a_pct"])[feasible] <= result["fit_source_ceiling_pct"] + 1e-5).all()
        cap, quantile = tiers[row["tier"]]
        if cap is not None:
            pixel_rms = np.sqrt(np.mean((candidate - original.numpy()) ** 2, axis=(2, 3, 4))) / contrast
            np.testing.assert_allclose(pixel_rms, row["pixel_rms_over_contrast"], atol=1e-5)
            assert (pixel_rms <= cap + 1e-5).all()
        if quantile is not None:
            distance_cap = np.maximum(base_distance + 0.01,
                                      np.quantile(result["feature_calibration_distances"], quantile))
            assert (np.asarray(row["feature_distance"]) <= distance_cap + 1e-5).all()
        if "noise_distance_floor" in row:
            assert (np.asarray(row["feature_distance"]) + 1e-5 >= row["noise_distance_floor"]).all()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore", message="No data key provided")
    with (CACHE / "responses.pkl").open("rb") as file:
        records = pickle.load(file)
    with MOVIE.open("rb") as file:
        test = torch.as_tensor(pickle.load(file)["test"]).float()
    result = json.loads(RESULTS.read_text())
    original = torch.from_numpy(np.load(ARRAYS / "original.npy"))
    check_constraints(result, original)
    models = {key: load_shipped(name).eval() for key, name in SHIPPED.items()}
    order = models["cnn1"].readout.readout_keys()
    perf = torch.stack([
        torch.cat([model.data_info["pretrained_performance"][key].flatten() for key in order])
        for model in models.values()
    ])
    eligible = torch.where(perf.amin(0) > 0.5)[0]
    eligible = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(0))]
    left = torch.tensor([records[key].session_kwargs["eye"] == "left" for key in order
                         for _ in records[key].test_response])
    all_nonfit = torch.ones(len(left), dtype=torch.bool)
    all_nonfit[eligible[::2]] = False
    scenes = torch.stack([test[:, start:start + 150] for start in range(0, 750, 150)])
    checked = {}
    max_error = 0.0
    for key, best in HEADLINES.items():
        row = result["rows"][key]
        candidate = torch.from_numpy(np.load(ARRAYS / f"{key}.npy"))
        checked[key] = {"index": best}
        for letter, name in zip("ab", row["pair"]):
            model = models[name]

            def stock(x):
                return torch.where(left, model(x.flip(-1)), model(x))

            original_rate = stock(original)
            delta = stock(candidate) - original_rate
            scale = stock(scenes).flatten(0, 1).std(0) + 0.001
            for label, cells in (("698", eligible[1::2]), ("2446", all_nonfit)):
                rated = original_rate[..., cells] / scale[cells]
                ref = (rated[:, None] - rated).square().mean((2, 3)).sum(1) / 4
                pct = 100 * (delta[..., cells] / scale[cells]).square().mean((1, 2)) / ref
                if label == "698":
                    error = (pct - torch.tensor(row[f"{letter}_pct"])).abs().max().item()
                    max_error = max(error, max_error)
                    assert error < 0.001
                checked[key][f"{letter}_pct_{label}"] = pct[best].item()
    result["stock_verification"] = {"headlines": checked, "max_error_percentage_points": max_error}
    result["tiers"] = [TINY_TIER, *TIERS, SMOOTH_TIER]
    result["curve"] = summarize(result["rows"])
    save_json(RESULTS, result)
    print(json.dumps(result["stock_verification"], indent=2))


if __name__ == "__main__":
    main()
