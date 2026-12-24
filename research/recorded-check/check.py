"""Audit checkpoint scores and compare recording-free warning scores on the test movie."""

import os

for variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "3"

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import rankdata

from openretina.data_io.hoefling_2024.responses import compute_test_responses, upsample_traces
from openretina.eval.metrics import correlation_numpy
from openretina.models.core_readout import load_core_readout_model

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / ".data" / "hoefling"
MODELS = ("cnn", "cnn_old", "gru", "lnp")
BASELINES = ("level", "excursion", "speed", "contrast", "motion", "train_distance")
SCENE = 150
CROP = 30
SHIPPED_ATOL = 1e-5
PILOT_SESSIONS = {"session_1_ventral2_20201030", "session_2_ventral2_20201021"}


def responses(group):
    mask = (
        np.isin(group["group_assignment"][:], np.arange(1, 33))
        & ((group["chirp_qi"][:] >= 0.35) | (group["d_qi"][:] >= 0.6))
        & (group["group_confidences"][:].max(axis=1) >= 0.25)
    )
    # The official loader uses triggers from the first retained ROI.
    traces = upsample_traces(
        group["natural_trigger_times"][np.flatnonzero(mask)[0]],
        group["natural_spikes"][mask],
        group["natural_traces_times"][mask],
        stim_id=5,
    )
    _, mean, trials = compute_test_responses(traces)
    return mean.T, trials.transpose(2, 1, 0)


def blocks(width):
    starts = np.concatenate([
        np.arange(start + CROP, start + SCENE, width) for start in range(0, 750, SCENE)
    ])
    return starts[:, None] + np.arange(width)


def stimulus_features(movie, indices):
    test = movie["test"].transpose(1, 0, 2, 3)
    train = movie["train"].transpose(1, 0, 2, 3)
    width = indices.shape[1]
    # The non-test library includes validation clips and excludes all test repeats.
    # Use nonoverlapping candidate windows, entirely within each library clip.
    reference = np.ascontiguousarray(train).reshape(-1, width * 2 * 18 * 16)
    query = test[indices].reshape(len(indices), -1)
    distance_sq = (
        np.einsum("ij,ij->i", query, query)[:, None]
        + np.einsum("ij,ij->i", reference, reference)[None, :]
        - 2 * (query @ reference.T)
    )
    distance = np.sqrt(np.maximum(distance_sq.min(axis=1), 0) / query.shape[1])
    contrast = test.std(axis=(2, 3))[indices].mean(axis=(1, 2))
    motion = np.abs(test[indices] - test[indices - 1]).mean(axis=(1, 2, 3, 4))
    return np.stack((contrast, motion, distance), axis=1)


def ranks(values):
    return rankdata(values, axis=0) / (len(values) + 1)


def corr(a, b):
    return correlation_numpy(a, b, axis=0)


def rank_score(a, b):
    return float(corr(ranks(a), ranks(b)).mean())


def partial_residuals(d, e, baseline, scenes):
    dr, er = ranks(d), ranks(e)
    for cell in range(d.shape[1]):
        x = ranks(baseline[:, cell])
        design = np.column_stack((scenes, x, x ** 2))
        outcomes = np.column_stack((dr[:, cell], er[:, cell]))
        residual = outcomes - design @ np.linalg.lstsq(design, outcomes, rcond=None)[0]
        dr[:, cell], er[:, cell] = residual.T
    return dr, er


def scores(p, trials, indices, stimulus, sensitivity):
    # All three checkpoints were fit in the same inferred-rate units.
    ensemble = p.mean(axis=0)
    disagreement = p.std(axis=0)[indices].mean(axis=1)
    speed = np.abs(np.diff(ensemble, axis=0, prepend=ensemble[:1]))
    baseline = np.stack((
        ensemble[indices].mean(axis=1),
        np.abs(ensemble - np.median(ensemble, axis=0))[indices].mean(axis=1),
        speed[indices].mean(axis=1),
        *np.broadcast_to(stimulus.T[:, :, None], (3, len(indices), ensemble.shape[1])),
    ), axis=-1)
    error = (ensemble - trials.mean(axis=0)) ** 2
    # Subtract estimated finite-repeat noise in squared error to the trial mean.
    corrected = error - trials.var(axis=0, ddof=1) / len(trials)
    e = error[indices].mean(axis=1)
    corrected_e = corrected[indices].mean(axis=1)
    baseline_ranks = ranks(baseline)
    response_score = baseline_ranks[:, :, :3].mean(axis=2)
    simple_score = (response_score + baseline_ranks[:, :, 3:].mean(axis=2)) / 2
    added = (simple_score + ranks(disagreement)) / 2
    response_added = (response_score + ranks(disagreement)) / 2
    result = {
        name: rank_score(baseline[:, :, i], e) for i, name in enumerate(BASELINES)
    }
    result.update(
        disagreement=rank_score(disagreement, e),
        response_rank_score=rank_score(response_score, e),
        simple_rank_score=rank_score(simple_score, e),
        augmented_rank_score=rank_score(added, e),
        augmented_response_rank_score=rank_score(response_added, e),
        corrected_disagreement=rank_score(disagreement, corrected_e),
        corrected_added_delta=rank_score(added, corrected_e) - rank_score(simple_score, corrected_e),
    )
    result["added_delta"] = result["augmented_rank_score"] - result["simple_rank_score"]
    result["response_added_delta"] = result["augmented_response_rank_score"] - result["response_rank_score"]
    result["disagreement_minus_level"] = result["disagreement"] - result["level"]
    result["level_added_delta"] = rank_score(
        0.75 * baseline_ranks[:, :, 0] + 0.25 * ranks(disagreement), e
    ) - result["level"]
    if sensitivity:
        return result

    per_scene = (SCENE - CROP) // indices.shape[1]
    scenes = np.repeat(np.eye(5), per_scene, axis=0)
    dr, er = partial_residuals(disagreement, e, baseline, scenes)
    result["partial"] = float(corr(dr, er).mean())
    dr_corrected, er_corrected = partial_residuals(disagreement, corrected_e, baseline, scenes)
    result["corrected_partial"] = float(corr(dr_corrected, er_corrected).mean())
    # A held-apart target avoids using its own prediction in the spread score.
    cnn_error = ((p[0] - trials.mean(axis=0)) ** 2)[indices].mean(axis=1)
    other_spread = (np.abs(p[1] - p[2]) / 2)[indices].mean(axis=1)
    cnn_rate = p[0]
    cnn_baseline = baseline.copy()
    cnn_baseline[:, :, 0] = cnn_rate[indices].mean(axis=1)
    cnn_baseline[:, :, 1] = np.abs(cnn_rate - np.median(cnn_rate, axis=0))[indices].mean(axis=1)
    cnn_baseline[:, :, 2] = np.abs(np.diff(cnn_rate, axis=0, prepend=cnn_rate[:1]))[indices].mean(axis=1)
    dr_cnn, er_cnn = partial_residuals(other_spread, cnn_error, cnn_baseline, scenes)
    result["held_apart_cnn_partial"] = float(corr(dr_cnn, er_cnn).mean())

    # Synchronous, within-scene offset of already adjusted residuals. Diagnostic only.
    by_scene = dr.reshape(5, per_scene, -1)
    result["offset_placebo"] = [
        float(corr(np.roll(by_scene, offset, axis=1).reshape(dr.shape), er).mean())
        for offset in range(2, per_scene - 1)
    ]
    result["within_scene"] = [
        {
            "disagreement": rank_score(disagreement[inside], e[inside]),
            "added_delta": rank_score(added[inside], e[inside]) - rank_score(simple_score[inside], e[inside]),
            "response_added_delta": (
                rank_score(response_added[inside], e[inside]) - rank_score(response_score[inside], e[inside])
            ),
            "partial": float(corr(dr[inside], er[inside]).mean()),
        }
        for inside in scenes.T.astype(bool)
    ]
    return result


def pilot_scores(p, mean, pearson, reproduce_shifts):
    selected = np.min(pearson[:3], axis=0) > 0.4

    def z(x):
        return (x - x.mean(axis=-2, keepdims=True)) / (x.std(axis=-2, keepdims=True) + 1e-6)

    if not selected.any():
        return None
    predictions = z(p[:, :, selected])
    ensemble = predictions.mean(axis=0)
    d = predictions.std(axis=0).reshape(48, 15, -1).mean(axis=1)
    e = ((ensemble - z(mean[:, selected])) ** 2).reshape(48, 15, -1).mean(axis=1)
    size = np.abs(ensemble).reshape(48, 15, -1).mean(axis=1)[:, :, None]
    dr, er = partial_residuals(d, e, size, np.ones((48, 1)))
    result = {"selected_cells": int(selected.sum()), "partial": float(corr(dr, er).mean())}
    if reproduce_shifts:
        null = []
        for shift in range(4, 44):
            shifted, _ = partial_residuals(np.roll(d, shift, axis=0), e, size, np.ones((48, 1)))
            null.append(float(corr(shifted, er).mean()))
        result["max_raw_shift"] = max(null)
    return result


def summarize(recordings, field):
    rows = list(recordings.values())
    dates = [row["date"] for row in rows]
    unique = sorted(set(dates))
    membership = [np.flatnonzero(np.asarray(dates) == date) for date in unique]
    rng = np.random.default_rng(20261224)
    draw = rng.integers(len(unique), size=(10000, len(unique)))
    n_in_draw = np.array([len(group) for group in membership])[draw].sum(axis=1)
    out = {}
    for metric, value in rows[0][field].items():
        if isinstance(value, list):
            continue
        values = np.array([row[field][metric] for row in rows])
        totals = np.array([values[group].sum() for group in membership])
        boot = totals[draw].sum(axis=1) / n_in_draw
        out[metric] = {
            "mean": float(values.mean()),
            "date_cluster_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "positive_recordings": int(np.sum(values > 0)),
        }
    return out


def save(result):
    path = HERE / "results.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with next(DATA.glob("*.pkl")).open("rb") as file:
        movie = pickle.load(file)
    test = torch.as_tensor(movie["test"], dtype=torch.float32)[None]
    models = {name: load_core_readout_model(str(DATA / f"{name}.ckpt"), "cpu").eval() for name in MODELS}
    tests = {"right": test, "left": test.flip(-1)}
    # The official loader mirrors left-eye stimuli. Its mislabeled-session exception
    # is absent from this release. Reuse only the matching movie's shared core.
    features = {
        eye: {name: model.core(stim) for name, model in models.items()}
        for eye, stim in tests.items()
    }
    verified_eyes = set()
    indices = {width: blocks(width) - CROP for width in (15, 30)}
    stimulus = {width: stimulus_features(movie, blocks(width)) for width in indices}
    with h5py.File(DATA / "rgc_natstim_2024-08-14.h5") as source:
        assert len(source) == 67
        assert all(set(source) == set(model.data_info["n_neurons_dict"]) for model in models.values())
        result = {"recordings_expected": len(source), "recordings": {}}
        recordings = result["recordings"]
        for key, group in source.items():
            eye = str(group.attrs["eye"])
            y, trials = responses(group)
            y, trials = y[CROP:], trials[:, CROP:]
            np.testing.assert_allclose(y, trials.mean(axis=0))
            assert np.isfinite(y).all() and np.isfinite(trials).all()
            pred = []
            verification = {}
            pearson = []
            for name, model in models.items():
                prediction = model.readout(features[eye][name], data_key=key)
                if eye not in verified_eyes:
                    torch.testing.assert_close(prediction, model(tests[eye], data_key=key))
                p = prediction[0].numpy()
                assert p.shape == y.shape == (720, model.data_info["n_neurons_dict"][key])
                assert np.isfinite(p).all()
                shipped = np.asarray(model.data_info["pretrained_performance"][key]).ravel()
                model.evaluation_loss(prediction, torch.as_tensor(y, dtype=prediction.dtype)[None])
                observed = model.evaluation_loss._per_neuron_correlations.numpy()
                delta = abs(shipped - observed)
                pearson.append(observed)
                pred.append(p)
                verification[name] = {
                    "recomputed_mean": float(observed.mean()),
                    "shipped_mean": float(shipped.mean()),
                    "abs_mean_diff": float(abs(observed.mean() - shipped.mean())),
                    "max_cell_abs_diff": float(delta.max()),
                    "cells_over_tolerance": int((delta > SHIPPED_ATOL).sum()),
                }
            verified_eyes.add(eye)
            p = np.stack(pred[:3]).astype(np.float64)
            recordings[key] = {
                "date": str(group.attrs["date"]),
                "eye": eye,
                "cells": y.shape[1],
                "shipped_scores": verification,
                "pilot": pilot_scores(p, y, np.stack(pearson), key in PILOT_SESSIONS),
                "blocks_0.5s": scores(p, trials, indices[15], stimulus[15], sensitivity=False),
                "blocks_1s": scores(p, trials, indices[30], stimulus[30], sensitivity=True),
            }
            save(result)
            print(f"{len(recordings):2}/{len(source)}  {key}  {len(y.T)} cells", flush=True)

    result["summary"] = {
        "cells": sum(row["cells"] for row in recordings.values()),
        "recording_dates": len({row["date"] for row in recordings.values()}),
        "left_eye_recordings": sum(row["eye"] == "left" for row in recordings.values()),
        "shipped_cell_tolerance": SHIPPED_ATOL,
        "shipped": {
            name: {
                "recordings_matching_every_cell": sum(
                    row["shipped_scores"][name]["cells_over_tolerance"] == 0 for row in recordings.values()
                ),
                "max_cell_abs_diff": max(
                    row["shipped_scores"][name]["max_cell_abs_diff"] for row in recordings.values()
                ),
                "max_recording_mean_abs_diff": max(
                    row["shipped_scores"][name]["abs_mean_diff"] for row in recordings.values()
                ),
            }
            for name in MODELS
        },
        "blocks_0.5s": summarize(recordings, "blocks_0.5s"),
        "blocks_1s": summarize(recordings, "blocks_1s"),
        "scene_means_0.5s": {
            metric: np.mean(
                [[scene[metric] for scene in row["blocks_0.5s"]["within_scene"]] for row in recordings.values()],
                axis=0,
            ).tolist()
            for metric in next(iter(recordings.values()))["blocks_0.5s"]["within_scene"][0]
        },
        "offset_means_0.5s": np.mean(
            [row["blocks_0.5s"]["offset_placebo"] for row in recordings.values()], axis=0
        ).tolist(),
    }
    save(result)


if __name__ == "__main__":
    main()
