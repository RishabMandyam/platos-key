"""Validate saved batches and summarize paired comparisons by scene."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILE = HERE / "results.json"
SHIPPED = ("cnn1", "cnn2", "cnn3")
SEEDS = ("s17", "s29", "s41")
CNNS = (*SHIPPED, *SEEDS)


def descriptive(matrix, samples):
    """Median across scene medians with a scene bootstrap and observed range."""
    by_scene = np.median(matrix, axis=1)
    return {
        "median": float(np.median(by_scene)),
        "scene_range": [float(by_scene.min()), float(by_scene.max())],
        "scene_bootstrap_95": np.quantile(np.median(by_scene[samples], axis=1), [0.025, 0.975]).tolist(),
        "all_edits_median": float(np.median(matrix)),
        "all_edits_max": float(np.max(matrix)),
    }


def count(condition):
    return [int(np.sum(condition)), int(np.size(condition))]


def load_rows(result):
    scenes = result["scenes"]
    originals = np.load(ROOT / ".data/replication/original.npy")
    lookup = {}
    for row in result["rows"].values():
        source, target = row["source"], row["target"]
        edited = np.load(ROOT / row["array"])
        base = originals[[scenes.index(scene) for scene in row["scenes"]]]
        assert edited.shape == base.shape
        contrast = np.std(base, axis=(2, 3, 4))
        fractions = np.sqrt(np.mean((edited - base)**2, axis=(2, 3, 4))) / contrast
        np.testing.assert_allclose(fractions, row["pixel_rms_over_contrast"], atol=2e-6)
        assert fractions.max() <= result["contrast_cap"] + 2e-6
        if source is not None:
            assert max(row["fit_source_pct"]) <= result["fit_source_ceiling_pct"]
        for i, scene in enumerate(row["scenes"]):
            key = (source, target, scene)
            assert key not in lookup
            lookup[key] = {
                (kind, metric, n): values[i]
                for kind in ("edit", "random")
                for metric, model_values in row[kind].items()
                for n, values in model_values.items()
            }
    return lookup


def main():
    result = json.loads(FILE.read_text())
    lookup = load_rows(result)
    scenes = result["scenes"]
    samples = np.random.default_rng(714).integers(len(scenes), size=(20000, len(scenes)))

    def scores(source, target, model, kind="edit", metric="pct"):
        return np.array([lookup[source, target, scene][kind, metric, model] for scene in scenes])

    def stats(values):
        matrix = np.asarray(values)
        return descriptive(matrix.reshape(len(scenes), -1), samples)

    summary = {}
    target_by_scene = {}
    for name, models in (("shipped", SHIPPED), ("seeds", SEEDS)):
        pairs = [(a, b) for a in models for b in models if a != b]
        target = np.column_stack([scores(a, b, b) for a, b in pairs])
        source = np.column_stack([scores(a, b, a) for a, b in pairs])
        control = np.column_stack([scores(a, b, b, "random") for a, b in pairs])
        free_target = np.column_stack([scores(None, b, b) for a, b in pairs])
        free_source = np.column_stack([scores(None, b, a) for a, b in pairs])
        other = np.stack([np.column_stack([scores(a, b, n) for n in CNNS if n not in (a, b)])
                          for a, b in pairs], axis=1)
        free_other = np.stack([np.column_stack([scores(None, b, n) for n in CNNS if n != b])
                               for b in models], axis=1)
        free_other_random = np.stack([np.column_stack([scores(None, b, n, "random") for n in CNNS if n != b])
                                      for b in models], axis=1)
        target_by_scene[name] = np.median(target, axis=1)
        row = {
            "target_pct": stats(target), "source_pct": stats(source), "random_target_pct": stats(control),
            "target_minus_random_pp": stats(target - control),
            "single_target_pct": stats(free_target), "single_source_pct": stats(free_source),
            "target_minus_single_pp": stats(target - free_target),
            "target_pct_of_single": stats(100 * target / free_target),
            "pair_other_four_pct": stats(other), "single_other_five_pct": stats(free_other),
            "single_other_four_pct": stats(np.stack(
                [np.column_stack([scores(None, b, n) for n in CNNS if n not in (a, b)])
                 for a, b in pairs], axis=1)),
            "count_pair_source_under_one": count(source < 1),
            "count_pair_target_over_random": count(target > control),
            "count_pair_source_under_one_target_over_ten": count((source < 1) & (target > 10)),
            "count_single_source_under_one": count(free_source < 1),
            "count_pair_target_highest": count(target > np.maximum(source, other.max(2))),
            "count_pair_only_target_over_one": count((target > 1) & (source < 1) & (other.max(2) < 1)),
            "count_single_target_highest": count(np.column_stack([scores(None, b, b) for b in models]) > free_other.max(2)),
            "count_single_other_under_one": count(free_other < 1),
            "count_single_other_within_twice_random": count(free_other <= 2 * free_other_random),
            "count_single_all_five_under_one": count(free_other.max(2) < 1),
            "single_bystander_by_target": {
                b: {"median": float(np.median(free_other[:, j])), "under_one": count(free_other[:, j] < 1)}
                for j, b in enumerate(models)
            },
            "per_scene": {
                str(scene): dict(target=float(np.median(target[i])), source=float(np.median(source[i])),
                                 single_target=float(np.median(free_target[i])))
                for i, scene in enumerate(scenes)
            },
        }
        summary[name] = row

    singles = {n: scores(None, n, n) for n in (*CNNS, "lnp", "mean6")}
    raw = {n: scores(None, n, n, metric="response_rms") for n in singles}
    cnn_median = np.median(np.column_stack([singles[n] for n in CNNS]), axis=1)
    raw_cnn_median = np.median(np.column_stack([raw[n] for n in CNNS]), axis=1)
    summary["shipped_minus_seeds_target_pp"] = stats(target_by_scene["shipped"] - target_by_scene["seeds"])
    summary["individual_single_target"] = {
        n: {"pct": stats(singles[n]), "response_rms": stats(raw[n])} for n in singles
    }
    summary["median_single_cnn"] = {"pct": stats(cnn_median), "response_rms": stats(raw_cnn_median)}
    summary["comparison_to_cnn_median"] = {
        n: {"pct_of_cnn_median": stats(100 * singles[n] / cnn_median),
            "raw_rms_pct_of_cnn_median": stats(100 * raw[n] / raw_cnn_median),
            "pp_difference": stats(singles[n] - cnn_median),
            "higher_count": count(singles[n] > cnn_median)}
        for n in ("lnp", "mean6")
    }
    summary["mean6_on_single_cnn_edits_pct"] = stats(np.column_stack([scores(None, n, "mean6") for n in CNNS]))
    summary["search_seconds"] = sum(row["seconds"] for row in result["rows"].values())
    result["summary"] = summary
    temp = FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(FILE)


if __name__ == "__main__":
    main()
