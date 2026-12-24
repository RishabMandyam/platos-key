"""For every divisive clip, ask how strongly ALL six models react, with a random edit of the same size as control."""

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/seed-control"))
from train import CACHE, MOVIE, build_model, load_shipped  # noqa: E402

CLIPS = ROOT / ".data/divisive-clips"
SHIPPED = {"cnn1": "cnn", "cnn2": "cnn_old", "cnn3": "gru"}
SEEDS = {"s17": 17, "s29": 29, "s41": 41}
AXES = (2, 3, 4)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    warnings.filterwarnings("ignore")
    models = {name: load_shipped(file).eval() for name, file in SHIPPED.items()}
    order = models["cnn1"].readout.readout_keys()
    perf = torch.stack([torch.cat([m.data_info["pretrained_performance"][k].flatten() for k in order])
                        for m in models.values()]).amin(0)
    config = OmegaConf.load(CACHE / "cnn_config.yaml")
    for name, seed in SEEDS.items():
        state = torch.load(CACHE / f"seed-{seed}-cpu-best.pt", map_location="cpu", weights_only=False)
        models[name] = build_model(config, state["info"])
        models[name].load_state_dict(state["model"])
        models[name].eval()
        assert models[name].readout.readout_keys() == order
    with (CACHE / "responses.pkl").open("rb") as file:
        records = pickle.load(file)
    left = torch.tensor([records[k].session_kwargs["eye"] == "left" for k in order for _ in records[k].test_response])
    cells = torch.where(perf > 0.5)[0]
    held = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))][1::2]
    with MOVIE.open("rb") as file:
        test = torch.as_tensor(pickle.load(file)["test"]).float()
    scenes = torch.stack([test[:, s:s + 150] for s in range(0, 750, 150)])
    original = torch.tensor(np.load(CLIPS / "original.npy")).float()

    def rate(model, x):  # left-eye recordings saw the mirrored movie
        return torch.where(left, model(x.flip(-1)), model(x))[..., held]

    scale = {n: rate(m, scenes).flatten(0, 1).std(0) + 0.001 for n, m in models.items()}
    base = {n: rate(m, original) / scale[n] for n, m in models.items()}
    ref = {n: (b[:, None] - b).square().mean((2, 3)).sum(1) / 4 for n, b in base.items()}

    def score(x):
        return {n: (100 * (rate(m, x) / scale[n] - base[n]).square().mean((1, 2)) / ref[n]).tolist()
                for n, m in models.items()}

    def random_edit(x, seed=0):
        d = (x - original).numpy()
        phase = np.angle(np.fft.fftn(np.random.default_rng(seed).standard_normal(d.shape), axes=AXES))
        z = np.fft.ifftn(np.abs(np.fft.fftn(d, axes=AXES)) * np.exp(1j * phase), axes=AXES).real
        z *= np.sqrt((d ** 2).mean(AXES, keepdims=True) / (z ** 2).mean(AXES, keepdims=True))
        return original + torch.tensor(z).float()

    out = {}
    for tier in ("near", "smooth-near"):
        for group in (SHIPPED, SEEDS):
            for a in group:
                for b in group:
                    if a != b:
                        x = torch.tensor(np.load(CLIPS / f"{a}-{b}-{tier}.npy")).float()
                        out[f"{a}-{b}-{tier}"] = {"hidden_from": a, "aimed_at": b, "tier": tier,
                                                  "edit_pct": score(x), "random_pct": score(random_edit(x))}
    Path(__file__).with_name("who_sees_it.json").write_text(json.dumps(out, indent=1) + "\n")

    for tier in ("near", "smooth-near"):
        rows = [v for k, v in out.items() if v["tier"] == tier and v["hidden_from"].startswith("cnn")]
        aimed = np.array([v["edit_pct"][v["aimed_at"]] for v in rows])
        random = np.array([v["random_pct"][v["aimed_at"]] for v in rows])
        print(tier, "| aimed-at model, median", aimed.mean().round(1), np.median(aimed).round(1),
              "| random edit", np.median(random).round(1), "| ratio, median", np.median(aimed / random).round(1),
              "| aimed > 5x random in", int((aimed > 5 * random).sum()), "of", aimed.size)
        for v in rows:
            print("  hidden from", v["hidden_from"], "aimed at", v["aimed_at"], {n: round(float(np.median(p)), 1) for n, p in v["edit_pct"].items()})
        for target in SHIPPED:
            by = [np.array([v["edit_pct"][n] for n in models if n not in (v["aimed_at"], v["hidden_from"])]) for v in rows if v["aimed_at"] == target]
            print("  aimed at", target, ": bystander models, median", np.median(np.concatenate([b.ravel() for b in by])).round(1),
                  "| aimed-at reacts most of all six in", sum(int((np.array([v["edit_pct"][n] for n in models]).argmax(0) == list(models).index(target)).sum()) for v in rows if v["aimed_at"] == target), "of", 5 * len(by))


if __name__ == "__main__":
    main()
