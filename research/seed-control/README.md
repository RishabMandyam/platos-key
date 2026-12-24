# Retina model blind spots

We split the 1,396 cells with test correlation above 0.5 in all three shipped models into 698 fitting and 698 scoring cells. We used 12 non-overlapping two-second excerpts from one held-out movie. A score of 100% is the mean squared response change to three unrelated excerpts, standardized per cell. The untuned control shuffles perturbation phases and matches pixel RMS per clip and channel after clipping.

Smooth stimuli add trilinearly interpolated perturbations at 35% or 70% of clip contrast before clipping, with a penalty on gradient changes. The noise condition starts from white noise. All conditions optimize the builder’s response on fitting cells.

| Stimulus | Pixel correlation | Builder response change | Other models | Untuned control |
| --- | ---: | ---: | ---: | ---: |
| Smooth, 35% | 0.950 [0.941–0.966] | 0.023% [0.002–0.108] | 0.41% [0.04–1.76] | 15.44% [0.58–99.64] |
| Smooth, 70% | 0.846 [0.801–0.911] | 0.121% [0.007–0.648] | 1.69% [0.14–7.97] | 59.49% [2.13–343.76] |
| Noise start | 0.072 [−0.026–0.207] | 0.586% [0.032–2.914] | 24.37% [2.30–126.02] | 167.75% [11.55–525.09] |

Means and observed ranges use the three shipped builders. Smooth clips had 6% or 11% larger pixel gradients on average. The noise condition also traveled farther in pixel space. Retinal responses to these generated clips remain unmeasured.

The three fresh CNNs reached test correlations of 0.658, 0.655 and 0.661 after 13, 16 and 14 epochs. The shipped CNN, older CNN and GRU scored 0.681, 0.686 and 0.695. Checkpoints were selected by validation correlation and needed test correlation of at least 0.65. On noise impostors built by the four same-design CNNs, builders saw 0.30% change [0.03–1.75], other seeds saw 9.93% [1.22–31.00], and the other designs saw 25.60% [7.24–69.45]. Fresh-seed pairs alone averaged 9.88%. For larger smooth clips the corresponding means were 0.056%, 0.71% and 2.81%.

An epoch took 91–130 seconds on CPU with algebraically separated convolutions. The stock MPS trial took 477 seconds and reached 0.466 after one epoch. A separate MPS speed probe hit an interactivity error. GRU retraining was outside the time budget.

Run from the repository root with OpenRetina 1.1.1. The input files are listed in the [pilot README](../../pilots/twin-blind-spots/README.md). Save the config as `.data/seed-control/cnn_config.yaml`. [Published training config](https://huggingface.co/datasets/open-retina/open-retina/resolve/main/model_checkpoints/2026-03-09/hoefling_2024_cnn_low_res_config.yaml)

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python research/seed-control/train.py --verify-shipped
export PYTHONDONTWRITEBYTECODE=1
runner=research/seed-control
.venv/bin/python "$runner/train.py" --device cpu --separated --seeds 17 --epochs 13 --minutes 45
.venv/bin/python "$runner/train.py" --device cpu --separated --seeds 29 --epochs 16 --minutes 45
.venv/bin/python "$runner/train.py" --device cpu --separated --seeds 41 --epochs 14 --minutes 45
.venv/bin/python "$runner/impostors.py" --modes noise smooth_large smooth --minutes 30 \
  --seed-models seed-17-cpu seed-29-cpu seed-41-cpu \
  --sources cnn cnn_old gru seed-17-cpu seed-29-cpu seed-41-cpu
```

[Per-clip scores and training results](results.json) · stimulus arrays and checkpoints in `.data/seed-control/`.

## Notes from a second check

- Every score for the noise and larger smooth clips was recomputed with plain OpenRetina models and matched exactly.
- "GRU" is OpenRetina's label. Its recurrent layer is switched off, so it is a larger CNN ("CNN 3" in `FINDINGS.md`).
- The design gap depends on direction. Noise clips built on CNN 1 variants change CNN 2 by 24%, but clips built on CNN 2 change the CNN 1 variants by only 11%, close to the 7% between seeds (reference: all 11 other clips).
- Fresh seeds trained for 13 to 16 epochs and were accepted once test correlation reached 0.65, so test scores influenced when training stopped.
