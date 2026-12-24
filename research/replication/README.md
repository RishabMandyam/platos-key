# Replication on 15 validation scenes

One two-second excerpt per scene, frames 60–119 at 30 Hz. Zero-based library IDs are **0, 4, 10, 11, 18, 30, 45, 62, 67, 77, 79, 80, 81, 83, 95**. This is the published CNN 1 validation split, also specified in the CNN 3 and LNP configs and used for the fresh seeds. These clips were available for model selection. The legacy CNN 2 checkpoint ships without a confirmed split. [OpenRetina configs](https://huggingface.co/datasets/open-retina/open-retina/tree/main/model_checkpoints/2026-03-09)

Every search uses 70 Adam steps and a shared scene-specific start. The round 2 near tier supplies the 12% contrast-relative pixel RMS cap per channel, pixel bounds and feature constraints. We reuse the 698 fitting cells and score the same disjoint 698 well-predicted cells. Predictions for left-eye sessions use mirrored inputs. Responses cover the final 30 frames. A score is squared response change, scaled per cell by its natural test-movie response SD plus 0.001 and divided by its mean scaled distance to the 14 other validation excerpts. This denominator differs from round 2. The matched random edit keeps each channel's 3-D Fourier magnitudes and DC while shuffling phase. Feature and pixel limits apply to the optimized clips.

Pair searches keep the designated source under 0.65% on fitting cells. Single-model searches have the same objective for the target as the pair searches, with the source term removed. The LNP and the equal-weight mean of six raw CNN outputs each receive their own single-target search. The scorer measures the mean directly, using its own natural-response scales and reference distances. Raw RMS in inferred-rate units is included for comparisons that depend on normalization.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python research/replication/replicate.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python research/replication/summarize.py
```

The CPU run saves each three-scene batch and resumes with the same arguments. `--groups shipped`, `--groups seeds` and `--groups extra` let you run the three parts separately. The [results JSON](results.json) records scores, fitting constraints and array paths. Arrays use `[scene, channel, frame, height, width]`. The summary resamples whole scenes and keeps all directions and controls for a scene together. The interval reflects variation across this library of scenes for the fitted checkpoints.
