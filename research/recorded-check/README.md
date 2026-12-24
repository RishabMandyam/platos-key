# Does disagreement flag retinal prediction error?

Across 67 Höfling recordings and 3,144 modeled cells, predicted response size ranked errors better than disagreement on the shared 25-second test movie. Adding disagreement made the fixed baseline score worse. Each recording contributes one mean of its per-cell Spearman correlations. Intervals bootstrap 17 recording-date clusters and describe variation across recordings on these five scenes.

| Warning score or comparison | Mean ρ or paired Δρ | 95% date-cluster interval |
| --- | ---: | ---: |
| Predicted response size | 0.215 | [0.195, 0.233] |
| Predicted response speed | 0.178 | [0.158, 0.196] |
| Stimulus motion | 0.131 | [0.114, 0.146] |
| Stimulus contrast | 0.107 | [0.088, 0.123] |
| Distance from the non-test movie library | 0.096 | [0.077, 0.112] |
| Model disagreement | 0.096 | [0.078, 0.115] |
| Disagreement minus response size | −0.119 | [−0.130, −0.107] |
| Combined baseline with disagreement added | −0.026 | [−0.034, −0.015] |
| Response size with 25% disagreement added | −0.003 | [−0.005, −0.001] |
| Partial rank correlation after six controls and scene effects | 0.011 | [−0.001, 0.023] |

The partial correlation falls to 0.006 after subtracting estimated trial-mean noise. The two-model spread has a small adjusted association with error from the third model (ρ = 0.024). One-second blocks also favor response size. Disagreement beat response size in 2 of 67 recordings at 0.5 seconds.

Run from the repository root with the four checkpoints, movie pickle and full HDF5 in `.data/hoefling/`:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python research/recorded-check/check.py
```

OpenRetina 1.1.1 supplies the response preprocessing and evaluation metric. The script reads one recording's fields at a time and uses CPU inference. Mirroring left-eye stimuli reproduces all recording-mean scores within 0.000084. Maximum per-cell differences for CNN, legacy CNN, `gru` and LNP are 0.000203, 0.000506, 0.000385 and 0.000001, respectively. The 0.19 and 0.29 pilot results reappear with its original cell selection and z-scoring. [OpenRetina](https://open-retina.org/) · [Höfling et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11452179/)

For the main analysis, error is squared error of the three-CNN mean against the mean of three inferred-rate repeats in checkpoint units. Disagreement is the standard deviation of the same predictions. Forty half-second blocks exclude the first second of each scene. The baseline equally mixes response and movie ranks. Response features are level, absolute distance from the cell's movie-median level and absolute frame-to-frame change. Movie features are spatial contrast, frame-to-frame change and nearest pixel RMS distance to equal-length non-test windows, including validation clips. The augmented score equally mixes baseline and disagreement ranks. Whole-movie ranks use stimulus and model outputs available offline. No warning-score weights were fitted to recordings.

[results.json](results.json) contains every recording, its alignment check, sensitivity analyses and summary.
