# Divisive clips

For each direction A → B, we maximize B's change from the original while keeping A below 0.65% on 698 fitting cells. A disjoint set of 698 cells is scored independently. Both sets reuse the seed-control split of cells with shipped test correlation above 0.5 in all three models. We render the same physical clip for each session, horizontally mirrored for left eyes. Each 60-frame excerpt yields 30 scored frames after the model's initial context. Scores are mean squared response changes divided by the mean change to the four other originals, with each cell scaled by its model's SD on the five real test scenes.

The source-relative RMS limits are 4%, 12%, 28%, 60% and 120% of each channel's contrast, followed by a white-noise start with no pixel RMS cap. The first four tiers also limit training-feature distance to the 95th, 95th, 95th and 99th calibration quantiles. A source already beyond a cutoff is allowed its original distance plus 0.01. The noise start retains at least 85% of its initial feature distance. We also search at the 12% cap with the earlier smooth trilinear basis. The distance is a regularized Mahalanobis distance of channel means, contrast, cross-channel correlation, spatial and temporal gradients, and Fourier power bands. We exclude validation scenes and split the 94 remaining library scenes across feature fitting and calibration, with two 60-frame windows each. The patch audit uses separate 12-frame by 9 × 8 pixel summaries of mean, contrast and gradient magnitude and shape. It does not enter the search. CNN 3 is the recurrence-disabled checkpoint labeled `gru`. The `s17`, `s29` and `s41` checkpoints are fresh CNN 1 copies.

For power, we use each model's edit-minus-original response and project the recorded repeat residuals onto the predicted difference between these two change traces. We estimate projected single-trial variance across five aligned windows from the three repeats, retaining temporal and within-session covariance. The counts assume independent conditions and repeats, equal noise for both conditions, a preregistered projection, and Gaussian testing at two-sided α = 0.05 and 80% power. A population estimate uses only simultaneously recorded held-out cells, at least five per session. The data contain repeats of the original movie. The estimates depend on the size and timing of the predicted changes carrying over to real retinas.

```sh
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python research/divisive-clips/divide.py --minutes 12 --steps 70
.venv/bin/python research/divisive-clips/divide.py --tiers tiny smooth-near --minutes 6 --steps 70
.venv/bin/python research/divisive-clips/divide.py --tiers noise --minutes 8 --steps 180
.venv/bin/python research/divisive-clips/verify.py
```

[Results](results.json) are saved after each pair and tier. The 28–120% searches start from the previous capped winner. The curve gives best-found values. We extend the separate noise search from the same initialization because many initial runs miss the source ceiling. The verifier adds the curve among clips that pass both source ceilings and independently checks four headline stimuli. Each `.data/divisive-clips/*.npy` contains five clips in the same order as `original.npy` and the `starts` list. Layout is `[clip, channel, time, height, width]` at 30 fps, with zero-based indices.

## Who else sees the edit?

`who_sees_it.py` scores every 12% clip with all six models and adds a random edit with the same size and spectrum. Results are in `who_sees_it.json`. The model an edit was aimed at reacted most of all six in 59 of 60 clips.
