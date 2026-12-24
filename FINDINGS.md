# Findings log

Newest first. Every entry says what was tested, what happened, and how sure we are.

## Lead idea: when do AI models of the same eye stop agreeing?

Three neural networks were fitted by the openretina project to the same 3,144 mouse retinal neurons and predict them about equally well (mean test correlation 0.49, 0.50 and 0.52 over all cells). All are convolutional networks. "CNN 3" is the larger one, which openretina labels `gru` although its recurrent layer is switched off.

An impostor is a clip changed so that one network barely notices. The question is whether the other networks notice. 100% means "as different as an unrelated clip" (squared response change), scored on neurons not used to build the impostor.

**2026-12-24, 12 clips, scores recomputed independently.**

| Impostor | The network it was built on | The other two networks | Same-size random change |
|---|---:|---:|---:|
| Movie-like, small change | 0.02% | 0.4% | 15% |
| Movie-like, larger change | 0.1% | 1.7% | 59% |
| Built from noise | 0.6% | 24% | 168% |

**What this says.** On movie-like clips the networks share most of their blind spots: what fools one very nearly fools all. On noise-like clips they part ways. This replaces the pilot's simpler claim that each network has its own blind spots.

**Training run or design?** Three fresh copies of CNN 1, trained from different random seeds, reached 0.66 test correlation (shipped: 0.68). On noise-built clips, other copies of the same design changed by 10% and other designs by 26%, in the same order for all 12 clips. The gap depends on direction, so "design" is not the whole story.

**Limits.** All clips come from one 25-second movie. No real retina has seen the impostors. The movie-like clips were not built to split the networks, only to fool one, so a clip that is both natural-looking and divisive may still exist. That is the next test.

The earlier 8-clip pilot is in `pilots/twin-blind-spots/`, the current test in `research/seed-control/`, and the review in `reviews/round-1.md`. Transfer of such clips between models is an established method (human fMRI, mouse cortex); no earlier use on models of the same retinal neurons was found.

## Did not hold up: model disagreement as a warning sign

**2026-12-24.** The pilot suggested that when the networks disagree, they are further from the real neurons (partial rank correlation 0.19 and 0.29 in two recordings). An independent check on all 67 recordings and all 3,144 cells found that this is not useful as a warning. Disagreement tracks error (0.10), but the size of the predicted response does so better (0.22), and adding disagreement to simple signals made the prediction of error slightly worse. After controlling for six simple signals, almost nothing is left (0.01, 95% interval 0.00 to 0.02).

The pilot's own measure stays positive in all 67 recordings (mean 0.18), but it keeps only cells chosen by test performance and controls only for response size. All recordings share the same five test scenes, so 67 out of 67 is weaker evidence than it sounds. The pilot also forgot to mirror the movie for left-eye recordings; neither of its two recordings gave wrong model scores, but 23 of the 67 would have. Code: `research/recorded-check/`.

## Ruled out: images a mouse cannot tell apart but a marmoset can

**2026-12-24.** Pairs optimised to look the same to a marmoset model (2 to 5% of an unrelated photo) looked 59 to 100% different to a mouse model. But a separately trained marmoset model also rated them completely different (89% and 361%), while rating slight blur or noise as almost no change (at most 1.2%). The effect belongs to the particular networks, not the species. Code: `pilots/cross-species-metamers/`.

## Parked: whose eyes does AI see through?

**2026-12-24.** In the public THINGS odd-one-out data, whether a person sides with a word-based AI model over the crowd is a stable trait (split-half r = 0.60 after controlling for carefulness, 891 people with at least 1,000 choices). It is also tiny: about 2.6 percentage points between people. A short personal quiz would be mostly noise. Code: `pilots/things-ai-alignment/`.
