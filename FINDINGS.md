# Findings log

Newest first. Every entry says what was tested, what happened, and how sure we are.

## Lead idea: do AI models of the same eye share blind spots?

Three neural networks were fitted by the openretina project to the same 3,144 mouse retinal neurons. They predict those neurons about equally well (mean test correlation 0.49, 0.50 and 0.52 over all cells). All three are convolutional networks; "CNN 3" is the larger one, which openretina labels `gru` although its recurrent layer is switched off.

**2026-12-24, pilot, 8 clips. Survived review, with limits.** An impostor clip was built from noise so that one network responds as if it were the original. 100% means "as different as an unrelated clip" (squared response change). Scored on neurons not used to build the impostor.

| Built to fool | CNN 1 sees | CNN 2 sees | CNN 3 sees |
|---|---:|---:|---:|
| CNN 1 | 4% | 43% | 39% |
| CNN 2 | 27% | 7% | 48% |
| CNN 3 | 54% | 76% | 9% |

The gap appeared for every one of the 8 clips. With a stricter reference (all seven other clips), the ranges are 3 to 7% for the network that was fooled and 21 to 67% for the others.

Not yet known: whether two training runs of one design disagree just as much, and whether the effect holds for natural-looking clips. Transfer of such clips between models is an established method (human fMRI, mouse cortex); no earlier use on models of the same retinal neurons was found. Code: `pilots/twin-blind-spots/`. Review: `reviews/round-1.md`.

## Did not hold up: model disagreement as a warning sign

**2026-12-24.** The pilot suggested that when the networks disagree, they are further from the real neurons (partial rank correlation 0.19 and 0.29 in two recordings). An independent check on all 67 recordings and all 3,144 cells found that this is not useful as a warning. Disagreement tracks error (0.10), but the size of the predicted response does so better (0.22), and adding disagreement to simple signals made the prediction of error slightly worse. After controlling for six simple signals, almost nothing is left (0.01, 95% interval 0.00 to 0.02).

The pilot's own measure stays positive in all 67 recordings (mean 0.18), but it keeps only cells chosen by test performance and controls only for response size. All recordings share the same five test scenes, so 67 out of 67 is weaker evidence than it sounds. The pilot also forgot to mirror the movie for left-eye recordings; neither of its two recordings gave wrong model scores, but 23 of the 67 would have. Code: `research/recorded-check/`.

## Ruled out: images a mouse cannot tell apart but a marmoset can

**2026-12-24.** Pairs optimised to look the same to a marmoset model (2 to 5% of an unrelated photo) looked 59 to 100% different to a mouse model. But a separately trained marmoset model also rated them completely different (89% and 361%), while rating slight blur or noise as almost no change (at most 1.2%). The effect belongs to the particular networks, not the species. Code: `pilots/cross-species-metamers/`.

## Parked: whose eyes does AI see through?

**2026-12-24.** In the public THINGS odd-one-out data, whether a person sides with a word-based AI model over the crowd is a stable trait (split-half r = 0.60 after controlling for carefulness, 891 people with at least 1,000 choices). It is also tiny: about 2.6 percentage points between people. A short personal quiz would be mostly noise. Code: `pilots/things-ai-alignment/`.
