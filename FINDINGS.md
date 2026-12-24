# Findings log

Newest first. Every entry says what was tested, what happened, and how sure we are.

## Lead finding: a tiny edit that only one AI model of the retina reacts to

Several neural networks were fitted to the same 3,144 mouse retinal neurons. They predict those neurons about equally well (mean test correlation 0.49, 0.50 and 0.52 over all cells for the three published ones) and agree with each other on natural movies (about 0.9). All are convolutional networks. "CNN 3" is the larger one, which openretina labels `gru` although its recurrent layer is switched off. Three more are copies of CNN 1 that we retrained from different random seeds.

**2026-12-24, 5 clips in 6 directions, scores recomputed independently.** Each edit was built to be hidden from one model and seen by another, at 12% of the clip's contrast. The original and edited clips are hard to tell apart by eye. 100% means "as different as another clip from the same movie" (squared response change), scored on neurons not used to build the edit. Medians over 5 clips:

| Hidden from | Aimed at | Hidden model | Aimed-at model | Third published model | Retrained copies of CNN 1 |
|---|---|---:|---:|---:|---:|
| CNN 1 | CNN 2 | 0.6% | 28% | 1.3% | 0.7% |
| CNN 1 | CNN 3 | 0.5% | 25% | 1.5% | 0.8 to 0.9% |
| CNN 2 | CNN 1 | 0.6% | 15% | 5.5% | 6 to 8% |
| CNN 2 | CNN 3 | 0.6% | 26% | 2.3% | 1.8 to 2.2% |
| CNN 3 | CNN 1 | 0.6% | 16% | 7.5% | 5 to 10% |
| CNN 3 | CNN 2 | 0.6% | 27% | 1.8% | 1.6 to 2.0% |

A random edit of the same size and spectrum moves the aimed-at model by about 0.9%. The strongest clip moves CNN 2 by 111% and CNN 3 by 0.5%. Using smoother edits gives larger effects (median 36%). The aimed-at model reacted most of all six in 59 of 60 clips.

**What this says.** Models that look interchangeable on ordinary tests each react strongly to small changes that the others ignore. Retraining matters less than design: between copies of one design the median is 6.5%, against 25% between designs. Because five of six models usually ignore an edit, the odd one out is probably wrong, but only a real retina can settle that.

**Could it be settled?** Using the noise in the recorded repeats, about 5 to 7 repeats per clip should be enough to tell two models apart on the three best clips. This assumes the predicted change carries over to a new retina.

**Limits.** Five clips from one 25-second movie. "Looks natural" was judged by contrast, gradients and spectra, which can miss small artificial structure. No real retina has seen the edits. Small edits that fool neural networks are a well-known effect in image recognition, and adversarial images built from models of monkey V4 have been shown to real neurons. No earlier use for splitting models of the same retinal neurons was found.

Code: `research/divisive-clips/`. Review: `reviews/round-2.md`.

## Replaced: "models share their blind spots on movie-like clips"

**2026-12-24.** Edits built only to fool one model also nearly fooled the others when they were smooth (1.7% change, against 59% for a random edit of the same size), but not when built from noise (24%). The numbers hold and were recomputed. The conclusion did not: an edit aimed at splitting the models finds large differences very close to the original clip. Code: `research/seed-control/`. The first 8-clip pilot is in `pilots/twin-blind-spots/`.

## Did not hold up: model disagreement as a warning sign

**2026-12-24.** The pilot suggested that when the networks disagree, they are further from the real neurons (partial rank correlation 0.19 and 0.29 in two recordings). An independent check on all 67 recordings and all 3,144 cells found that this is not useful as a warning. Disagreement tracks error (0.10), but the size of the predicted response does so better (0.22), and adding disagreement to simple signals made the prediction of error slightly worse. After controlling for six simple signals, almost nothing is left (0.01, 95% interval 0.00 to 0.02).

The pilot's own measure stays positive in all 67 recordings (mean 0.18), but it keeps only cells chosen by test performance and controls only for response size. All recordings share the same five test scenes, so 67 out of 67 is weaker evidence than it sounds. The pilot also forgot to mirror the movie for left-eye recordings; neither of its two recordings gave wrong model scores, but 23 of the 67 would have. Code: `research/recorded-check/`.

## Ruled out: images a mouse cannot tell apart but a marmoset can

**2026-12-24.** Pairs optimised to look the same to a marmoset model (2 to 5% of an unrelated photo) looked 59 to 100% different to a mouse model. But a separately trained marmoset model also rated them completely different (89% and 361%), while rating slight blur or noise as almost no change (at most 1.2%). The effect belongs to the particular networks, not the species. Code: `pilots/cross-species-metamers/`.

## Parked: whose eyes does AI see through?

**2026-12-24.** In the public THINGS odd-one-out data, whether a person sides with a word-based AI model over the crowd is a stable trait (split-half r = 0.60 after controlling for carefulness, 891 people with at least 1,000 choices). It is also tiny: about 2.6 percentage points between people. A short personal quiz would be mostly noise. Code: `pilots/things-ai-alignment/`.
