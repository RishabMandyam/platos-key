# Findings log

Newest first. Every entry says what was tested, what happened, and how sure we are.

## Lead finding: small movie edits make AI models of the same retinal cells disagree

Several neural networks were fitted to the same 3,144 mouse retinal neurons. The three published ones predict those neurons about equally well (mean test correlation 0.49, 0.50 and 0.52 over all cells) and agree with each other on natural movies (about 0.9). All are convolutional networks. "CNN 3" is the larger one, which openretina labels `gru` although its recurrent layer is switched off. Three more are copies of CNN 1 that we retrained from different random seeds.

Each edit was built to be hidden from one model and seen by another, with its pixel RMS capped at 12% of each channel's contrast. Scores are squared response changes on 698 well-predicted neurons not used to build the edit, each scaled by its usual response variability. 100% is the average difference between the original and the other reference clips (14 others here, 4 others in the first test), and scores can go above it.

**2026-12-24, 15 more excerpts from the same library, 90 edits, scores recomputed independently.** The excerpts were available for model selection for five of the six networks. The split for CNN 2 is unconfirmed.

| Predicted response change | Median over scenes | 95% scene-bootstrap interval |
|---|---:|---:|
| Model the edit is hidden from | 0.53% | 0.52 to 0.55% |
| Model the edit is aimed at | 21% | 8 to 38% |
| Aimed-at model, random edit of the same size | 1.3% | 0.1 to 1.4% |
| Aimed-at model, when both models are retrained copies of one design (separate searches) | 7% | 4 to 8% |

The size of the effect depends heavily on the scene: scene medians run from 4% to 100%. The hidden model stayed below 1% in all 90 edits, and the aimed-at model moved more than 10% in 62 of 90. It reacted most of all six models in 89 of 90. The first test, on 5 other clips, gave a median of 25% and a strongest case of 111% against 0.5%.

**What this says.** Models that look interchangeable on ordinary tests can disagree sharply about small changes. The other models usually react a little, not zero: all five stayed below 1% in only 10 of 90 edits. The vote of the other models does not show who is right, because they share training data and design. Only a real retina can settle that.

**Two side results.** The classic, simpler kind of retina model (linear-nonlinear) was moved about half as much by edits built against it (9.6%, against 19.5% for the typical network), but it also predicts the neurons less well (0.40 against 0.69 on the well-fitted cells). Averaging all six networks is not much of a defence: edits built against the average scored 13%, but in raw response units they moved it 96% as much as the typical single network.

**Could it be settled?** Using the noise in recorded repeats of the original clips, we estimate that 5 to 7 repeats of each version (original and edited) would tell two models apart in a typical recording, on three selected clips. This assumes the predicted change carries over to a new retina.

**What is and is not new.** Building stimuli that make models disagree is an established idea. Prince et al. 2026 (bioRxiv 10.64898/2026.08.16.745063) showed such images to neurons in monkey visual cortex, and Cowley et al. 2023 (PMC10690296) showed adversarial images to monkey V4 neurons. New here, as far as we found: doing it for models of the same mouse retinal cells, with small capped edits to natural movies, one model held still, and controls for random edits, retraining, a classic model and averaging.

**Limits.** No real retina has seen the edits. Edits are hard to spot by eye in our own viewing, but we did not test people. "Looks natural" was judged by contrast, gradients and spectra. All scenes come from one stimulus library. It is not confirmed which scenes CNN 2 was trained on.

Code: `research/divisive-clips/` (first 5 clips), `research/replication/` (15 scenes). Reviews: `reviews/round-2.md`, `reviews/round-3.md`.

## Replaced: "models share their blind spots on movie-like clips"

**2026-12-24.** Edits built only to fool one model also nearly fooled the others when they were smooth (1.7% change, against 59% for a random edit of the same size), but not when built from noise (24%). The numbers hold and were recomputed. The conclusion did not: an edit aimed at splitting the models finds large differences very close to the original clip. Code: `research/seed-control/`. The first 8-clip pilot is in `pilots/twin-blind-spots/`.

## Did not hold up: model disagreement as a warning sign

**2026-12-24.** The pilot suggested that when the networks disagree, they are further from the real neurons (partial rank correlation 0.19 and 0.29 in two recordings). An independent check on all 67 recordings and all 3,144 cells found that this is not useful as a warning. Disagreement tracks error (0.10), but the size of the predicted response does so better (0.22), and adding disagreement to simple signals made the prediction of error slightly worse. After controlling for six simple signals, almost nothing is left (0.01, 95% interval 0.00 to 0.02).

The pilot's own measure stays positive in all 67 recordings (mean 0.18), but it keeps only cells chosen by test performance and controls only for response size. All recordings share the same five test scenes, so 67 out of 67 is weaker evidence than it sounds. The pilot also forgot to mirror the movie for left-eye recordings; neither of its two recordings gave wrong model scores, but 23 of the 67 would have. Code: `research/recorded-check/`.

## Ruled out: images a mouse cannot tell apart but a marmoset can

**2026-12-24.** Pairs optimised to look the same to a marmoset model (2 to 5% of an unrelated photo) looked 59 to 100% different to a mouse model. But a separately trained marmoset model also rated them completely different (89% and 361%), while rating slight blur or noise as almost no change (at most 1.2%). The effect belongs to the particular networks, not the species. Code: `pilots/cross-species-metamers/`.

## Parked: whose eyes does AI see through?

**2026-12-24.** In the public THINGS odd-one-out data, whether a person sides with a word-based AI model over the crowd is a stable trait (split-half r = 0.60 after controlling for carefulness, 891 people with at least 1,000 choices). It is also tiny: about 2.6 percentage points between people. A short personal quiz would be mostly noise. Code: `pilots/things-ai-alignment/`.
