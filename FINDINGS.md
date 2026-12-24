# Findings log

Newest first. Every entry says what was tested, what happened, and how sure we are.

## Lead idea: do AI models of the same eye share blind spots?

Three neural networks (two CNN versions, one GRU) were fitted by the openretina project to the same 3,144 mouse retinal neurons. They predict those neurons about equally well (mean test correlation 0.68, 0.69, 0.70 on 1,396 well-fitted cells) and agree with each other on natural movies (0.90 to 0.92).

**2026-12-24, pilot, 8 clips.** An impostor clip was built from noise so that one network responds as if it were the original. 100% means "as different as an unrelated clip". Scored on neurons not used to build the impostor.

| Built to fool | CNN 1 sees | CNN 2 sees | GRU sees |
|---|---:|---:|---:|
| CNN 1 | 4% | 43% | 39% |
| CNN 2 | 27% | 7% | 48% |
| GRU | 54% | 77% | 9% |

**2026-12-24, pilot, 2 recordings.** On recorded responses to a held-out 25 s natural movie, the networks are further from the real neurons when they disagree with each other. Rank correlation after controlling for response size: 0.19 (52 cells) and 0.29 (31 cells); the largest value from time-shifted controls was 0.07 and 0.09.

Not yet known: whether two training runs of one design disagree just as much; whether the effect holds for natural-looking clips; whether it holds across all 67 recordings; whether disagreement beats simpler warning signs. Code: `pilots/twin-blind-spots/`.

## Ruled out: images a mouse cannot tell apart but a marmoset can

**2026-12-24.** Pairs optimised to look the same to a marmoset model (2 to 5% of an unrelated photo) looked 59 to 100% different to a mouse model. But a separately trained marmoset model also rated them completely different (89% and 361%), while rating slight blur or noise as almost no change (at most 1.2%). The effect belongs to the particular networks, not the species. Code: `pilots/cross-species-metamers/`.

## Parked: whose eyes does AI see through?

**2026-12-24.** In the public THINGS odd-one-out data, whether a person sides with a word-based AI model over the crowd is a stable trait (split-half r = 0.60 after controlling for carefulness, 891 people with at least 1,000 choices). It is also tiny: about 2.6 percentage points between people. A short personal quiz would be mostly noise. Code: `pilots/things-ai-alignment/`.
