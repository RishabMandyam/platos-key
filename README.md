# When models of the mouse retina disagree

Small edits to a movie clip make AI models of the same mouse retinal cells disagree.

**Try it:** https://rishabmandyam.github.io/retina-model-disagreement/

![An original and an edited film frame that look almost the same, beside bars showing how much each model's predictions changed: 0.5%, 4.7% and 25%](site/card.png)

## The finding

Several neural networks were fitted to the same 3,144 nerve cells in mouse retinas. The three published ones predict those cells about equally well (mean test correlations 0.49, 0.50 and 0.52). For any two networks, we searched for a small edit to a clip, capped at 12% of its contrast, that barely changes one network's predictions and changes the other's as much as possible.

| Predicted response change, 15 more excerpts, 90 edits | Median | 95% interval |
|---|---:|---:|
| Model the edit is hidden from | 0.53% | 0.52 to 0.55% |
| Model the edit is aimed at | 21% | 8 to 38% |
| Same model, random edit of the same size | 1.3% | 0.1 to 1.4% |

100% is the average difference between an original clip and the 14 other excerpts, with each cell scaled by its usual response variability. Scores can go above 100%. They are measured on 698 well-predicted cells that were not used to build the edit. Medians are over scenes, and intervals come from resampling scenes.

The hidden model stayed below 1% in all 90 edits, and the aimed-at model went above 10% in 62 of them. The effect varies a lot: scene medians run from 4% to 100%.

**What it does not show.** No real retina has seen these edits, so it is not known which model is right. We have not tested how often people spot them. All clips come from one film library, and the 15 excerpts were available for model selection when five of the six networks were trained (for the sixth, the split is unconfirmed). Making models disagree on purpose is an established idea ([Prince et al. 2026](https://www.biorxiv.org/content/10.64898/2026.08.16.745063v1.full) tested it on neurons in monkey visual cortex). What we did not find elsewhere is the test on models of the same retinal cells. These are early results and have not been peer reviewed.

[FINDINGS.md](FINDINGS.md) has the full results, including ideas that failed.

## What is here

| Folder | Contents |
|---|---|
| `site/` | The interactive page. The models run in your browser. |
| `research/` | Code and results for each experiment, with a short README in each folder |
| `reviews/` | Critical reviews of each round, written by AI agents. They are not peer review. |
| `pilots/` | First quick tests, including two ideas that were dropped |

To run the page locally: `python3 -m http.server -d site 8765`, then open http://127.0.0.1:8765/

## Credits

Models and software come from [openretina](https://github.com/open-retina/open-retina), and recordings and movies from [Höfling et al. 2024](https://elifesciences.org/articles/86860). The exported models and edited clips in `site/data/` are derived from openretina's [released checkpoints and data](https://huggingface.co/datasets/open-retina/open-retina) and are shared under the same licence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

By Rishab Mandyam. Experiments, code and reviews were done with AI coding agents (Claude and Codex).
