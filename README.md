# Can you spot the difference?

Small edits to a movie clip make AI models of the same mouse retinal cells disagree.

**Try it:** https://rishabmandyam.github.io/platos-key/

## The finding

Several neural networks were fitted to the same 3,144 nerve cells in mouse retinas. They predict those cells about equally well. For any two of them, a clip can be edited at 12% of its contrast so that one model barely reacts and the other reacts strongly.

| Reaction, 15 new scenes | Typical | 95% interval |
|---|---:|---:|
| Model the edit is hidden from | 0.5% | 0.5 to 0.6% |
| Model the edit is aimed at | 21% | 8 to 38% |
| Same model, random edit of the same size | 1.3% | 0.1 to 1.4% |

100% means as different as another natural clip.

**What it does not show.** No real retina has seen these edits, so it is not known which model is right. Making models disagree on purpose is an established idea ([Prince et al. 2026](https://www.biorxiv.org/content/10.64898/2026.08.16.745063v1.full) tested it on neurons in monkey visual cortex). What we did not find elsewhere is the test on models of the same retinal cells. These are early results and have not been peer reviewed.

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
