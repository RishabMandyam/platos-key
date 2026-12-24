# Shared blind spots (website)

A static page with no build step and no dependencies. Preview it with a local server (opening the file directly will not work):

```sh
python3 -m http.server -d site 8765
```

| File | What it is |
| --- | --- |
| `content.js` | All page text, including the findings table and the author line |
| `index.html`, `style.css`, `app.js` | Layout and interaction |
| `model.js` | The three networks in plain JavaScript (runs in three Web Workers) |
| `data/` | Model weights, clips and `results.json` scores, written by the export script |
| `tools/export.py` | Rebuilds `data/` from `.data/` and `research/seed-control/` |
| `tools/check.mjs` | Compares the browser models with PyTorch and `results.json` |

```sh
.venv/bin/python site/tools/export.py --check /tmp/blindspot-check
node site/tools/check.mjs /tmp/blindspot-check
```

To add a kind of clip, add its name to `SETS` in `tools/export.py` (files `.data/seed-control/<name>-<model>-0.npz`, scores under the same name in `results.json`), add a label under `clipKinds` in `content.js`, and rerun the export. New clips must use the same 12 originals.

Models and clips derive from [openretina](https://github.com/open-retina/open-retina)'s release and are shared under CC BY-SA 4.0. Data from Höfling et al. 2024.
