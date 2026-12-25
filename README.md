# When models of the mouse retina disagree (website)

A static page with no build step and no dependencies. Preview it with a local server (opening the file directly will not work):

```sh
python3 -m http.server -d site 8765
```

| File | What it is |
| --- | --- |
| `content.js` | All page text, including the findings, their numbers and the author line |
| `index.html`, `style.css`, `app.js` | Layout and interaction |
| `model.js` | The three networks in plain JavaScript (six Web Workers: one per network and eye) |
| `data/` | Weights, clips, edits and per-clip scores, written by the export script |
| `tools/export.py` | Rebuilds `data/` from `.data/divisive-clips/` and `research/divisive-clips/who_sees_it.json` |
| `card.png` | The image shown when the page is shared. The share tags are at the top of `index.html`. |
| `tools/card.html` | Draws `card.png` from the opening example |
| `tools/check.mjs` | Compares the browser models with PyTorch, and live scores with `who_sees_it.json` |

```sh
.venv/bin/python site/tools/export.py --check /tmp/retina-check
node site/tools/check.mjs /tmp/retina-check
```

If a result changes, edit `numbers`, `table` and the findings text in `content.js`. If the clips change, rerun `who_sees_it.py` and the export, then redraw the share image with the local server running:

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars --window-size=1200,630 \
  --virtual-time-budget=5000 --screenshot=site/card.png http://127.0.0.1:8765/tools/card.html
```

If the site's address changes, update the three absolute links in `index.html` and the one in the main README.

The retrained copies of CNN 1 are shown from stored scores; only the three published models run live.

Models and clips derive from [openretina](https://github.com/open-retina/open-retina)'s release and are shared under CC BY-SA 4.0. Data from Höfling et al. 2024.
