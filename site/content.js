// Every word on the page lives here. Numbers come from FINDINGS.md: if a result
// changes, edit `numbers`, `table` and the findings text below.
// (Per-clip scores are in data/, not here. The share card's words are in index.html
// and tools/card.html.)
(function () {
  const numbers = {
    neurons: "3,144",
    scored: "698",
    accuracy: "0.49, 0.50 and 0.52",
    typical: "25%",          // median of the 30 examples on this page, aimed-at model
    strength: "12%",         // cap on the edit's pixel RMS, relative to each channel's contrast
    mostOfSix: "89 of 90",
    overTen: "62 of 90",
    repeats: "5 to 7",
  };
  // 15 more excerpts, 90 edits: median over scenes, 95% scene-bootstrap interval.
  const table = [
    ["Model the edit is hidden from", "0.53%", "0.52–0.55%"],
    ["Model the edit is aimed at", "21%", "8–38%"],
    ["Aimed-at model, random edit of the same size", "1.3%", "0.1–1.4%"],
    ["Aimed-at model, when both models are retrained copies of one design", "7%", "4–8%"],
  ];
  const names = { cnn1: "Model 1", cnn2: "Model 2", cnn3: "Model 3", s17: "Copy A", s29: "Copy B", s41: "Copy C" };
  const percent = (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)}%`;

  window.TEXT = {
    title: "When models of the mouse retina disagree",
    intro: "Tap Original and Edited to compare the same two-second clip. We built the edit to change one AI model’s predictions while barely changing another’s. Both models predict recordings from mouse retinas about equally well. No real retina has seen the edits yet.",
    author: "By Rishab Mandyam",
    names,
    percent,
    numbers,

    loading: "Loading three small networks…",
    loadError: "The interactive part did not load. It has to be served over http (not opened as a file), in a current browser. The findings are below.",

    view: { label: "Picture", grey: "Greyscale", colour: "Colour" },
    channels: { green: "green light", uv: "ultraviolet light", both: "green + ultraviolet (as magenta)" },
    pictureNote: "Mice see green and ultraviolet light, so each clip has both. The models see only 16 × 18 pixels; the pictures are smoothed when enlarged.",

    game: {
      example: (n, total) => `Example ${n} of ${total}`,
      kinds: { strongest: "strongest", typical: "typical", weakest: "weakest" },
      previous: "Previous example",
      next: "Next example",
      which: "Version shown",
      original: "Original",
      edited: "Edited",
      caption: (version, channel) => `${version}, ${channel}`,
      frame: "Position in the clip",
      pause: "Pause",
      play: "Play",
      slow: "Slow motion",
      question: "Do you see a difference?",
      answers: { yes: "Yes", no: "No", unsure: "Not sure" },
      skip: "Just show the results",
      youSaid: {
        yes: "You saw a difference. We have not tested how often people do.",
        no: "You saw no difference. We have not tested how often people do.",
        unsure: "You weren’t sure. We have not tested how often people spot these edits.",
        skip: "We have not tested how often people spot these edits.",
      },
      working: "Running the models in your browser…",
      verdict: (hidden, a, aimed, b) => `${names[hidden]}’s predictions changed ${percent(a)}. ${names[aimed]}’s changed ${percent(b)}.`,
      scaleHeading: "Predicted response change",
      scale: "100% is the average difference between this original and the four other original clips in this demo, with each nerve cell scaled by its usual response variability. Scores can go above 100%.",
      rank: (r, total) => `Ordered by how much the targeted model changed, this example is number ${r} of ${total} (1 is the strongest). The median is about ${numbers.typical}.`,
      roles: { aimed: "edit built to change it", hidden: "edit built to leave it alone", other: "not used to build the edit" },
      random: (v) => `Random edit of the same size: ${percent(v)}`,
      randomNote: "The three scores above were computed just now in your browser. The random-edit scores are saved results. A random edit is this edit with its pattern scrambled (phase-shuffled), keeping its pixel size and its mix of coarse and fine detail.",
      copies: "Three retrained copies of Model 1’s design",
      stored: "Saved results, on the same scale.",
      strongest: "Show the strongest",
      weakest: "Show the weakest",
      locked: "Answer to see what the models say, then experiment with this clip.",
    },

    live: {
      heading: "Experiment with it",
      intro: "The three models run right here in your browser. Paint on the clip or change the edit and watch their predictions move.",
      show: "Picture shows",
      showClip: "Your clip",
      showDiff: (gain) => `The change, ×${gain}`,
      diffNote: "Flat grey means unchanged. Lighter or darker spots are where your clip differs from the original.",
      kind: "Preset edit",
      aimed: "Built to split the models",
      random: "Random, same size",
      strength: "Edit strength",
      strengthValue: (v) => `${v}% of the preset`,
      none: "No preset edit",
      full: "Full preset edit",
      brush: "Brush",
      brushes: { brighter: "Brighter", darker: "Darker", green: "More green, less UV", uv: "More UV, less green" },
      surface: (channel) => `Paintable clip, ${channel}. Arrow keys move the brush, Space paints.`,
      yours: "Your clip",
      change: "The change",
      clear: "Clear paint",
      paintNote: "Drag on a picture to paint, or select it and use the arrow keys and Space. Paint stays in place for the whole clip.",
      scoresHeading: "Predicted response change",
      scores: "From the original clip, computed live. 100% means the same as above.",
      updating: "Updating predictions…",
      timing: (ms) => `Updated in ${Math.round(ms)} ms.`,
      spoken: (scores) => scores.map(([id, v]) => `${names[id]}: ${percent(v)}`).join(", "),
    },

    findings: {
      heading: "What we found",
      lede: "Small movie edits make AI models of the same retinal cells disagree.",
      body: [
        `Several AI models were fitted to the same ${numbers.neurons} nerve cells in mouse retinas. The three published ones predict them about equally well: their mean test correlations across all ${numbers.neurons} cells are ${numbers.accuracy}. All are convolutional neural networks.`,
        `For each pair of models, we searched for a small change to a clip that barely moves one model and moves the other as far as possible. The change was capped at ${numbers.strength} of each colour channel’s contrast (pixel RMS). Predictions were scored on ${numbers.scored} well-predicted cells that were not used to build the edit.`,
        `After finding the effect in the clips on this page, we repeated it on 15 more excerpts from the same film library. The model an edit was hidden from stayed below 1% in all 90 edits. The model it was aimed at went above 10% in ${numbers.overTen}.`,
      ],
      columns: ["Predicted response change, 15 more excerpts", "Median", "95% interval"],
      rows: table,
      tableNote: "Here 100% is the average difference between an original and the 14 other excerpts, with each nerve cell scaled by its usual response variability. Medians are over scenes, and the intervals come from resampling scenes (bootstrap).",
      more: [
        `The effect varies a lot between scenes, with scene medians from 4% to 100%. The aimed-at model changed the most of all six models in ${numbers.mostOfSix} edits. The others usually changed a little, not zero.`,
        "The last row comes from separate searches on copies of one design, trained again from different random starts. Retraining alone is enough to create some disagreement.",
        "A simpler, classic kind of retina model (linear-nonlinear) changed about half as much under edits built against it: 9.6%, against 19.5% for the typical network. It also predicts the cells less well.",
        "Averaging all six networks is not much of a defence. Edits built against the average scored 13%, and in raw response units they moved it 96% as much as the typical single network.",
        `Which model is right? The models cannot tell us, because they learned from the same data. A real retina could. Going by the noise in repeated recordings of the original clips, we estimate that ${numbers.repeats} repeats of each version, original and edited, could tell two models apart in a typical recording on three selected examples. That assumes the predicted effect carries over to a new retina.`,
      ],
      limitsHeading: "Limits",
      limits: [
        "No real retina has seen these edits. Everything here is what models predict.",
        "All clips come from one film library. The 15 excerpts were available for model selection when five of the six networks were trained, and we could not confirm which clips Model 2 was trained on.",
        "We checked that edited clips look natural by contrast, edges and spatial and temporal patterns, which can miss small artificial structure. We have not tested how often people spot the edits.",
        "Making models disagree on purpose is not a new idea: such pictures have been shown to neurons in monkey visual cortex (links below). We found no earlier use on models of the same retinal nerve cells.",
        "These are early results that have not been peer reviewed.",
      ],
    },

    about: {
      heading: "About this page",
      made: "By Rishab Mandyam. Experiments, code and reviews were done with AI coding agents (Claude and Codex).",
      method: (neurons) => `“Models 1–3” are called CNN 1, CNN 2 and CNN 3 in the research files. The first two are openretina’s two CNN checkpoints; CNN 3 is the larger network openretina labels “gru”, with its recurrent layer switched off. The page runs exports of all three on the ${neurons} well-predicted nerve cells set aside for scoring, mirroring the movie for recordings from left eyes. Each model is scored on the second half of the clip, using the first half as lead-in. Clips are stored slightly compressed, so live scores can differ very slightly from the research code.`,
      credit: [
        "Models and software: ", { text: "openretina", href: "https://github.com/open-retina/open-retina" },
        ". Recordings and movie: ", { text: "Höfling et al. 2024, eLife", href: "https://elifesciences.org/articles/86860" },
        ". The models and clips on this page are derived from openretina’s ",
        { text: "released checkpoints and data", href: "https://huggingface.co/datasets/open-retina/open-retina" },
        " and are shared under the same licence, ", { text: "CC BY-SA 4.0", href: "https://creativecommons.org/licenses/by-sa/4.0/" },
        ". Related work in monkey visual cortex: ", { text: "Prince et al. 2026", href: "https://www.biorxiv.org/content/10.64898/2026.08.16.745063v1.full" },
        " and ", { text: "Cowley et al. 2023", href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC10690296/" },
        ". ", { text: "Code and full results", href: "https://github.com/RishabMandyam/retina-model-disagreement" }, ".",
      ],
    },
  };
})();
