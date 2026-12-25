// Every word on the page lives here. Numbers come from FINDINGS.md: if a result
// changes, edit `numbers` and `table` below. (Per-clip scores are in data/, not here.)
(function () {
  const numbers = {
    neurons: "3,144",
    accuracy: "0.49, 0.50 and 0.52",
    typical: "25%",          // median of the 30 examples on this page, aimed-at model
    strength: "12%",         // edit size relative to the clip's contrast
    mostOfSix: "89 of 90",
    repeats: "5 to 7",
  };
  // 15 new scenes, 90 edits: median over scenes, 95% interval over scenes.
  const table = [
    ["Model the edit is hidden from", "0.5%", "0.5–0.6%"],
    ["Model the edit is aimed at", "21%", "8–38%"],
    ["Aimed-at model, random edit of the same size", "1.3%", "0.1–1.4%"],
    ["Aimed-at model, between retrained copies of one design", "7%", "4–8%"],
  ];
  const names = { cnn1: "Model 1", cnn2: "Model 2", cnn3: "Model 3", s17: "Copy A", s29: "Copy B", s41: "Copy C" };
  const percent = (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)}%`;

  window.TEXT = {
    title: "Can you spot the difference?",
    intro: "Below is a two-second film clip and a slightly edited copy. Look for yourself first. Then see what AI models of a mouse’s retina make of it: a change that one model ignores can look large to another that is about equally accurate.",
    author: "By Rishab Mandyam",
    names,
    percent,
    numbers,

    loading: "Loading three small networks…",
    loadError: "The data did not load. This page has to be served over http (not opened as a file), in a current browser.",

    view: { label: "Picture", grey: "Greyscale", colour: "Colour" },
    channels: { green: "Green light", uv: "Ultraviolet light", both: "Green + ultraviolet (as magenta)" },
    pictureNote: "Mice see green and ultraviolet light, so each clip has both. The models see only 16 × 18 pixels; the pictures are smoothed when enlarged.",

    game: {
      example: (n, total) => `Example ${n} of ${total}`,
      previous: "Previous example",
      next: "Next example",
      original: "Original",
      edited: "Edited",
      swapLabel: "Showing",
      hold: "Tap the buttons to swap, or press and hold a picture. Pausing helps.",
      pause: "Pause",
      play: "Play",
      slow: "Slow motion",
      question: "Do you see a difference?",
      answers: { yes: "Yes, I see one", no: "No, they look the same", unsure: "Not sure" },
      youSaid: { yes: "You saw a difference.", no: "You saw no difference.", unsure: "You weren’t sure." },
      working: "Running the models in your browser…",
      verdict: (hidden, a, aimed, b) => `${names[hidden]} reacted ${percent(a)}. ${names[aimed]} reacted ${percent(b)}.`,
      scale: "100% means a change as large as swapping in a completely different clip.",
      rank: (r, total) => `The edit was built to move one model and leave another still. Ordered by how much the targeted model reacted, this example is number ${r} of ${total} (1 is strongest). The typical one is about ${numbers.typical}, so do not judge by the strongest.`,
      roles: { aimed: "edit built to move it", hidden: "edit built to leave it still", other: "not used to build the edit" },
      random: (v) => `Random change of the same size: ${percent(v)}`,
      copies: "Three fresh training runs of Model 1’s design",
      stored: "saved results, not run live",
      typical: "Show a typical one",
      weakest: "Show the weakest",
      locked: "Answer to see what the models say, then experiment with this clip.",
    },

    live: {
      heading: "Experiment with it",
      intro: "The three models run right here in your browser. Change the clip from the example above and watch them react.",
      show: "Picture shows",
      showClip: "Your clip",
      showDiff: (gain) => `The change, ×${gain}`,
      diffNote: "Flat grey means unchanged. Lighter or darker spots are where your clip differs from the original.",
      kind: "Edit",
      aimed: "Built to split the models",
      random: "Random, same size",
      strength: "Edit strength",
      none: "original",
      full: "full edit",
      brush: "Paint on a picture",
      brushes: { brighter: "Brighter", darker: "Darker", green: "Greener", uv: "More UV" },
      clear: "Clear paint",
      paintNote: "Paint stays in place for the whole clip.",
      scores: "Change from the original clip",
      timing: (ms) => `Last update took ${Math.round(ms)} ms.`,
    },

    findings: {
      heading: "What we found",
      lede: "Small movie edits make AI models of the same retinal cells disagree.",
      body: [
        `Several AI models were fitted to the same ${numbers.neurons} nerve cells in mouse retinas. The three published ones predict them about equally well (mean test correlation ${numbers.accuracy}) and largely agree on natural movies. All are convolutional neural networks.`,
        `For each pair, we searched for a small change to a clip (${numbers.strength} of its contrast) that one model would ignore and the other would not. After finding the effect in the clips on this page, we repeated it on 15 new scenes. Scores are measured on nerve cells that were not used to build the edit.`,
      ],
      columns: ["Reaction, 15 new scenes", "Typical", "95% interval"],
      rows: table,
      tableNote: "Median over scenes. 100% means as different as another natural clip.",
      more: [
        `The effect varies a lot: from 4% in the weakest scene to 100% in the strongest. The aimed-at model reacted the most of all six models in ${numbers.mostOfSix} edits. The other models usually reacted a little, not zero.`,
        "A simpler, classic kind of retina model was moved about half as much by edits built against it (10%, against 19% for the typical network). It also predicts the nerve cells less well. Averaging all six networks helped somewhat (13%).",
        `Which model is right? The models cannot tell us, because they learned from the same data. A real retina could. Our estimate is that ${numbers.repeats} repeats of each clip could tell two models apart on the three best examples, if the predicted effect carries over to a new retina.`,
      ],
      limitsHeading: "Limits",
      limits: [
        "No real retina has seen these edits. Everything here is what models predict.",
        "All scenes come from one library of film clips. We could not confirm which of them Model 2 was trained on.",
        "“Looks natural” was judged by contrast, edges and spatial and temporal patterns, which can miss small artificial structure. We have not tested how often people spot the edits.",
        "Making models disagree on purpose is not a new idea: such pictures have been shown to neurons in monkey visual cortex (links below). We found no earlier use on models of the same retinal nerve cells.",
        "These are early results that have not been peer reviewed.",
      ],
    },

    about: {
      heading: "About this page",
      method: (neurons) => `“Models 1–3” are called CNN 1, CNN 2 and CNN 3 in the research files. The first two are openretina’s two CNN checkpoints; CNN 3 is the larger network openretina labels “gru”, with its recurrent layer switched off. The page runs exports of all three on the ${neurons} well-predicted nerve cells set aside for scoring, mirroring the movie for recordings from left eyes. Each model is scored on the second half of the clip, using the first half as lead-in. Clips are stored slightly compressed, so live scores can differ very slightly from the research code.`,
      credit: [
        "Models and software: ", { text: "openretina", href: "https://github.com/open-retina/open-retina" },
        ". Recordings and movie: ", { text: "Höfling et al. 2024, eLife", href: "https://elifesciences.org/articles/86860" },
        ". The models and clips on this page are derived from openretina’s ",
        { text: "released checkpoints and data", href: "https://huggingface.co/datasets/open-retina/open-retina" },
        " and are shared under the same licence, ", { text: "CC BY-SA 4.0", href: "https://creativecommons.org/licenses/by-sa/4.0/" },
        ". Related work in monkey visual cortex: ", { text: "Prince et al. 2026", href: "https://www.biorxiv.org/content/10.64898/2026.08.16.745063v1.full" },
        " and ", { text: "Cowley et al. 2023", href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC10690296/" },
        ". ", { text: "Code and full results", href: "https://github.com/RishabMandyam/platos-key" }, ".",
      ],
    },
  };
})();
