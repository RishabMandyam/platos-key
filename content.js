// Every word on the page lives here. Numbers come from FINDINGS.md: if a result
// changes, edit `numbers` and `table` below. (Per-clip scores are in data/, not here.)
(function () {
  const numbers = {
    neurons: "3,144",
    accuracy: "0.49, 0.50 and 0.52",
    typical: "25%",          // median reaction of the aimed-at model
    random: "0.9%",          // random edit of the same size, aimed-at model
    strength: "12%",         // edit size relative to the clip's contrast
    smoother: "36%",
    mostOfSix: "59 of 60",
    sameDesign: "6.5%",
    otherDesign: "25%",
    repeats: "5 to 7",
  };
  // Hidden from, aimed at, hidden model, aimed-at model, third model, copies of model 1. Medians over 5 clips.
  const table = [
    [1, 2, "0.6%", "28%", "1.3%", "0.7%"],
    [1, 3, "0.5%", "25%", "1.5%", "0.8–0.9%"],
    [2, 1, "0.6%", "15%", "5.5%", "6–8%"],
    [2, 3, "0.6%", "26%", "2.3%", "1.8–2.2%"],
    [3, 1, "0.6%", "16%", "7.5%", "5–10%"],
    [3, 2, "0.6%", "27%", "1.8%", "1.6–2.0%"],
  ];
  const names = { cnn1: "Model 1", cnn2: "Model 2", cnn3: "Model 3", s17: "Copy A", s29: "Copy B", s41: "Copy C" };
  const percent = (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)}%`;

  window.TEXT = {
    title: "Can you spot the difference?",
    intro: "Below is a two-second film clip and a slightly edited copy. Look for yourself first. Then see what AI models of a mouse’s retina make of it: a change that one model ignores can look large to another that is about equally accurate.",
    author: "By [author name]",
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
      lede: "A small edit can leave one model of the retina unmoved while another, about equally accurate, reacts strongly.",
      body: [
        `Several AI models were fitted to the same ${numbers.neurons} nerve cells in mouse retinas. The three published ones predict them about equally well (mean test correlation ${numbers.accuracy}) and largely agree on natural movies. All are convolutional neural networks.`,
        `For each pair, we searched for a small change to a clip (${numbers.strength} of its contrast) that one model would ignore and the other would not. Scores are measured on nerve cells that were not used to build the edit.`,
        `The model an edit was aimed at typically changed by about ${numbers.typical}. A random change of the same size and texture moves it by about ${numbers.random}. Smoother edits did more (median ${numbers.smoother}). The aimed-at model reacted the most of all six models in ${numbers.mostOfSix} cases.`,
      ],
      columns: ["Edit hidden from → aimed at", "Hidden model", "Aimed-at model", "Third model", "Copies of Model 1"],
      rows: table.map(([h, a, ...rest]) => [`${h} → ${a}`, ...rest]),
      tableNote: "Median change over 5 clips; numbers in the first column are model numbers. 100% means as different as an unrelated clip.",
      more: [
        `Design matters more than the training run. Between retrained copies of one design the typical change is ${numbers.sameDesign}, against ${numbers.otherDesign} between designs.`,
        `Five of six models usually ignore an edit, so the one that reacts is probably wrong. Only a real retina can settle that. Our estimate is that ${numbers.repeats} repeats of each clip could tell two models apart on the three best examples, if the predicted effect carries over to a new retina.`,
      ],
      limitsHeading: "Limits",
      limits: [
        "No real retina has seen these edits. Everything here is what models predict.",
        "Five clips, all from one 25-second movie.",
        "“Looks natural” was judged by contrast, edges and spatial and temporal patterns, which can miss small artificial structure.",
        "Small changes that fool neural networks are well known in image recognition, and pictures built this way from models of monkey visual cortex have been shown to real neurons. We found no earlier use for telling apart models of the same retinal neurons.",
        "These are early results and the numbers may change.",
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
        " and are shared under the same licence, ", { text: "CC BY-SA 4.0", href: "https://creativecommons.org/licenses/by-sa/4.0/" }, ".",
      ],
    },
  };
})();
