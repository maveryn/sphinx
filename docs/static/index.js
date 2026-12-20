"use strict";
const el = (id) => document.getElementById(id);
const opening = "tiles_line_length__sample_1114";
const node = (tag, text, cls = "") => {
  const n = document.createElement(tag);
  n.textContent = text;
  n.className = cls;
  return n;
};
const fmt = (x) => x.toFixed(1);
const delta = (x) => (x > 0 ? "+" : "") + fmt(x);
const src = (e) => e.media[0].src.replace(/^\.\.\//, "");
function options(id, entries, value) {
  const select = el(id);
  select.replaceChildren(
    ...entries.map((entry) =>
      Array.isArray(entry)
        ? new Option(entry[1], entry[0])
        : new Option(entry, entry),
    ),
  );
  if (value !== undefined) select.value = value;
}
function display(id, e) {
  const image = el(id);
  image.src = src(e);
  image.alt = e.title + " puzzle. " + e.prompt;
}
function examplesPanel(tasks, examples) {
  const byId = new Map(examples.map((e) => [e.id, e]));
  const labels = [
    "All",
    "GPT-5 only",
    "Mini only",
    "Both correct",
    "Both incorrect",
  ];
  const outcome = ({ predictions: [a, b] }) =>
    a.correct ? (b.correct ? 3 : 1) : b.correct ? 2 : 4;
  let active = 0,
    matches = [];
  options("pairTask", [
    ["", "All tasks"],
    ...tasks.map((t) => [t.task, t.title]),
  ]);
  function show() {
    const ex = byId.get(el("pairId").value);
    display("example", ex);
    el("pairName").textContent = ex.title;
    el("question").textContent = ex.prompt;
    el("target").textContent = ex.answer.canonical;
    el("rate").textContent =
      "Example " +
      (el("pairId").selectedIndex + 1) +
      " of " +
      matches.length +
      " in this selection";
    el("previous").disabled = el("next").disabled = matches.length < 2;
    el("predictions").replaceChildren(
      ...ex.predictions.map((p) => {
        const card = node("div", "", p.correct ? "correct" : "incorrect");
        const title = node("h3", p.model);
        title.append(node("span", p.correct ? "Correct" : "Incorrect"));
        const answer = node("div", p.answer, "raw");
        answer.tabIndex = 0;
        card.append(title, answer);
        return card;
      }),
    );
  }
  function update(selected) {
    const task = el("pairTask").value;
    const subset = examples.filter((e) => !task || e.task === task);
    const groups = labels.map((_, i) =>
      i ? subset.filter((e) => outcome(e) === i) : subset,
    );
    matches = groups[active];
    [...el("outcomes").children].forEach((button, i) => {
      button.textContent = labels[i] + " (" + groups[i].length + ")";
      button.disabled = !groups[i].length;
      button.setAttribute("aria-pressed", i === active);
    });
    options(
      "pairId",
      matches.map((e) => [
        e.id,
        e.title + " · " + e.meta.raw_id.split("_").pop(),
      ]),
      selected || matches[0].id,
    );
    show();
  }
  labels.forEach((_, i) => {
    const button = node("button", "");
    button.onclick = () => {
      active = i;
      update();
    };
    el("outcomes").append(button);
  });
  function selectExample(task = "", id) {
    active = 0;
    el("pairTask").value = task;
    update(id);
  }
  el("pairTask").onchange = () => selectExample(el("pairTask").value);
  el("pairId").onchange = show;
  el("all").onclick = () => selectExample("", opening);
  el("firstPair").onclick = () => selectExample("", opening);
  for (const [id, step] of [
    ["previous", -1],
    ["next", 1],
  ]) {
    el(id).onclick = () => {
      const s = el("pairId");
      s.selectedIndex =
        (s.selectedIndex + step + matches.length) % matches.length;
      show();
    };
  }
  document.addEventListener("click", (event) => {
    const link = event.target.closest("a[data-task]");
    if (link) selectExample(link.dataset.task);
  });
  selectExample("", opening);
  return selectExample;
}
function challenge(tasks, examples, selectExample) {
  const form = el("attempt"),
    input = form.elements.namedItem("answer");
  const feedback = (text) => {
    el("feedback").firstChild.nodeValue = text + " ";
  };
  let current;
  function load(ex) {
    current = ex;
    input.value = "";
    el("puzzleQuestion").textContent =
      ex.id === opening ? "How many grid edges are magenta?" : ex.prompt;
    display("puzzle", ex);
    feedback(
      ex.id === opening
        ? "Count each magenta edge once."
        : "Enter a number or an option letter.",
    );
  }
  load(examples.find((e) => e.id === opening));
  el("check").disabled = el("shuffle").disabled = false;
  el("compare").onclick = () => selectExample(current.task, current.id);
  el("shuffle").onclick = () => {
    const others = examples.filter((e) => e !== current);
    load(others[Math.floor(Math.random() * others.length)]);
  };
  form.onsubmit = (event) => {
    event.preventDefault();
    const clean = (s) =>
      s
        .trim()
        .toLowerCase()
        .replace(/^\(([a-f])\)$/, "$1");
    const ok = [current.answer.canonical, ...current.answer.aliases].some(
      (a) => clean(a) === clean(input.value),
    );
    const scores = tasks.find((t) => t.task === current.task).scores;
    feedback(
      (ok ? "Correct." : "The answer is " + current.answer.canonical + ".") +
        " On this task, humans scored " +
        fmt(scores.Human) +
        "% and GPT-5 scored " +
        fmt(scores["GPT-5"]) +
        "%.",
    );
  };
  options(
    "variant",
    Array.from({ length: 8 }, (_, i) => [i, "Example " + (i + 1)]),
  );
  function render() {
    const filtered = tasks.filter(
      (t) => !el("family").value || t.group === el("family").value,
    );
    el("gallery").replaceChildren(
      ...filtered.map((t) => {
        const ex = examples.filter((e) => e.task === t.task)[
          el("variant").value
        ];
        const button = node("button", t.title);
        const image = new Image();
        image.alt = "";
        image.loading = "lazy";
        image.src = src(ex);
        button.prepend(image);
        button.onclick = () => {
          load(ex);
          location.hash = "challenge";
          el("challenge").scrollIntoView();
          input.focus({ preventScroll: true });
        };
        return button;
      }),
    );
  }
  el("family").onchange = el("variant").onchange = render;
  render();
}
function benchmark(tasks) {
  const models = Object.keys(tasks[0].scores).filter((m) => m !== "Human");
  options("modelA", models, "GPT-5");
  options("modelB", models, "GPT-5 Mini");
  let prior = [el("modelA").value, el("modelB").value];
  function render(event) {
    const a = el("modelA"),
      b = el("modelB");
    if (a.value === b.value) {
      if (event.target === a) b.value = prior[0];
      else a.value = prior[1];
    }
    prior = [a.value, b.value];
    const names = ["Human", ...prior],
      diff = el("metric").value === "diff";
    const rows = tasks.filter(
      (t) => !el("group").value || el("group").value === t.group,
    );
    const gap = (t) => t.scores[a.value] - t.scores.Human;
    const sorters = {
      gap: (x, y) => gap(x) - gap(y),
      advantage: (x, y) => gap(y) - gap(x),
      difficulty: (x, y) => x.scores[a.value] - y.scores[a.value],
    };
    if (el("sort").value !== "paper") rows.sort(sorters[el("sort").value]);
    const means = names.map(
      (name) => rows.reduce((sum, t) => sum + t.scores[name], 0) / rows.length,
    );
    el("overview").replaceChildren(
      ...names.map((name, i) => {
        const div = node("div", name);
        div.prepend(
          node(
            "b",
            diff && i
              ? delta(means[i] - means[0]) + " pp"
              : fmt(means[i]) + "%",
          ),
        );
        return div;
      }),
    );
    el("legend").textContent =
      "Average across " +
      rows.length +
      " tasks. " +
      (diff
        ? "Teal indicates a model lead and rust a human lead. Human scores are percentages."
        : "Darker cells indicate higher accuracy.");
    const table = el("heat");
    table.tHead.replaceChildren();
    table.tBodies[0].replaceChildren();
    const header = table.tHead.insertRow();
    for (const name of ["Task", ...names]) {
      const th = node("th", name);
      th.scope = "col";
      header.append(th);
    }
    for (const t of rows) {
      const row = table.tBodies[0].insertRow();
      const title = node("th", "");
      title.scope = "row";
      const link = node("a", t.title);
      link.href = "#responses";
      link.dataset.task = t.task;
      title.append(link, node("small", t.n + " human responses"));
      row.append(title);
      names.forEach((name, i) => {
        const cell = row.insertCell(),
          difference = diff && i > 0;
        const value = t.scores[name] - (difference ? t.scores.Human : 0);
        cell.textContent = difference ? delta(value) : fmt(value);
        const color = difference
          ? value >= 0
            ? "20 155 133"
            : "212 102 53"
          : "110 100 230";
        cell.style.backgroundColor =
          "rgb(" + color + " / " + Math.abs(value) * 0.0032 + ")";
      });
    }
  }
  for (const id of ["modelA", "modelB", "group", "metric", "sort"])
    el(id).onchange = render;
  render();
}
function training({ internal, external, held }) {
  options("trainModel", Object.keys(internal));
  function render() {
    const name = el("trainModel").value;
    const [base, rl] = internal[name],
      other = [external[name], external[name + "-RL"]];
    const settings = {
      overview: [
        ["Familiar tasks", "Held-out tasks", "External benchmarks"],
        ...[base, rl].map((s, i) => [s[0], s.at(-1), other[i].at(-1)]),
      ],
      held: [held, base.slice(1, -1), rl.slice(1, -1)],
      external: [
        [
          "MathVista",
          "MathVision",
          "MathVerse",
          "LogicVista",
          "BLINK",
          "MMT",
          "MMVP",
          "VStarBench",
        ],
        ...other,
      ],
    };
    const [names, before, after] = settings[el("split").value];
    const head = node("div", "", "gain heading");
    for (const text of ["Setting", "Before", "After", "Change (pp)", "Δ"])
      head.append(node("span", text));
    el("gains").replaceChildren(
      head,
      ...names.map((label, i) => {
        const d = after[i] - before[i];
        const row = node("div", "", "gain");
        const bar = node("div", "", "bar");
        const fill = node("span", "", d < 0 ? "negative" : "positive");
        fill.style.width = Math.abs(d) * 2.5 + "%";
        bar.append(fill);
        row.append(
          node("strong", label),
          node("span", fmt(before[i])),
          node("span", fmt(after[i])),
          bar,
          node("b", delta(d)),
        );
        return row;
      }),
    );
  }
  el("trainModel").onchange = el("split").onchange = render;
  render();
}
for (const button of document.querySelectorAll(".picture")) {
  button.onclick = () => {
    const image = button.querySelector("img"),
      dialog = el("zoom");
    const large = dialog.querySelector("img");
    large.src = image.src;
    large.alt = image.alt;
    dialog.showModal();
  };
}
el("zoom").onclick = (event) => {
  if (event.target === el("zoom")) el("zoom").close();
};
el("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(el("bib").textContent);
    el("copy").textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren(el("bib"));
    el("copy").textContent = "Selected for copying";
  }
};
async function read(path) {
  const r = await fetch("assets/" + path + ".json");
  if (!r.ok) throw new Error(path + " " + r.status);
  return r.json();
}
async function start() {
  const hash = location.hash;
  if (hash === "#BibTeX") el("BibTeX").open = true;
  const [study, { examples }] = await Promise.all([
    read("study"),
    read("demo/examples"),
  ]);
  const categories = [
    ["", "All categories"],
    ...new Set(study.tasks.map((t) => t.group)),
  ];
  for (const id of ["family", "group"]) options(id, categories);
  const selectExample = examplesPanel(study.tasks, examples);
  challenge(study.tasks, examples, selectExample);
  benchmark(study.tasks);
  training(study);
  if (hash && location.hash === hash) el(hash.slice(1))?.scrollIntoView();
}
start().catch((error) => {
  console.error(error);
  el("status").hidden = false;
  el("status").textContent =
    "The interactive figures could not load. Refresh the page or open the paper above.";
});
