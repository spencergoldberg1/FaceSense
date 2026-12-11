"use strict";

/* ====================================================================
   FaceSense web app. Plain JavaScript, no external libraries.
   Text from files, folders or the server is only ever put on the page
   with textContent, never as HTML.
   ==================================================================== */

// ---------- small DOM helpers ----------
const SVG_NS = "http://www.w3.org/2000/svg";

function append(node, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

function h(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "style") node.style.cssText = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  return append(node, kids);
}

function svg(tag, attrs, ...kids) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
  return append(node, kids);
}

const ICONS = {
  overview: [["rect", {x: 3, y: 3, width: 7, height: 7, rx: 1.5}], ["rect", {x: 14, y: 3, width: 7, height: 7, rx: 1.5}],
    ["rect", {x: 3, y: 14, width: 7, height: 7, rx: 1.5}], ["rect", {x: 14, y: 14, width: 7, height: 7, rx: 1.5}]],
  datasets: [["ellipse", {cx: 12, cy: 5, rx: 8, ry: 3}], ["path", {d: "M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"}],
    ["path", {d: "M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"}]],
  train: [["path", {d: "M6 4l14 8-14 8z"}]],
  architecture: [["path", {d: "M12 2l9 5-9 5-9-5z"}], ["path", {d: "M3 12l9 5 9-5"}], ["path", {d: "M3 17l9 5 9-5"}]],
  results: [["path", {d: "M5 20V11"}], ["path", {d: "M11 20V4"}], ["path", {d: "M17 20v-6"}], ["path", {d: "M3 20h18"}]],
  playground: [["path", {d: "M1.5 12S5.5 4.5 12 4.5 22.5 12 22.5 12 18.5 19.5 12 19.5 1.5 12 1.5 12z"}], ["circle", {cx: 12, cy: 12, r: 3}]],
  check: [["path", {d: "M5 12.5l4.5 4.5L19 7.5"}]],
  cpu: [["rect", {x: 6, y: 6, width: 12, height: 12, rx: 2}], ["path", {d: "M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"}]],
};

function icon(name, size = 18) {
  return svg("svg", {viewBox: "0 0 24 24", width: size, height: size, fill: "none", stroke: "currentColor",
    "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true"},
    ...ICONS[name].map(([tag, attrs]) => svg(tag, attrs)));
}

// ---------- formatting ----------
const pct = (x, digits = 1) => (x * 100).toFixed(digits) + "%";
const num = n => Number(n).toLocaleString();
const compact = n => n >= 1e6 ? (n / 1e6).toFixed(1) + " M" : n >= 1e3 ? (n / 1e3).toFixed(1) + " k" : String(n);
const sum = values => values.reduce((a, b) => a + b, 0);
const when = seconds => seconds ? new Date(seconds * 1000).toLocaleString([], {dateStyle: "medium", timeStyle: "short"}) : "";
const CLASS_COLORS = {happy: "#f5a524", sad: "#3b82f6", angry: "#ef4444", fearful: "#8b5cf6",
  surprised: "#ec4899", neutral: "#64748b", disgusted: "#16a34a"};
const FALLBACK = ["#0ea5e9", "#f97316", "#14b8a6", "#a855f7", "#84cc16", "#e11d48"];
const classColor = (name, index = 0) => CLASS_COLORS[name] || FALLBACK[index % FALLBACK.length];

// ---------- network ----------
async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "the request failed (" + response.status + ")";
    throw new Error(detail);
  }
  return body;
}
const post = (path, data) => api(path, data instanceof FormData ? {method: "POST", body: data}
  : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data || {})});

function toast(message, kind) {
  const node = h("div", {class: "toast " + (kind || ""), role: "status", text: message});
  $("toasts").append(node);
  setTimeout(() => node.remove(), kind === "error" ? 7000 : 3800);
}
const $ = id => document.getElementById(id);

/** Run an async action behind a button: disables it, shows a spinner, reports errors. */
async function busy(button, work) {
  const label = button.textContent;
  button.disabled = true;
  button.replaceChildren(h("span", {class: "spinner"}), " ", label);
  try { await work(); }
  catch (error) { toast(error.message, "error"); }
  finally { button.disabled = false; button.textContent = label; }
}

// ---------- shared state ----------
const state = {
  system: null,
  datasets: {raw: [], processed: []},
  runs: [],
  archCache: {},
  samples: {},
  sel: JSON.parse(localStorage.getItem("facesense.sel") || "{}"),
};
const saveSel = () => localStorage.setItem("facesense.sel", JSON.stringify(state.sel));

const processedNames = () => state.datasets.processed.map(d => d.name);
const runByName = name => state.runs.find(r => r.name === name);
const runningRun = () => state.runs.find(r => r.status === "running");
const trainedRuns = () => state.runs.filter(r => r.has_model);

function repairSelection() {
  const ready = processedNames();
  if (!ready.includes(state.sel.dataset)) state.sel.dataset = ready[0] || state.datasets.raw[0]?.name || null;
  if (!(state.system?.models || ["alexnet"]).includes(state.sel.arch)) state.sel.arch = "alexnet";
  if (!trainedRuns().some(r => r.name === state.sel.run)) state.sel.run = trainedRuns()[0]?.name || null;
  saveSel();
}

function deviceName(system) {
  if (!system) return "Checking…";
  if (system.device === "cuda") return system.gpus[0] ? system.gpus[0].name : "NVIDIA GPU";
  if (system.device === "mps") return "Apple GPU (Metal)";
  return "CPU";
}

function datasetInfo(name) {
  const raw = state.datasets.raw.find(d => d.name === name);
  const processed = state.datasets.processed.find(d => d.name === name);
  if (!raw && !processed) return null;
  const splits = processed ? processed.splits : {};
  const classes = raw ? raw.classes : sumSplits(splits);
  const splitTotals = Object.fromEntries(Object.entries(splits).map(([k, v]) => [k, sum(Object.values(v))]));
  return {name, raw, processed, classes, splits, splitTotals, total: sum(Object.values(classes))};
}
function sumSplits(splits) {
  const out = {};
  for (const counts of Object.values(splits)) for (const [k, v] of Object.entries(counts)) out[k] = (out[k] || 0) + v;
  return out;
}

async function loadDatasets() {
  state.datasets = await api("/api/datasets");
  repairSelection();
}
async function loadRuns() {
  state.runs = await api("/api/runs");
  repairSelection();
}
async function loadArch(arch, classes) {
  const key = arch + ":" + classes;
  if (!state.archCache[key]) state.archCache[key] = await api("/api/architectures/" + arch + "?classes=" + classes);
  return state.archCache[key];
}

// ---------- reusable pieces ----------
function card(title, body, options = {}) {
  return h("section", {class: "card"},
    (title || options.actions) && h("div", {class: "card-head"},
      h("div", {}, title && h("h2", {text: title}), options.sub && h("p", {text: options.sub})),
      options.actions),
    h("div", {class: "card-body"}, body));
}
function stat(label, value, sub, iconName) {
  return h("div", {class: "card stat"},
    h("div", {class: "label"}, iconName && icon(iconName, 15), label),
    h("div", {class: "value"}, value),
    sub && h("div", {class: "sub"}, sub));
}
function chip(text, kind, pulse) {
  return h("span", {class: "chip " + (kind || "") + (pulse ? " pulse" : "")}, pulse && h("span", {class: "pip"}), text);
}
function statusChip(status) {
  const kinds = {running: ["info", true], finished: ["ok"], stopped: [""], failed: ["danger"]};
  const [kind, pulse] = kinds[status] || [""];
  return chip(status, kind, pulse);
}
function empty(title, text, action) {
  return h("div", {class: "empty"}, h("strong", {text: title}), h("p", {text}), action);
}
function link(text, route, kind) {
  return h("a", {class: "btn " + (kind || ""), href: "#/" + route, text});
}

function lastEpoch(run) { return run.epochs[run.epochs.length - 1]; }
function bestEpoch(run) {
  return run.epochs.reduce((best, e) => (!best || e.val_macro_f1 > best.val_macro_f1) ? e : best, null);
}

/** Line chart drawn as SVG. series: [{name, color, values}] */
function lineChart(series, {max, fmt = v => v.toFixed(2), height = 210} = {}) {
  const W = 640, H = height, m = {l: 46, r: 14, t: 12, b: 26};
  const count = Math.max(...series.map(s => s.values.length), 1);
  const top = max || Math.max(...series.flatMap(s => s.values), 0.001) * 1.1;
  const x = i => m.l + (count === 1 ? (W - m.l - m.r) / 2 : i * (W - m.l - m.r) / (count - 1));
  const y = v => m.t + (H - m.t - m.b) * (1 - v / top);
  const kids = [];
  for (let t = 0; t <= 4; t++) {
    const v = top * t / 4;
    kids.push(svg("line", {class: "grid-line", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v)}),
      svg("text", {x: m.l - 7, y: y(v) + 4, "text-anchor": "end"}, fmt(v)));
  }
  const every = Math.ceil(count / 8);
  for (let i = 0; i < count; i += every) kids.push(svg("text", {x: x(i), y: H - 7, "text-anchor": "middle"}, String(i + 1)));
  for (const s of series) {
    if (!s.values.length) continue;
    const points = s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ");
    kids.push(svg("polyline", {points, fill: "none", stroke: s.color, "stroke-width": 2.4, "stroke-linejoin": "round"}));
    s.values.forEach((v, i) => kids.push(svg("circle", {cx: x(i), cy: y(v), r: 3.2, fill: s.color},
      svg("title", {}, `${s.name}, epoch ${i + 1}: ${fmt(v)}`))));
  }
  return h("div", {},
    h("div", {class: "legend"}, ...series.map(s => h("span", {}, h("i", {style: "background:" + s.color}), s.name))),
    svg("svg", {class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": series.map(s => s.name).join(", ") + " by epoch"}, ...kids));
}

function curves(run) {
  const e = run.epochs;
  if (!e.length) return empty("No epochs yet", "Charts appear when the first epoch finishes.");
  return h("div", {class: "grid cols-2"},
    h("div", {}, h("h3", {class: "small muted", text: "Training loss (lower is better)"}),
      lineChart([{name: "Training loss", color: "#ef4444", values: e.map(x => x.train_loss)}])),
    h("div", {}, h("h3", {class: "small muted", text: "Validation score (higher is better)"}),
      lineChart([{name: "Accuracy", color: "#3b82f6", values: e.map(x => x.val_accuracy)},
        {name: "Macro-F1", color: "#1f8f4e", values: e.map(x => x.val_macro_f1)}], {max: 1, fmt: v => pct(v, 0)})));
}

function classBars(counts, total) {
  const names = Object.keys(counts);
  const top = Math.max(...Object.values(counts), 1);
  return h("div", {class: "bars"}, ...names.map((name, i) => h("div", {class: "bar-row"},
    h("span", {}, h("i", {class: "swatch", style: "background:" + classColor(name, i)}), " ", name),
    h("div", {class: "track"}, h("div", {class: "fill", style: `width:${counts[name] / top * 100}%;background:${classColor(name, i)}`})),
    h("span", {class: "n", title: pct(counts[name] / total) + " of images"}, num(counts[name])))));
}

function dropzone(onFile, accept, hint) {
  const input = h("input", {type: "file", accept, hidden: true, onchange: () => input.files[0] && onFile(input.files[0])});
  const zone = h("label", {class: "dropzone",
    ondragover: e => { e.preventDefault(); zone.classList.add("over"); },
    ondragleave: () => zone.classList.remove("over"),
    ondrop: e => { e.preventDefault(); zone.classList.remove("over"); if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); }},
    h("strong", {text: "Drop a file here, or click to choose"}), h("span", {class: "small", text: hint}), input);
  return zone;
}

/* ====================================================================
   Pages. Each returns {node, update}; update() runs when data changes.
   ==================================================================== */

// ---------- Overview ----------
function OverviewPage() {
  const node = h("div", {class: "stack"});
  function render() {
    const s = state.system;
    const trained = trainedRuns();
    const live = runningRun();
    const reports = state.runs.filter(r => r.report);
    const bestF1 = Math.max(0, ...state.runs.map(r => bestEpoch(r)?.val_macro_f1 || 0));

    const steps = [
      {title: "Add data", text: "Import one folder of images per emotion.", done: state.datasets.raw.length > 0, route: "datasets", cta: "Add data"},
      {title: "Prepare splits", text: "Create separate training, validation and test sets.", done: state.datasets.processed.length > 0, route: "datasets", cta: "Prepare"},
      {title: "Train a model", text: "Fine-tune AlexNet on the training split.", done: trained.length > 0, route: "train", cta: "Train"},
      {title: "Evaluate", text: "Score the model on images it has never seen.", done: reports.length > 0, route: "results", cta: "Evaluate"},
      {title: "Explore", text: "Try photos and look inside the network.", done: false, route: "playground", cta: "Open playground"},
    ];
    const next = steps.findIndex(x => !x.done);

    const recent = state.runs.slice(0, 5);
    node.replaceChildren(
      h("div", {class: "grid cols-4"},
        stat("Compute", deviceName(s), s ? s.reason : "", "cpu"),
        stat("Datasets", `${state.datasets.processed.length} ready`, `${state.datasets.raw.length} imported`, "datasets"),
        stat("Trained models", String(trained.length), bestF1 ? "best validation F1 " + bestF1.toFixed(2) : "none yet", "architecture"),
        stat("Training", live ? "Running" : "Idle",
          live && live.progress ? `Epoch ${live.progress.epoch} of ${live.progress.epochs} · ${live.model}` : "Nothing in progress", "train")),
      h("div", {class: "grid split"},
        card("Getting started", h("div", {class: "steps"}, ...steps.map((x, i) => h("div", {class: "step"},
          h("span", {class: "num " + (x.done ? "done" : "")}, x.done ? icon("check", 14) : String(i + 1)),
          h("div", {class: "body"}, h("strong", {text: x.title}), h("span", {text: x.text})),
          i === next ? link(x.cta, x.route, "primary") : (x.done ? chip("Done", "ok") : link(x.cta, x.route))))),
          {sub: "The path from raw images to a model you can inspect."}),
        card("This machine", h("dl", {class: "kv"},
          h("dt", {text: "Training device"}), h("dd", {text: s ? s.device.toUpperCase() + " · " + deviceName(s) : "…"}),
          h("dt", {text: "Platform"}), h("dd", {text: s ? s.platform : "…"}),
          h("dt", {text: "Running"}), h("dd", {text: s ? (s.in_container ? "In a container" : "Natively (no container)") : "…"}),
          h("dt", {text: "PyTorch"}), h("dd", {text: s ? s.torch : "…"}),
          h("dt", {text: "CUDA build"}), h("dd", {text: s ? (s.cuda_build || "none") : "…"}),
          h("dt", {text: "CPU cores"}), h("dd", {text: s ? String(s.cpu_count) : "…"}),
          h("dt", {text: "GPUs"}), h("dd", {text: s ? (s.gpus.length ? s.gpus.map(g => `${g.name} (${g.memory_gb} GB)`).join(", ") : "none detected") : "…"})),
          {sub: "Detected automatically when the app started."})),
      card("Recent training runs", recent.length
        ? h("div", {class: "scroll-x"}, h("table", {class: "data clickable"},
            h("thead", {}, h("tr", {}, ...["Run", "Model", "Dataset", "Device", "Status", "Best val F1"].map((t, i) => h("th", {class: i === 5 ? "r" : "", text: t})))),
            h("tbody", {}, ...recent.map(r => h("tr", {onclick: () => { state.sel.run = r.name; saveSel(); location.hash = "#/results"; }},
              h("td", {class: "mono", text: r.name}), h("td", {text: r.model}), h("td", {text: r.dataset || ""}),
              h("td", {text: r.device || "—"}), h("td", {}, statusChip(r.status)),
              h("td", {class: "r", text: bestEpoch(r) ? bestEpoch(r).val_macro_f1.toFixed(3) : "—"}))))))
        : empty("No training runs yet", "Train your first model to see it here.", link("Go to Train", "train", "primary"))));
  }
  render();
  return {node, update: render};
}

// ---------- Datasets ----------
function DatasetsPage() {
  const node = h("div", {class: "grid split-left"});
  let uploadName = "";

  function datasetNames() {
    return [...new Set([...state.datasets.raw.map(d => d.name), ...processedNames()])].sort();
  }

  function sidebar() {
    const names = datasetNames();
    const nameInput = h("input", {type: "text", placeholder: "dataset name, e.g. fer2013", value: uploadName,
      oninput: e => { uploadName = e.target.value; }});
    const zone = dropzone(async file => {
      try {
        zone.classList.add("over");
        const form = new FormData();
        form.append("name", uploadName.trim());
        form.append("file", file);
        const result = await post("/api/datasets/upload", form);
        toast("Imported " + num(sum(Object.values(result.classes))) + " images in " + Object.keys(result.classes).length + " classes");
        state.sel.dataset = uploadName.trim(); saveSel(); uploadName = "";
        await loadDatasets(); render();
      } catch (error) { toast(error.message, "error"); }
      zone.classList.remove("over");
    }, ".zip", "A zip with one folder of images per class");
    return h("div", {class: "stack"},
      card("Datasets", names.length ? h("div", {class: "list"}, ...names.map(name => {
        const info = datasetInfo(name);
        return h("button", {class: "item" + (name === state.sel.dataset ? " selected" : ""),
          onclick: () => { state.sel.dataset = name; saveSel(); render(); }},
          h("div", {class: "t"}, h("span", {text: name}), info.processed ? chip("Ready", "ok") : chip("Needs splits", "warn")),
          h("div", {class: "s", text: `${num(info.total)} images · ${Object.keys(info.classes).length} classes`}));
      })) : empty("No datasets yet", "Import a zip, or copy class folders into data/raw/<name>/.")),
      card("Import images", h("div", {class: "stack"},
        h("label", {class: "field"}, h("span", {text: "Dataset name"}), nameInput, h("small", {text: "Letters, numbers, - and _"})),
        zone,
        h("p", {class: "small muted"}, "Or copy folders to ", h("code", {text: "data/raw/<name>/<emotion>/"}), ". Images never leave this computer."))));
  }

  function detail() {
    const info = datasetInfo(state.sel.dataset);
    if (!info) return empty("Select or import a dataset", "Your images and splits will be summarised here.");
    const counts = Object.values(info.classes);
    const small = Math.min(...counts), large = Math.max(...counts);
    const smallest = Object.keys(info.classes).find(k => info.classes[k] === small);
    const prepare = h("button", {class: "btn primary", text: "Prepare splits", onclick: e => busy(e.currentTarget, async () => {
      const result = await post("/api/datasets/prepare", {name: info.name});
      toast("Prepared: " + Object.entries(result).map(([k, v]) => `${num(sum(Object.values(v)))} ${k}`).join(", "));
      await loadDatasets(); render();
    })});

    const parts = [
      h("div", {class: "row spread"},
        h("div", {}, h("h2", {text: info.name}), h("p", {class: "muted", text: `${num(info.total)} images in ${counts.length} classes`})),
        info.processed ? chip("Ready to train", "ok") : prepare),
      h("div", {class: "grid cols-3"},
        stat("Classes", String(counts.length), Object.keys(info.classes).join(", ")),
        stat("Training / validation / test", info.processed
          ? Object.values(info.splitTotals).map(num).join(" / ") : "Not split yet",
          info.processed ? "images in each split" : "Prepare to create the splits"),
        stat("Class balance", (large / small).toFixed(1) + "× spread", `${smallest} has the fewest (${num(small)})`)),
    ];
    if (large / small > 3) parts.push(h("div", {class: "notice warn"},
      "Classes are uneven, so overall accuracy can hide poor results on rare emotions. Training weights rare classes more, and macro-F1 is reported alongside accuracy."));
    parts.push(card("Images per class", classBars(info.classes, info.total), {sub: "Counts before splitting."}));
    if (info.processed) {
      const classes = Object.keys(info.classes);
      parts.push(card("Splits", h("div", {class: "scroll-x"}, h("table", {class: "data"},
        h("thead", {}, h("tr", {}, h("th", {text: "Class"}), ...Object.keys(info.splits).map(k => h("th", {class: "r", text: k})))),
        h("tbody", {}, ...classes.map(c => h("tr", {}, h("td", {text: c}), ...Object.values(info.splits).map(sp => h("td", {class: "r", text: num(sp[c] || 0)})))),
          h("tr", {}, h("td", {}, h("strong", {text: "Total"})), ...Object.values(info.splitTotals).map(t => h("td", {class: "r"}, h("strong", {text: num(t)})))))))
        , {sub: "Stratified by class with a fixed seed. Duplicate images are kept once."}));
    }
    const gallery = h("div", {class: "gallery"}, h("span", {class: "muted", text: "Loading examples…"}));
    parts.push(card("Examples", gallery, {sub: "Evenly spaced images from each class. Shown only on this computer."}));
    loadSamples(info.name, gallery);
    return h("div", {class: "stack"}, ...parts);
  }

  async function loadSamples(name, gallery) {
    try {
      if (!state.samples[name]) state.samples[name] = await api("/api/datasets/" + encodeURIComponent(name) + "/samples");
      if (state.sel.dataset !== name) return;
      gallery.replaceChildren(...Object.entries(state.samples[name].samples).map(([cls, urls], i) => h("div", {},
        h("h4", {}, h("i", {class: "swatch", style: "background:" + classColor(cls, i)}), cls),
        h("div", {class: "thumbs"}, ...urls.map(u => h("img", {src: u, alt: cls + " example", loading: "lazy"}))))));
    } catch (error) { gallery.replaceChildren(h("span", {class: "muted", text: error.message})); }
  }

  function render() { node.replaceChildren(sidebar(), detail()); }
  render();
  return {node, update: () => { if (!node.contains(document.activeElement) || document.activeElement === document.body) render(); }};
}

// ---------- Train ----------
const form = {epochs: 15, batch: 64, size: 224, lr: "", pretrained: true};

function TrainPage() {
  const node = h("div", {class: "grid split"});
  const live = h("div", {class: "stack"});
  let summaryBox, startButton, archInfo = {};

  function trainCount() { return datasetInfo(state.sel.dataset)?.splitTotals?.train || 0; }

  async function updateSummary() {
    const info = datasetInfo(state.sel.dataset);
    const ready = info && info.processed;
    const running = runningRun();
    const classes = info ? Object.keys(info.classes).length : 7;
    let arch = archInfo[state.sel.arch];
    try { arch = archInfo[state.sel.arch] = await loadArch(state.sel.arch, classes); } catch (error) { /* shown elsewhere */ }
    const batches = trainCount() ? Math.ceil(trainCount() / form.batch) : null;
    summaryBox.replaceChildren(h("dl", {class: "kv"},
      h("dt", {text: "Dataset"}), h("dd", {text: ready ? `${info.name} (${num(info.splitTotals.train)} training images)` : (info ? info.name + " — needs splits" : "none selected")}),
      h("dt", {text: "Model"}), h("dd", {text: arch ? `${arch.title} · ${compact(arch.params)} parameters` : state.sel.arch}),
      h("dt", {text: "Starts from"}), h("dd", {text: form.pretrained ? "ImageNet weights (transfer learning)" : "random weights"}),
      h("dt", {text: "Device"}), h("dd", {text: state.system ? deviceName(state.system) : "…"}),
      h("dt", {text: "Epochs"}), h("dd", {text: String(form.epochs)}),
      h("dt", {text: "Batch size"}), h("dd", {text: String(form.batch) + (batches ? ` (${batches} batches per epoch)` : "")}),
      h("dt", {text: "Image size"}), h("dd", {text: `${form.size} × ${form.size}`}),
      h("dt", {text: "Learning rate"}), h("dd", {text: form.lr ? String(form.lr) : "automatic"})));
    const reason = running ? "A run is already in progress." : !info ? "Select a dataset first." : !ready ? "Prepare the dataset's splits first." : "";
    startButton.disabled = Boolean(reason);
    startButton.title = reason;
    notice.textContent = reason;
    notice.hidden = !reason;
  }
  const notice = h("p", {class: "small muted", hidden: true});

  function choice(name, group, selected, onSelect, ...body) {
    const input = h("input", {type: "radio", name: group, checked: selected, onchange: onSelect});
    return h("label", {class: "choice" + (selected ? " selected" : "")}, input, h("div", {}, ...body));
  }

  function buildForm() {
    const ready = state.datasets.processed;
    const archNames = state.system?.models || ["alexnet", "resnet18", "resnet50"];
    const field = (label, hint, input) => h("label", {class: "field"}, h("span", {text: label}), input, hint && h("small", {text: hint}));
    const number = (key, min, max, step) => h("input", {type: "number", value: form[key], min, max, step: step || 1,
      oninput: e => { form[key] = e.target.value === "" ? "" : Number(e.target.value); updateSummary(); }});

    const datasetStep = card(null, h("div", {},
      h("div", {class: "step-title"}, h("span", {class: "num"}, "1"), "Choose a dataset"),
      ready.length ? h("div", {class: "choices"}, ...ready.map(d => {
        const info = datasetInfo(d.name);
        return choice(d.name, "dataset", d.name === state.sel.dataset, () => { state.sel.dataset = d.name; saveSel(); rebuild(); },
          h("strong", {text: d.name}), h("p", {text: `${num(info.total)} images · ${Object.keys(info.classes).length} classes`}),
          h("div", {class: "meta"}, ...Object.entries(info.splitTotals).map(([k, v]) => chip(`${k} ${num(v)}`))));
      })) : empty("No prepared dataset", "Import data and prepare its splits first.", link("Open Datasets", "datasets", "primary"))));

    const archStep = card(null, h("div", {},
      h("div", {class: "step-title"}, h("span", {class: "num"}, "2"), "Choose a model"),
      h("div", {class: "choices"}, ...archNames.map(a => {
        const meta = {alexnet: ["AlexNet", "2012", "Research framework. Five convolution layers you can inspect one by one."],
          resnet18: ["ResNet-18", "2015", "Modern comparison with shortcut connections."], resnet50: ["ResNet-50", "2015", "Deeper and heavier. Best on a GPU."]}[a] || [a, "", ""];
        return choice(a, "arch", a === state.sel.arch, () => { state.sel.arch = a; saveSel(); rebuild(); },
          h("strong", {text: meta[0]}), h("p", {text: meta[2]}),
          h("div", {class: "meta"}, chip(meta[1]), a === "alexnet" ? chip("Inspector supported", "ok") : null));
      })),
      h("p", {class: "small"}, h("a", {href: "#/architecture"}, "See the layer-by-layer architecture"))));

    const settingsStep = card(null, h("div", {},
      h("div", {class: "step-title"}, h("span", {class: "num"}, "3"), "Settings"),
      h("div", {class: "grid cols-2"},
        field("Epochs", "Passes over the training images", number("epochs", 1, 500)),
        field("Batch size", "Images per step. Lower it if memory runs out", number("batch", 2, 1024)),
        field("Image size", "Pixels per side (224 is what AlexNet expects)", number("size", 64, 448, 16)),
        field("Learning rate", "Leave empty for the recommended value", h("input", {type: "number", step: "any", min: 0, placeholder: "automatic", value: form.lr,
          oninput: e => { form.lr = e.target.value === "" ? "" : Number(e.target.value); updateSummary(); }}))),
      h("label", {class: "switch", style: "margin-top:14px"},
        h("input", {type: "checkbox", checked: form.pretrained, onchange: e => { form.pretrained = e.target.checked; updateSummary(); }}),
        h("span", {}, h("strong", {text: "Start from ImageNet weights"}), h("br"),
          h("span", {class: "small muted", text: "Transfer learning: reuse what the network learned from 1.2M photos. Downloads the weights the first time."})))));

    summaryBox = h("div");
    startButton = h("button", {class: "btn primary wide", text: "Start training", onclick: e => busy(e.currentTarget, async () => {
      const body = {dataset: state.sel.dataset, model: state.sel.arch, epochs: Number(form.epochs), batch_size: Number(form.batch),
        image_size: Number(form.size), pretrained: form.pretrained};
      if (form.lr) body.lr = Number(form.lr);
      const result = await post("/api/runs", body);
      toast("Training started: " + result.name);
      await loadRuns(); renderLive(); updateSummary();
    })});
    const summary = h("div", {class: "stack", style: "position:sticky;top:18px"},
      card("Run summary", h("div", {class: "stack"}, summaryBox, startButton, notice)));
    return [h("div", {class: "stack"}, datasetStep, archStep, settingsStep), summary];
  }

  function rebuild() { node.replaceChildren(...buildForm()); node.parentNode && void 0; updateSummary(); mountLive(); }
  function mountLive() { node.children[0].append(live); renderLive(); }

  let logOpen = false, logBox;
  async function renderLive() {
    const run = runningRun() || state.runs[0];
    if (!run) { live.replaceChildren(); return; }
    const p = run.progress, total = p ? p.epochs * p.steps : 0;
    const done = p && run.status === "running" ? (p.epoch - 1) * p.steps + p.step : 0;
    const last = lastEpoch(run);
    logBox = h("pre", {class: "log", text: "Loading log…"});
    live.replaceChildren(card(run.status === "running" ? "Training in progress" : "Latest run",
      h("div", {class: "stack"},
        h("div", {class: "row spread"},
          h("div", {class: "row"}, h("strong", {class: "mono", text: run.name}), statusChip(run.status), run.device && chip(run.device.toUpperCase())),
          run.status === "running" ? h("button", {class: "btn danger small", text: "Stop", onclick: e => busy(e.currentTarget, async () => {
            await post("/api/runs/" + run.name + "/stop"); await loadRuns(); renderLive(); updateSummary();
          })}) : link("Open results", "results", "small")),
        run.status === "running" && h("div", {}, h("div", {class: "progress"}, h("div", {style: `width:${total ? done / total * 100 : 0}%`})),
          h("p", {class: "small muted", style: "margin-top:6px", text: p ? `Epoch ${p.epoch} of ${p.epochs} · batch ${p.step} of ${p.steps}` : "Preparing the model…"})),
        last && h("div", {class: "grid cols-3"},
          stat("Training loss", last.train_loss.toFixed(3), `after epoch ${last.epoch}`),
          stat("Validation accuracy", pct(last.val_accuracy), "images not used for training"),
          stat("Validation macro-F1", last.val_macro_f1.toFixed(3), "average across classes")),
        curves(run),
        run.status === "failed" && h("div", {class: "notice danger"}, "This run stopped before finishing. Open the log below for the reason."),
        h("details", {open: logOpen || run.status === "failed", ontoggle: e => { logOpen = e.target.open; if (logOpen) fetchLog(run.name); }},
          h("summary", {text: "Training log"}), logBox))));
    if (logOpen || run.status === "failed") fetchLog(run.name);
  }
  async function fetchLog(name) {
    try { const r = await api("/api/runs/" + name + "/log"); if (logBox) logBox.textContent = r.log.replace(/\r/g, "\n").split("\n").filter(Boolean).slice(-40).join("\n"); }
    catch (error) { if (logBox) logBox.textContent = error.message; }
  }

  rebuild();
  return {node, update: which => {
    if (which === "datasets") rebuild(); else { renderLive(); updateSummary(); }
  }};
}

// ---------- Architecture ----------
function ArchitecturePage() {
  const node = h("div", {class: "stack"});
  async function render() {
    const classes = Object.keys(datasetInfo(state.sel.dataset)?.classes || {}).length || 7;
    const names = state.system?.models || ["alexnet", "resnet18", "resnet50"];
    node.replaceChildren(h("div", {class: "pills"}, ...names.map(a => h("button", {class: "pill" + (a === state.sel.arch ? " on" : ""), text: a,
      onclick: () => { state.sel.arch = a; saveSel(); render(); }}))), h("span", {class: "muted", text: "Loading…"}));
    let arch;
    try { arch = await loadArch(state.sel.arch, classes); } catch (error) { node.append(h("div", {class: "notice danger", text: error.message})); return; }
    const maxParams = Math.max(...arch.layers.map(l => l.params), 1);
    const shown = arch.layers.filter(l => ["conv", "pool", "linear", "block"].includes(l.kind));
    const size = l => l.output.length === 3 ? l.output[0] * Math.sqrt(l.output[1] * l.output[2]) : l.output[0];
    const biggest = Math.max(...shown.map(size));
    const strip = h("div", {class: "arch-strip"},
      h("div", {class: "arch-block"}, h("div", {class: "box", style: "height:90px;background:#cbd5e1"}), h("b", {text: "input"}), arch.input.join("×")),
      ...shown.map(l => h("div", {class: "arch-block", title: `${l.name}: ${l.detail}`},
        h("div", {class: "box k-" + l.kind, style: `height:${Math.max(14, 130 * Math.sqrt(size(l) / biggest))}px`}),
        h("b", {text: l.name.replace("features.", "f.").replace("classifier.", "c.")}), l.output.join("×"))));
    const legend = h("div", {class: "legend"}, ...[["conv", "Convolution"], ["pool", "Pooling"], ["linear", "Fully connected"], ["block", "Residual stage"]]
      .map(([k, t]) => h("span", {}, h("i", {class: "k-" + k}), t)));

    node.replaceChildren(
      h("div", {class: "pills"}, ...names.map(a => h("button", {class: "pill" + (a === state.sel.arch ? " on" : ""), text: a,
        onclick: () => { state.sel.arch = a; saveSel(); render(); }}))),
      h("div", {class: "grid cols-4"},
        stat("Model", arch.title, `Introduced ${arch.year}`),
        stat("Parameters", compact(arch.params), "learned numbers in the network"),
        stat("Input", arch.input.join(" × "), "channels × height × width"),
        stat("Output", `${arch.classes} scores`, "one per emotion class")),
      h("p", {class: "muted", text: arch.summary}),
      card("How an image flows through the network", h("div", {}, legend, strip,
        h("p", {class: "small muted", text: "Box height shows how much data each stage holds. Convolution and pooling condense the image; fully connected layers turn it into scores."})),
        {sub: `Output sizes shown for a ${arch.input[1]}×${arch.input[2]} input.`}),
      card("Layer by layer", h("div", {class: "scroll-x"}, h("table", {class: "data"},
        h("thead", {}, h("tr", {}, ...["Layer", "Type", "What it does", "Output", "Parameters", ""].map((t, i) => h("th", {class: i === 4 ? "r" : "", text: t})))),
        h("tbody", {}, ...arch.layers.map(l => h("tr", {}, h("td", {class: "mono", text: l.name}), h("td", {}, h("span", {class: "chip"}, h("i", {class: "swatch k-" + l.kind}), l.type)),
          h("td", {text: l.detail}), h("td", {class: "mono", text: l.output.join(" × ")}), h("td", {class: "r", text: l.params ? num(l.params) : "—"}),
          h("td", {}, l.params ? h("div", {class: "pbar", title: pct(l.params / arch.params) + " of all parameters"}, h("div", {style: `width:${l.params / maxParams * 100}%`})) : null)))))),
        {sub: "Parameters are what training adjusts."}),
      h("div", {class: "grid cols-2"},
        card("Before the network sees an image", h("ol", {class: "small", style: "margin:0;padding-left:18px;display:grid;gap:6px"},
          h("li", {text: "Convert to grayscale, copied to three channels"}), h("li", {text: "Resize to the network's input size"}),
          h("li", {text: "Normalize with ImageNet averages"}), h("li", {text: "Same steps for training, testing and prediction"}))),
        card("Distortions used only in training", h("ul", {class: "small", style: "margin:0;padding-left:18px;display:grid;gap:6px"},
          h("li", {text: "Random crop to 60–100% of the face"}), h("li", {text: "Mirror, rotate up to 15°, shift, shear"}),
          h("li", {text: "Brightness and contrast changes"}), h("li", {text: "Hide a random patch"})))));
  }
  render();
  return {node, update: () => {}};
}

// ---------- Results ----------
function ResultsPage() {
  const node = h("div", {class: "grid split-left"});

  function runList() {
    const runs = state.runs;
    return card("Runs", runs.length ? h("div", {class: "list"}, ...runs.map(r => {
      const best = bestEpoch(r);
      return h("button", {class: "item" + (r.name === state.sel.run ? " selected" : ""),
        onclick: () => { state.sel.run = r.name; saveSel(); render(); }},
        h("div", {class: "t"}, h("span", {class: "mono small", text: r.name}), statusChip(r.status)),
        h("div", {class: "s", text: `${r.model} · ${r.dataset || ""}` + (best ? ` · F1 ${best.val_macro_f1.toFixed(2)}` : "")}));
    })) : empty("No runs yet", "Train a model to see its results here.", link("Go to Train", "train", "primary")));
  }

  function confusion(report) {
    const names = Object.keys(report.per_class);
    const rows = report.confusion_matrix;
    const cols = names.length + 1;
    const cells = [h("div", {class: "hd"})];
    names.forEach(n => cells.push(h("div", {class: "hd", title: "predicted " + n, text: n.slice(0, 5)})));
    rows.forEach((row, i) => {
      const total = Math.max(sum(row), 1);
      cells.push(h("div", {class: "hd rl", title: "true " + names[i], text: names[i]}));
      row.forEach((v, j) => {
        const share = v / total;
        const bg = i === j ? `rgba(31,143,78,${0.12 + share * 0.8})` : `rgba(196,40,28,${share * 0.85})`;
        cells.push(h("div", {style: `background:${bg};color:${share > .5 ? "#fff" : "inherit"}`,
          title: `${v} of ${total} true “${names[i]}” images were predicted “${names[j]}” (${pct(share, 0)})`, text: String(v)}));
      });
    });
    return h("div", {}, h("div", {class: "cm", style: `grid-template-columns: 90px repeat(${names.length}, minmax(34px, 1fr))`}, ...cells),
      h("p", {class: "small muted", style: "margin-top:8px", text: "Rows are the true emotion, columns are what the model predicted. Green on the diagonal is correct; red is a mistake, darker meaning more common."}));
  }

  function detail() {
    const run = runByName(state.sel.run) || state.runs[0];
    if (!run) return empty("Nothing to show yet", "Train a model first.");
    const s = run.settings || {};
    const best = bestEpoch(run);
    const report = run.report;
    const parts = [
      h("div", {class: "row spread"},
        h("div", {}, h("h2", {class: "mono", text: run.name}), h("p", {class: "muted", text: `${when(run.started)} · ${run.model} on ${run.dataset || "?"}`})),
        h("div", {class: "row"}, statusChip(run.status), run.has_model && link("Try it", "playground", "primary"))),
      h("div", {class: "grid cols-4"},
        stat("Best validation macro-F1", best ? best.val_macro_f1.toFixed(3) : "—", best ? `epoch ${best.epoch} of ${run.epochs.length}` : "no epochs finished"),
        stat("Validation accuracy", best ? pct(best.val_accuracy) : "—", "at the best epoch"),
        stat("Test accuracy", report ? pct(report.accuracy) : "Not run", report ? `balanced ${pct(report.balanced_accuracy)}` : "evaluate to see this"),
        stat("Test macro-F1", report ? report.macro_f1.toFixed(3) : "Not run", report ? "average over all classes" : "")),
      card("Learning curves", curves(run), {sub: "Training loss falling while validation stays flat means the model is memorising."}),
    ];
    const evalButton = h("button", {class: "btn" + (report ? "" : " primary"), text: report ? "Run again" : "Evaluate on test set",
      onclick: e => busy(e.currentTarget, async () => {
        await post("/api/runs/" + run.name + "/evaluate", {dataset: run.dataset});
        await loadRuns(); render();
      })});
    if (run.has_model) {
      parts.push(card("Test-set performance", report ? h("div", {class: "stack"},
        h("div", {class: "grid cols-2"},
          h("div", {class: "scroll-x"}, h("table", {class: "data"},
            h("thead", {}, h("tr", {}, ...["Emotion", "Precision", "Recall", "F1", "Images"].map((t, i) => h("th", {class: i ? "r" : "", text: t})))),
            h("tbody", {}, ...Object.entries(report.per_class).map(([name, m], i) => h("tr", {},
              h("td", {}, h("i", {class: "swatch", style: "background:" + classColor(name, i)}), " ", name),
              h("td", {class: "r", text: m.precision.toFixed(2)}), h("td", {class: "r", text: m.recall.toFixed(2)}),
              h("td", {class: "r", text: m.f1.toFixed(2)}), h("td", {class: "r", text: num(m.support)})))))),
          confusion(report)),
        h("p", {class: "small muted", text: "Precision: of the images called this emotion, how many were right. Recall: of the images that really show it, how many were found."}))
        : empty("Not evaluated yet", "Score this model on the held-out test images, which it never saw during training.", evalButton),
        {actions: report ? evalButton : null, sub: "Computed on images held out from training."}));
    }
    parts.push(card("Settings", h("dl", {class: "kv"},
      ...[["Model", s.arch], ["Dataset", run.dataset], ["Device", s.device], ["Epochs", s.epochs], ["Batch size", s.batch_size],
        ["Image size", s.image_size && `${s.image_size} × ${s.image_size}`], ["Learning rate", s.lr], ["Weight decay", s.weight_decay],
        ["Pretrained", s.pretrained === undefined ? null : (s.pretrained ? "yes (ImageNet)" : "no")], ["Seed", s.seed],
        ["Classes", s.classes && s.classes.join(", ")]].filter(([, v]) => v !== null && v !== undefined && v !== "")
        .flatMap(([k, v]) => [h("dt", {text: k}), h("dd", {text: String(v)})]))));
    return h("div", {class: "stack"}, ...parts);
  }

  function render() { node.replaceChildren(h("div", {class: "stack"}, runList()), detail()); }
  render();
  return {node, update: render};
}

// ---------- Playground ----------
function PlaygroundPage() {
  const node = h("div", {class: "stack"});
  const local = {blob: null, url: null, result: null, camera: null, inspection: null, camClass: null, loading: false};

  function stopCamera() { if (local.camera) { local.camera.getTracks().forEach(t => t.stop()); local.camera = null; } }

  async function analyse(blob) {
    local.blob = blob; local.inspection = null; local.result = null;
    if (local.url) URL.revokeObjectURL(local.url);
    local.url = URL.createObjectURL(blob);
    local.loading = true; render();
    try {
      const form = new FormData();
      form.append("file", blob, "image.jpg");
      local.result = await post("/api/runs/" + state.sel.run + "/predict", form);
    } catch (error) { toast(error.message, "error"); }
    local.loading = false; render();
  }

  async function inspect(cls) {
    local.camClass = cls || null;
    const form = new FormData();
    form.append("file", local.blob, "image.jpg");
    if (cls) form.append("class_name", cls);
    local.inspection = await post("/api/runs/" + state.sel.run + "/inspect", form);
    local.camClass = local.inspection.cam_class;
    render();
  }

  function overlay(result) {
    const canvas = h("canvas");
    const image = new Image();
    image.onload = () => {
      canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(image, 0, 0);
      ctx.lineWidth = Math.max(3, canvas.width / 150); ctx.strokeStyle = "#1f8f4e";
      result.faces.forEach(f => { const [x, y, w, hh] = f.box; ctx.strokeRect(x, y, w, hh); });
    };
    image.src = local.url;
    return canvas;
  }

  function scoreBars(scores) {
    const entries = Object.entries(scores).sort((a, b) => b[1] - a[1]);
    return h("div", {class: "bars"}, ...entries.map(([name, p], i) => h("div", {class: "bar-row"},
      h("span", {style: i === 0 ? "font-weight:650" : ""}, h("i", {class: "swatch", style: "background:" + classColor(name, i)}), " ", name),
      h("div", {class: "track"}, h("div", {class: "fill", style: `width:${p * 100}%;background:${classColor(name, i)}`})),
      h("span", {class: "n", text: pct(p)}))));
  }

  function inspector() {
    const r = local.inspection;
    const tiles = (urls, label) => h("div", {class: "tiles"}, ...urls.map(u => h("img", {src: u, alt: label})));
    return h("div", {class: "stack"},
      card("1. What the network receives", h("div", {class: "stack"},
        h("p", {class: "muted", text: "The network never sees a face, only a 224 × 224 grid of numbers. This is that grid after cropping, grayscale conversion and resizing. Next to it: where the evidence for the chosen emotion came from."}),
        h("div", {class: "pair"},
          h("figure", {}, h("img", {src: r.input, alt: "network input"}), h("figcaption", {text: "Input as the network sees it"})),
          h("figure", {}, h("img", {src: r.cam, alt: "attention heat map"}), h("figcaption", {text: `Where it looked for “${r.cam_class}” (red = most influence)`}))),
        h("div", {}, h("div", {class: "small muted", style: "margin-bottom:6px", text: "Show the heat map for another emotion:"}),
          h("div", {class: "pills"}, ...Object.keys(r.scores).map(c => h("button", {class: "pill" + (c === r.cam_class ? " on" : ""), text: c,
            onclick: e => busy(e.currentTarget, () => inspect(c))})))))),
      card("2. What each layer responds to", h("div", {}, 
        h("p", {class: "muted", text: "Each square is one filter's response across the image; brighter means a stronger match. Early layers pick out edges and textures. Deeper layers are smaller and respond to larger parts such as eyes or a mouth. The strongest filters of each layer are shown."}),
        ...r.layers.map(l => h("div", {class: "layer-row"},
          h("div", {class: "row"}, h("strong", {text: l.name}), chip(`${l.filters} filters`), chip(l.size)), tiles(l.maps, l.name + " filter response"))))),
      card("3. How training distorts this image", h("div", {class: "stack"},
        h("p", {class: "muted", text: "Every time an image is used in training it is randomly cropped, mirrored, tilted, shifted, re-lit and partly hidden, so the model learns from parts of faces rather than memorising whole pictures. Eight random examples:"}),
        tiles(r.distortions, "training distortion"))));
  }

  function render() {
    const runs = trainedRuns();
    if (!runs.length) { node.replaceChildren(card(null, empty("No trained model yet", "Train a model, then come back to try it on photos.", link("Go to Train", "train", "primary")))); return; }
    const model = runByName(state.sel.run) || runs[0];
    const picker = h("select", {onchange: e => { state.sel.run = e.target.value; saveSel(); local.result = null; local.inspection = null; render(); }},
      ...runs.map(r => h("option", {value: r.name, selected: r.name === state.sel.run, text: `${r.name} (${r.model})`})));
    const video = h("video", {autoplay: true, playsInline: true, muted: true, hidden: !local.camera});
    if (local.camera) video.srcObject = local.camera;

    const left = card("Choose an image", h("div", {class: "stack"},
      h("label", {class: "field"}, h("span", {text: "Model"}), picker, h("small", {text: model.model === "alexnet" ? "AlexNet: full inspector available" : "Predictions only; the inspector supports AlexNet"})),
      dropzone(file => analyse(file), "image/*", "A photo with a face (JPG or PNG)"),
      h("div", {class: "row"},
        h("button", {class: "btn", text: local.camera ? "Take photo" : "Use camera", onclick: async e => {
          if (!local.camera) {
            try { local.camera = await navigator.mediaDevices.getUserMedia({video: true}); render(); }
            catch (error) { toast("Camera unavailable: " + error.message, "error"); }
            return;
          }
          const v = node.querySelector("video"), c = h("canvas");
          c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0);
          stopCamera();
          c.toBlob(b => analyse(b), "image/jpeg", 0.92);
        }}), local.camera && h("button", {class: "btn", text: "Cancel", onclick: () => { stopCamera(); render(); }})),
      video,
      h("p", {class: "small muted", text: "Images are processed on this computer and are not stored."})));

    const right = !local.blob ? card("Prediction", empty("Pick an image to begin", "The model will find faces and score each emotion."))
      : card("Prediction", local.loading ? h("div", {class: "empty"}, h("span", {class: "spinner"}), "Analysing…")
        : !local.result ? empty("No result", "Try another image.")
        : !local.result.faces.length ? h("div", {class: "stack"}, overlay({faces: []}), h("div", {class: "notice warn", text: "No face found. Try a clearer, front-facing photo."}))
        : h("div", {class: "stack"}, h("div", {class: "grid cols-2"}, overlay(local.result),
          h("div", {class: "stack"},
            local.result.faces.slice(0, 1).map(f => { const top = Object.entries(f.scores).sort((a, b) => b[1] - a[1])[0];
              return h("div", {}, h("div", {class: "small muted", text: "Most likely emotion"}), h("div", {class: "big-label", text: top[0]}), h("div", {class: "muted", text: pct(top[1]) + " confidence"})); }),
            scoreBars(local.result.faces[0].scores),
            local.result.faces.length > 1 && h("p", {class: "small muted", text: `${local.result.faces.length} faces found; showing the largest.`}))),
          model.model === "alexnet" ? h("button", {class: "btn primary", text: local.inspection ? "Refresh inspector" : "Show what is inside the network",
            onclick: e => busy(e.currentTarget, () => inspect(local.camClass))}) : null));
    node.replaceChildren(...[h("div", {class: "grid split-left"}, left, right), local.inspection ? inspector() : null].filter(Boolean));
  }
  render();
  return {node, update: () => {}, leave: stopCamera};
}

/* ====================================================================
   Shell: navigation, routing and polling
   ==================================================================== */
const ROUTES = {
  overview: {title: "Overview", sub: "Your hardware, data and models at a glance.", icon: "overview", page: OverviewPage},
  datasets: {title: "Datasets", sub: "Import images, create splits and see exactly what the model will learn from.", icon: "datasets", page: DatasetsPage},
  train: {title: "Train", sub: "Choose data and a model, then watch it learn.", icon: "train", page: TrainPage},
  architecture: {title: "Architecture", sub: "Every layer of the network, from pixels to emotion scores.", icon: "architecture", page: ArchitecturePage},
  results: {title: "Results", sub: "How well each model works, measured on images it has never seen.", icon: "results", page: ResultsPage},
  playground: {title: "Playground", sub: "Try a model on your own photos and look inside it.", icon: "playground", page: PlaygroundPage},
};
let current = null, currentName = null;

function renderChrome() {
  const live = runningRun();
  $("nav").replaceChildren(...Object.entries(ROUTES).map(([key, r]) =>
    h("a", {class: "nav-link" + (key === currentName ? " active" : ""), href: "#/" + key, "aria-current": key === currentName ? "page" : null},
      icon(r.icon), r.title, key === "train" && live && h("span", {class: "dot", title: "Training in progress"}))));
  const sel = state.sel;
  const run = runByName(sel.run);
  $("selection").replaceChildren(h("h4", {text: "Current selection"}),
    h("a", {class: "sel-row", href: "#/datasets"}, h("small", {text: "Dataset"}), h("span", {text: sel.dataset || "none"})),
    h("a", {class: "sel-row", href: "#/architecture"}, h("small", {text: "Model"}), h("span", {text: sel.arch || "alexnet"})),
    h("a", {class: "sel-row", href: "#/results"}, h("small", {text: "Trained model"}), h("span", {text: run ? run.name : "none yet"})));
  const s = state.system;
  $("status-pill").replaceChildren(s ? chip(s.device === "cpu" ? "CPU" : s.device.toUpperCase() + " · " + deviceName(s), s.device === "cpu" ? "warn" : "ok") : "");
  $("brand-mark").replaceChildren(icon("cpu", 20));
}

function go() {
  const key = (location.hash.replace(/^#\//, "") || "overview");
  const route = ROUTES[key] || ROUTES.overview;
  currentName = ROUTES[key] ? key : "overview";
  if (current && current.leave) current.leave();
  $("title").textContent = route.title;
  $("subtitle").textContent = route.sub;
  document.title = route.title + " · FaceSense";
  current = route.page();
  $("view").replaceChildren(current.node);
  renderChrome();
  window.scrollTo(0, 0);
}

async function refresh() {
  try {
    const before = JSON.stringify(state.runs.map(r => [r.name, r.status, r.epochs.length, r.progress && r.progress.step, !!r.report]));
    await loadRuns();
    const after = JSON.stringify(state.runs.map(r => [r.name, r.status, r.epochs.length, r.progress && r.progress.step, !!r.report]));
    renderChrome();
    if (before !== after && current) current.update("runs");
  } catch (error) { /* server restarting; try again next time */ }
}

async function start() {
  go.busy = true;
  try {
    [state.system] = await Promise.all([api("/api/system"), loadDatasets(), loadRuns()]);
  } catch (error) { toast("Could not reach the server: " + error.message, "error"); }
  repairSelection();
  go();
  setInterval(() => { if (!document.hidden) refresh(); }, 2000);
}
window.addEventListener("hashchange", go);
start();
