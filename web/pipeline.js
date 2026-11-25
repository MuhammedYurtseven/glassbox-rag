"use strict";

/*
 * The Pipeline page. The overview shows the journey map of the nine RAG stages; clicking a stage
 * opens its own page with the real data of that stage: a list on the left, the selected item on
 * the right. Prepare stages read the index through /api/pipeline/*, Test stages show the last
 * question (asked in the chat or on the Retrieval page), Evaluation runs /api/evaluation.
 *
 * Loaded before app.js; it uses that file's helpers (escapeHtml, requestJson, state, ask, ...)
 * only when its functions run, after both files are loaded.
 */

// Units of the journey SVG: x is stretched to the card width, y is 1:1 with CSS pixels (.pl-journey height)
const PL_VIEW = { width: 1000, height: 260, top: 112, bottom: 184, boxTop: 30, boxBottom: 248 };

const PL_GROUPS = [
  { id: "prepare", name: "Prepare", from: 8, to: 420 },
  { id: "test", name: "Test", from: 432, to: 844 },
  { id: "measure", name: "Measure", from: 856, to: 992 },
];

const PL_STAGES = [
  { id: "document", group: "prepare", name: "Document", x: 60, summary: "The documents the answers come from." },
  { id: "parsing", group: "prepare", name: "Parsing", x: 160, summary: "Extract the text of every page, find its structure and clean it." },
  { id: "chunking", group: "prepare", name: "Chunking", x: 260, summary: "Cut the text into overlapping, sentence-aligned chunks." },
  { id: "embeddings", group: "prepare", name: "Embeddings", x: 360, summary: "Turn every chunk into a vector of numbers." },
  { id: "retrieval", group: "test", name: "Retrieval", x: 484, summary: "Find the chunks whose vectors are closest to the question." },
  { id: "reranking", group: "test", name: "Reranking", x: 584, summary: "Read the question with each candidate and keep the best." },
  { id: "context", group: "test", name: "Context", x: 684, summary: "Put the chosen chunks, the rules and the question into one prompt." },
  { id: "answer", group: "test", name: "Answer", x: 784, summary: "Let the language model answer from that prompt, with citations." },
  { id: "evaluation", group: "measure", name: "Evaluation", x: 924, summary: "Measure how often retrieval finds the right chunk." },
];

const PL_ICONS = {
  document: '<svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h5"/></svg>',
  parsing: '<svg viewBox="0 0 24 24"><path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h5"/><path d="M13 2v6h6v3"/><circle cx="16.5" cy="16.5" r="3"/><path d="M21 21l-2.3-2.3"/></svg>',
  chunking: '<svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
  embeddings: '<svg viewBox="0 0 24 24"><rect x="9" y="2" width="6" height="5" rx="1"/><rect x="3" y="17" width="6" height="5" rx="1"/><rect x="15" y="17" width="6" height="5" rx="1"/><path d="M12 7v5M6 17v-2.5h12V17"/></svg>',
  retrieval: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>',
  reranking: '<svg viewBox="0 0 24 24"><path d="M3 6h11M3 12h8M3 18h5"/><path d="M18 5v14M15 16l3 3 3-3"/></svg>',
  context: '<svg viewBox="0 0 24 24"><path d="M9 6h12M9 12h12M9 18h12"/><path d="M4 6h.01M4 12h.01M4 18h.01"/></svg>',
  answer: '<svg viewBox="0 0 24 24"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/></svg>',
  evaluation: '<svg viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M7 16l3-4 3 2 4-6"/></svg>',
  journey: '<svg viewBox="0 0 24 24"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/><path d="M6 8.5V12a3 3 0 0 0 3 3h6.5"/></svg>',
  prev: '<svg viewBox="0 0 24 24"><path d="M15 6l-6 6 6 6"/></svg>',
  next: '<svg viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>',
  plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
};

// Which stage page a streamed /api/ask event changes
const PL_EVENT_STAGE = {
  embedding: "retrieval",
  candidates: "retrieval",
  reranked: "reranking",
  prompt: "context",
  sources: "answer",
  rag: "answer",
  plain: "answer",
  done: "answer",
};

// Questions offered on the Retrieval page, for documents that ship with the project
const PL_TEST_LECTURE_QUESTIONS = [
  "By how much does LoRA reduce the number of trainable parameters?",
  "QLoRA hangi 4-bit veri tipini tanıttı?",
  "Who won the 2022 FIFA World Cup?",
];

const PL_ELEMENT_KINDS = { heading: "Heading", paragraph: "Paragraph", list: "List item" };
const PL_CASES_KEY = "glassbox.evaluationCases";
// Reading and cleaning a document take milliseconds; showing each finished stage for at least this
// long lets the eye follow the order. A stage is never shown as done before the server reported it.
const PL_STAGE_PACE_MS = 450;

const pl = {
  page: null, // null = the overview with the journey; otherwise the id of the open stage page
  selected: "document", // highlighted on the journey
  source: null, // document shown on the Prepare pages
  pages: new Map(), // source -> /pages response
  chunks: new Map(), // source -> /chunks response
  vectors: new Map(), // chunk position -> /vector response
  inflight: new Set(),
  loadErrors: new Map(), // request key -> message; a failed request is retried only when a page is opened again
  cursor: {}, // list -> selected index ("chunks" is shared by Chunking and Embeddings)
  parsingTab: "sections",
  run: null, // the last question, filled event by event
  evaluation: null,
  evaluating: false,
  evalError: null,
  answerCheck: null, // { running, results: [answer events], done, error }
  cases: loadCases(),
  suggested: null, // built-in test questions for the current library (null = not loaded)
  renderQueued: false,
  indexing: null, // { source, done: Set of Prepare stages, details: stage -> event } while a file is added
  indexQueue: [],
  indexTimer: null,
};

// ------------------------------------------------------------------ small helpers

const plEl = (id) => document.getElementById(id);

function plVisible() {
  const view = plEl("view-pipeline");
  return Boolean(view && !view.hidden);
}

function plDocs() {
  return state.status?.documents ?? [];
}

function stageIndex(id) {
  return PL_STAGES.findIndex((s) => s.id === id);
}

function stageOf(id) {
  return PL_STAGES[stageIndex(id)];
}

function percent(value) {
  return `${Math.round(value * 100)}%`;
}

function encodeSource(source) {
  return encodeURIComponent(source);
}

function formatMs(ms) {
  if (ms < 1) return "< 1 ms";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function bar(fraction) {
  return `<span class="tl-bar"><i style="width:${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%"></i></span>`;
}

function snippet(text, length = 90) {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > length ? `${flat.slice(0, length).trimEnd()}…` : flat;
}

function signed(value, digits = 3) {
  return (value < 0 ? "−" : "") + Math.abs(value).toFixed(digits);
}

function loadCases() {
  try {
    const saved = JSON.parse(localStorage.getItem(PL_CASES_KEY) ?? "[]");
    return Array.isArray(saved)
      ? saved.filter((c) => c && typeof c.question === "string").map((c) => ({
        question: c.question,
        source: typeof c.source === "string" && c.source ? c.source : null, // null: the documents do not cover it
        page: Number.isInteger(c.page) ? c.page : null,
        answer: typeof c.answer === "string" ? c.answer : "",
      }))
      : [];
  } catch {
    return [];
  }
}

function saveCases() {
  try {
    localStorage.setItem(PL_CASES_KEY, JSON.stringify(pl.cases));
  } catch {
    // private window or blocked storage: the cases just are not remembered
  }
}

/** Same normalisation as rag.documents.line_key after basic cleaning, to mark removed lines. */
function lineKey(line) {
  return line.normalize("NFKC").replace(/­/g, "-").replace(/[ \t]+/g, " ").trim().toLowerCase().replace(/\d+/g, "#");
}

function currentSource() {
  const docs = plDocs();
  if (!docs.some((d) => d.source === pl.source)) pl.source = docs[0]?.source ?? null;
  return pl.source;
}

// ------------------------------------------------------------------ stage state

function stageDone(id) {
  const run = pl.run;
  if (pl.indexing && stageOf(id).group === "prepare") return pl.indexing.done.has(id);
  switch (id) {
    case "document":
    case "parsing":
    case "chunking":
    case "embeddings":
      return hasDocuments(); // these run when a document is added
    case "retrieval":
      return Boolean(run?.candidates);
    case "reranking":
      return Boolean(run?.reranked);
    case "context":
      return Boolean(run?.prompt);
    case "answer":
      return Boolean(run?.done);
    case "evaluation":
      return Boolean(pl.evaluation);
    default:
      return false;
  }
}

function stageRunning(id) {
  if (pl.indexing) {
    const firstOpen = PL_STAGES.find((s) => s.group === "prepare" && !pl.indexing.done.has(s.id));
    if (firstOpen) return firstOpen.id === id;
  }
  if (id === "evaluation") return pl.evaluating;
  if (!pl.run?.running) return false;
  const firstOpen = PL_STAGES.find((s) => s.group === "test" && !stageDone(s.id));
  return firstOpen?.id === id;
}

function completedCount() {
  return PL_STAGES.filter((s) => stageDone(s.id)).length;
}

// ------------------------------------------------------------------ hooks called from app.js

function pipelineRunStarted(question, compare) {
  pl.run = {
    question, compare, running: true, error: null, stopped: false,
    embedding: null, candidates: null, reranked: null, sources: null, prompt: null, rag: "", plain: "", done: null,
  };
  for (const key of ["retrieval", "reranking", "context", "answer"]) delete pl.cursor[key];
  // The stages light up next to the chat: on the journey, or on the stepper of an open stage page
  if (plVisible()) renderPipeline();
  else showView("pipeline");
}

function pipelineRunEvent(event) {
  const run = pl.run;
  if (!run) return;
  if (event.type === "rag") run.rag += event.delta;
  else if (event.type === "plain") run.plain += event.delta;
  else if (event.type in PL_EVENT_STAGE) run[event.type] = event;
  queueRender(PL_EVENT_STAGE[event.type]);
}

function pipelineRunEnded(error) {
  if (!pl.run) return;
  pl.run.running = false;
  if (error?.name === "AbortError") pl.run.stopped = true;
  else if (error) pl.run.error = error.message;
  renderPipeline();
}

/** A file upload began: the Prepare stages start over for it and light up as the server finishes each. */
function pipelineIndexingStarted(source) {
  clearTimeout(pl.indexTimer);
  pl.indexTimer = null;
  pl.indexQueue = [];
  pl.indexing = { source, done: new Set(), details: {} };
  if (pl.page && stageOf(pl.page).group !== "prepare") pl.page = null; // watch it on the journey
  if (plVisible()) renderPipeline();
  else showView("pipeline");
}

function pipelineIndexingStage(event) {
  paceIndexing(() => {
    if (!pl.indexing || pl.indexing.source !== event.source) return;
    pl.indexing.done.add(event.stage);
    pl.indexing.details[event.stage] = event;
  });
}

function pipelineIndexingEnded() {
  const indexing = pl.indexing;
  paceIndexing(() => {
    if (pl.indexing === indexing) pl.indexing = null;
  });
}

/** Applies indexing updates one at a time, at most one per PL_STAGE_PACE_MS. */
function paceIndexing(update) {
  pl.indexQueue.push(update);
  if (pl.indexTimer) return;
  const next = () => {
    const apply = pl.indexQueue.shift();
    if (!apply) {
      pl.indexTimer = null;
      return;
    }
    apply();
    renderPipeline();
    pl.indexTimer = setTimeout(next, PL_STAGE_PACE_MS);
  };
  next();
}

/** New documents become the one shown on the Prepare pages. */
function pipelineDocumentsAdded(names) {
  if (names.length) pl.source = names[names.length - 1];
}

/** The library changed: everything read from the old index is stale. */
function pipelineLibraryChanged() {
  pl.pages.clear();
  pl.chunks.clear();
  pl.vectors.clear();
  pl.cursor = {};
  pl.run = null;
  pl.evaluation = null;
  pl.evalError = null;
  pl.answerCheck = null;
  pl.suggested = null;
  pl.loadErrors.clear();
}

/** Redraws what an event changed: the journey or stepper always, the open page only if it is about it. */
function queueRender(stageId) {
  if (pl.renderQueued) return;
  pl.renderQueued = true;
  requestAnimationFrame(() => {
    pl.renderQueued = false;
    if (!plVisible()) return;
    if (!pl.page) renderJourney();
    else if (!stageId || stageId === pl.page) renderPage();
    else renderStepper();
  });
}

// ------------------------------------------------------------------ the overview

function renderPipeline() {
  const done = completedCount();
  const count = plEl("nav-pipeline-count");
  if (count) count.textContent = hasDocuments() ? `${done}/${PL_STAGES.length}` : "";
  if (!plVisible()) return;

  const started = hasDocuments() || Boolean(pl.indexing);
  if (!started) pl.page = null;
  plEl("pl-overview").hidden = Boolean(pl.page);
  plEl("pl-page").hidden = !pl.page;
  if (pl.page) {
    renderPage();
    return;
  }
  plEl("pl-dropzone").hidden = started;
  plEl("pl-started").hidden = !started;
  plEl("pl-paper").hidden = !started;
  if (started) {
    renderSetup();
    renderJourney();
  }
}

/** The card above the journey: which document the Prepare stages show, and the pipeline settings. */
function renderSetup() {
  const source = pl.indexing?.source ?? currentSource();
  plEl("pl-doc").innerHTML = documentOptions(source);
  plEl("pl-doc").disabled = Boolean(pl.indexing);
  const s = state.status;
  const rerank = s.rerank_model ? `rerank top ${s.top_k} of ${s.candidates}` : `top ${s.top_k}, no reranking`;
  plEl("pl-settings").textContent = `${s.chunk_size}-character chunks · ${s.embed_model} · ${rerank} · ${s.chat_model}`;
}

function documentOptions(selected) {
  const names = plDocs().map((d) => d.source);
  if (selected && !names.includes(selected)) names.push(selected); // still being indexed
  return names.map((name) =>
    `<option value="${escapeHtml(name)}" ${name === selected ? "selected" : ""}>${escapeHtml(name)}</option>`).join("");
}

function renderJourney() {
  const done = completedCount();
  plEl("pl-count").textContent = `${done} / ${PL_STAGES.length}`;
  plEl("pl-progress-fill").style.width = percent(done / PL_STAGES.length);
  const next = PL_STAGES.find((s) => !stageDone(s.id));
  plEl("pl-continue-label").textContent = next ? `Continue to ${next.name}` : "Ask another question";

  const { width, height } = PL_VIEW;
  const y = (index) => (index % 2 === 0 ? PL_VIEW.top : PL_VIEW.bottom);
  const groups = PL_GROUPS.map((g) => `
    <rect class="pl-group-box" x="${g.from}" y="${PL_VIEW.boxTop}" width="${g.to - g.from}" height="${PL_VIEW.boxBottom - PL_VIEW.boxTop}" rx="12"/>`).join("");
  const links = PL_STAGES.slice(1).map((stage, i) => {
    const from = PL_STAGES[i];
    const [x1, y1, x2, y2] = [from.x, y(i), stage.x, y(i + 1)];
    const middle = (x1 + x2) / 2;
    let kind = "";
    if (stageDone(from.id) && stageDone(stage.id)) kind = "is-done";
    else if (stageDone(from.id) && (stage.id === pl.selected || stageRunning(stage.id))) kind = "is-active";
    return `<path class="pl-link ${kind}" d="M${x1} ${y1} C${middle} ${y1}, ${middle} ${y2}, ${x2} ${y2}"/>`;
  }).join("");

  const labels = PL_GROUPS.map((g) => `
    <span class="pl-group-label" style="left:${(g.from + 10) / width * 100}%;top:${PL_VIEW.boxTop / height * 100}%">${g.name}</span>`).join("");
  const nodes = PL_STAGES.map((stage, index) => {
    const isDone = stageDone(stage.id);
    const running = stageRunning(stage.id);
    const classes = ["pl-node", index % 2 === 0 ? "is-top" : "is-bottom"];
    if (isDone) classes.push("is-done");
    if (stage.id === pl.selected) classes.push("is-selected");
    if (running) classes.push("is-running");
    const status = running ? "running" : isDone ? "complete" : "not run yet";
    return `
      <button type="button" role="listitem" class="${classes.join(" ")}" data-stage="${stage.id}"
        style="left:${stage.x / width * 100}%;top:${y(index) / height * 100}%"
        aria-label="${stage.name}, ${status}">
        ${PL_ICONS[stage.id]}
        <span class="pl-node-label">${stage.name}</span>
      </button>`;
  }).join("");

  plEl("pl-journey").innerHTML = `
    <svg class="pl-journey-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true">${groups}${links}</svg>
    ${labels}${nodes}`;
}

// ------------------------------------------------------------------ a stage page

function openStage(id) {
  pl.page = id;
  pl.selected = id;
  pl.loadErrors.clear();
  renderPipeline();
  document.querySelector(".workspace").scrollTop = 0;
}

function openOverview() {
  pl.page = null;
  renderPipeline();
  document.querySelector(".workspace").scrollTop = 0;
}

/** Opens a stage page from elsewhere (the link under each chat answer). */
function openPipelineStage(id) {
  showView("pipeline");
  openStage(id);
}

function renderPage() {
  const container = plEl("pl-page");
  const index = stageIndex(pl.page);
  const stage = PL_STAGES[index];
  let body;
  try {
    body = pl.indexing && stage.group === "prepare" ? indexingBody() : STAGE_PAGES[stage.id]();
  } catch (error) {
    console.error(error);
    body = errorBox(error.message);
  }
  container.innerHTML = pageHead(stage, index) + body + pageFoot(index);
  for (const list of container.querySelectorAll(".md-list")) {
    const selected = list.querySelector(".is-selected");
    if (selected) list.scrollTop = Math.max(0, selected.offsetTop - list.clientHeight / 2 + selected.offsetHeight / 2);
  }
  if (stage.id === "embeddings") drawHeatmap();
}

function pageHead(stage, index) {
  const documentCrumb = stage.group === "prepare" && (plDocs().length || pl.indexing)
    ? `<label class="sp-doc">${PL_ICONS.document}<select data-role="doc" aria-label="Document" ${pl.indexing ? "disabled" : ""}>${documentOptions(pl.indexing?.source ?? currentSource())}</select></label>
       <span class="sp-sep" aria-hidden="true">/</span>`
    : "";
  return `
    <nav class="sp-crumbs" aria-label="Breadcrumb">
      ${documentCrumb}
      <button type="button" class="sp-crumb" data-action="overview">${PL_ICONS.journey}Pipeline</button>
      <span class="sp-sep" aria-hidden="true">/</span>
      <span class="sp-crumb-current" aria-current="page">${stage.name}</span>
    </nav>
    ${stepperHtml()}
    <header class="sp-head">
      <div class="sp-title">
        <h1>${stage.name}</h1>
        <p>${stage.summary}</p>
      </div>
      ${statusChip(stage)}
    </header>
    <details class="sp-how">
      <summary>How this stage works</summary>
      <p>${describeStage(stage.id)}</p>
    </details>`;
}

function pageFoot(index) {
  const next = PL_STAGES[index + 1];
  const button = next
    ? `<button type="button" class="btn btn-primary" data-action="open" data-stage="${next.id}">Next: ${next.name} ${PL_ICONS.next}</button>`
    : `<button type="button" class="btn btn-ghost" data-action="overview">${PL_ICONS.journey}Back to the journey</button>`;
  return `<div class="sp-foot">${button}</div>`;
}

function stepperHtml() {
  const items = PL_STAGES.map((stage, i) => {
    const classes = ["sp-step"];
    if (stageDone(stage.id)) classes.push("is-done");
    if (stageRunning(stage.id)) classes.push("is-running");
    if (stage.id === pl.page) classes.push("is-current");
    return `<li><button type="button" class="${classes.join(" ")}" data-action="open" data-stage="${stage.id}" ${stage.id === pl.page ? 'aria-current="step"' : ""}>
      <span class="sp-step-dot">${i + 1}</span><span class="sp-step-name">${stage.name}</span></button></li>`;
  }).join("");
  return `<ol class="sp-stepper" aria-label="Stages">${items}</ol>`;
}

/** Updates only the stepper, so lists and open rows on the page stay as they are. */
function renderStepper() {
  const stepper = plEl("pl-page").querySelector(".sp-stepper");
  if (stepper) stepper.outerHTML = stepperHtml();
}

function statusChip(stage) {
  if (stageRunning(stage.id)) return '<span class="sp-status is-running">Running</span>';
  if (stageDone(stage.id)) return '<span class="sp-status is-done">Complete</span>';
  if (stage.group === "prepare") return '<span class="sp-status">Waiting for documents</span>';
  return '<span class="sp-status">Not run yet</span>';
}

function describeStage(id) {
  const s = state.status ?? {};
  const model = (name) => `<code>${escapeHtml(name ?? "–")}</code>`;
  return {
    document: "Nothing is trained on these documents: they are only read and indexed, so they can be added or removed at any time and the next answer uses the new index.",
    parsing: "Text is extracted page by page and cleaned: Unicode is normalised, words broken across lines are joined, and lines repeated on most pages (slide headers, page numbers) are removed. Headings are found from the font size in PDFs and from title lines in text files.",
    chunking: `Each page is cut into chunks of at most ${s.chunk_size ?? 600} characters at sentence boundaries. Neighbouring chunks share a sentence or two, so a fact on a boundary stays whole in one of them. Chunks never cross pages, so every citation points to one page.`,
    embeddings: `${model(s.embed_model)} turns every chunk into a vector of numbers. Texts with a similar meaning get vectors that point in a similar direction; the vectors are stored in a FAISS index.`,
    retrieval: `The question is embedded with the same model and compared with every chunk vector by cosine similarity. The ${s.candidates ?? 20} closest chunks become candidates.`,
    reranking: `A cross-encoder (${model(s.rerank_model?.split("/").pop() ?? "off")}) reads the question together with each candidate and scores how well it answers it. Only the best ${s.top_k ?? 5} go to the model.`,
    context: "The selected chunks are numbered and placed in the prompt with the rules and the question. This text is everything the model knows about your documents.",
    answer: `${model(s.chat_model)} writes the answer from the context and cites the chunks it used. With Compare on, the same model also answers without your documents.`,
    evaluation: `Questions whose answer location is known measure retrieval: <b>Hit@1</b> = the right chunk is ranked first, <b>Hit@${s.top_k ?? 5}</b> = it is among the chunks the model reads.`,
  }[id];
}

// ------------------------------------------------------------------ building blocks

function sectionBlock({ title, meta = "", actions = "", body }) {
  return `
    <section class="sp-section">
      <div class="sp-section-head">
        <div><h2>${title}</h2>${meta ? `<p>${meta}</p>` : ""}</div>
        ${actions ? `<div class="sp-section-actions">${actions}</div>` : ""}
      </div>
      ${body}
    </section>`;
}

/** The two or three numbers that sum a stage up, in one line: "11 chunks · 509 characters on average". */
function keyNumbers(items) {
  return `<p class="sp-numbers">${items.map((item) => `<span><b>${item.value}</b> ${item.label}</span>`).join("")}</p>`;
}

function cursorFor(key, length) {
  const index = Math.min(Math.max(pl.cursor[key] ?? 0, 0), Math.max(length - 1, 0));
  pl.cursor[key] = index;
  return index;
}

/** A list on the left and the selected item on the right, with ‹ › to step through the list. */
function masterDetail(key, { listTitle, items, head, detail }) {
  if (!items.length) return '<p class="sp-note">Nothing to show.</p>';
  const index = cursorFor(key, items.length);
  const list = items.map((item, i) => `
    <li><button type="button" class="md-item${i === index ? " is-selected" : ""}${item.tone ? ` ${item.tone}` : ""}"
      data-action="md-select" data-key="${key}" data-index="${i}" ${i === index ? 'aria-current="true"' : ""}>
      <span class="md-label">${item.label}</span>${item.meta ? `<span class="md-meta">${item.meta}</span>` : ""}
    </button></li>`).join("");
  return `
    <div class="md">
      <div class="md-side">
        <p class="md-title">${listTitle}</p>
        <ol class="md-list">${list}</ol>
      </div>
      <div class="md-detail">
        <div class="md-head">
          <span>${head(index)}</span>
          <span class="md-nav">
            <button type="button" class="icon-button" data-action="md-move" data-key="${key}" data-step="-1" aria-label="Previous" ${index === 0 ? "disabled" : ""}>${PL_ICONS.prev}</button>
            <button type="button" class="icon-button" data-action="md-move" data-key="${key}" data-step="1" aria-label="Next" ${index === items.length - 1 ? "disabled" : ""}>${PL_ICONS.next}</button>
          </span>
        </div>
        <div class="md-body">${detail(index)}</div>
      </div>
    </div>`;
}

function scoreBlock(label, value, note) {
  if (value == null) return "";
  return `<div class="sp-score"><span class="sp-score-label">${label}</span><b>${value.toFixed(2)}</b>${bar(value)}<span class="sp-score-note">${note}</span></div>`;
}

function chunkText(text, overlap = 0) {
  const body = overlap
    ? `<mark class="pl-overlap" title="Repeated from the previous chunk">${escapeHtml(text.slice(0, overlap))}</mark>${escapeHtml(text.slice(overlap))}`
    : escapeHtml(text);
  return `<div class="sp-chunk">${body}</div>`;
}

function sourceLine(item) {
  const section = item.section ? ` · ${escapeHtml(item.section)}` : "";
  return `<p class="sp-source">${escapeHtml(item.source)} · page ${item.page}${section}</p>`;
}

function emptyState(title, text, actions = "") {
  return `<div class="pl-empty"><p class="pl-empty-title">${title}</p><p>${text}</p>${actions}</div>`;
}

function loadingState(text) {
  return `<div class="pl-loading"><span class="pl-spinner" aria-hidden="true"></span>${text}</div>`;
}

function errorBox(message) {
  return `<div class="notice" data-kind="error">${escapeHtml(message)}</div>`;
}

function libraryActions() {
  const samples = state.status?.samples_available
    ? '<button type="button" class="btn btn-ghost" data-action="samples">Use sample notes</button>'
    : "";
  return `<div class="pl-actions"><button type="button" class="btn btn-primary" data-action="upload">Upload files</button>${samples}</div>`;
}

function needDocuments() {
  return emptyState("No documents yet", "This stage works on your documents. Upload PDF, TXT or MD files, or load the sample notes.", libraryActions());
}

function needQuestion(stageName) {
  return emptyState(
    "No question yet",
    `${stageName} runs for every question. Ask one in the chat on the right, and this page fills in as it happens.`,
    '<div class="pl-actions"><button type="button" class="btn btn-primary" data-action="focus-chat">Ask in the chat</button></div>',
  );
}

function waitingFor(run, text) {
  return run.error ? errorBox(run.error) : loadingState(text);
}

function chunkItem({ rank, text, source, page, score, scoreTitle, explanation }) {
  return `
    <li>
      <details class="chunk">
        <summary>
          <span class="tl-rank">#${rank}</span>
          <span class="chunk-main">
            <span class="chunk-snippet">${escapeHtml(snippet(text))}</span>
            <span class="chunk-meta">${escapeHtml(source)} · page ${page}</span>
          </span>
          <span class="chunk-score" title="${scoreTitle}">${score.toFixed(2)}${bar(score)}</span>
        </summary>
        <div class="chunk-body">
          <p class="chunk-explanation">${explanation}</p>
          <blockquote class="chunk-text">${escapeHtml(text)}</blockquote>
        </div>
      </details>
    </li>`;
}

function movement(item) {
  if (item.vector_rank === item.rank) return '<span class="tl-move is-same">= same</span>';
  const up = item.vector_rank > item.rank;
  return `<span class="tl-move ${up ? "is-up" : "is-down"}">${up ? "↑" : "↓"} from #${item.vector_rank}</span>`;
}

// ------------------------------------------------------------------ data loading

/** Fetches once per key. A failure is remembered, so a page that re-renders does not ask again and again. */
async function loadOnce(key, url, store) {
  if (pl.inflight.has(key) || pl.loadErrors.has(key)) return;
  pl.inflight.add(key);
  try {
    store(await requestJson(url));
  } catch (error) {
    pl.loadErrors.set(key, error.message);
  } finally {
    pl.inflight.delete(key);
    if (plVisible() && pl.page) renderPage();
  }
}

function loadPages(source) {
  loadOnce(`pages:${source}`, `/api/pipeline/documents/${encodeSource(source)}/pages`, (data) => pl.pages.set(source, data));
}
loadPages.kind = "pages";

function loadChunks(source) {
  loadOnce(`chunks:${source}`, `/api/pipeline/documents/${encodeSource(source)}/chunks`, (data) => pl.chunks.set(source, data));
}
loadChunks.kind = "chunks";

function loadVector(position) {
  loadOnce(`vector:${position}`, `/api/pipeline/chunks/${position}/vector`, (data) => pl.vectors.set(position, data));
}

function loadSuggestedCases() {
  loadOnce("cases", "/api/evaluation/cases", (cases) => {
    pl.suggested = cases;
    if (!pl.cases.length && cases.length) {
      pl.cases = cases.map((c) => ({ ...c, answer: c.answer ?? "" }));
      saveCases();
    }
  });
}

/** The data a Prepare page needs, or the HTML to show while it loads. */
function prepareData(store, load, text) {
  const source = currentSource();
  const data = store.get(source);
  if (data) return { data };
  const error = pl.loadErrors.get(`${load.kind}:${source}`);
  if (error) return { html: errorBox(error) };
  load(source);
  return { html: loadingState(text) };
}

// ------------------------------------------------------------------ the pages

const STAGE_PAGES = {
  document() {
    const docs = plDocs();
    if (!docs.length) return needDocuments();
    const total = (key) => docs.reduce((sum, d) => sum + (d[key] ?? 0), 0);
    if (pl.cursor.document === undefined) pl.cursor.document = Math.max(0, docs.findIndex((d) => d.source === currentSource()));
    const body = keyNumbers([
      { value: docs.length, label: docs.length === 1 ? "document" : "documents" },
      { value: total("pages"), label: "pages" },
      { value: total("chunks"), label: "chunks" },
    ]) + masterDetail("document", {
      listTitle: "Documents",
      items: docs.map((d) => ({ label: escapeHtml(d.source), meta: d.sample ? "sample" : fileType(d.source).toUpperCase() })),
      head: (i) => escapeHtml(docs[i].source),
      detail: (i) => {
        const d = docs[i];
        return `
          <dl class="sp-facts">
            <div><dt>Type</dt><dd>${fileType(d.source).toUpperCase()}</dd></div>
            <div><dt>Pages with text</dt><dd>${d.pages}</dd></div>
            <div><dt>Chunks</dt><dd>${d.chunks}</dd></div>
            <div><dt>Size</dt><dd>${formatSize(d.size)}</dd></div>
            <div><dt>Added</dt><dd>${formatAdded(d.added_at)}</dd></div>
            <div><dt>Source</dt><dd>${d.sample ? "Sample notes" : "Uploaded"}</dd></div>
          </dl>
          <div class="pl-actions">
            <button type="button" class="btn btn-primary" data-action="open-doc" data-source="${escapeHtml(d.source)}">See how it was parsed ${PL_ICONS.next}</button>
          </div>`;
      },
    });
    return sectionBlock({
      title: "Knowledge base",
      actions: `<button type="button" class="btn btn-ghost" data-action="upload">${PL_ICONS.plus}Upload</button>
        <button type="button" class="btn btn-ghost" data-action="paste">${PL_ICONS.plus}Paste text</button>`,
      body,
    });
  },

  parsing() {
    if (!hasDocuments()) return needDocuments();
    const { data, html } = prepareData(pl.pages, loadPages, "Reading the pages…");
    if (!data) return html;
    const pages = data.pages;
    const headed = data.sections.filter((s) => s.title).length;
    const tab = pl.parsingTab;
    const tabs = `
      <div class="sp-tabs" role="tablist">
        <button type="button" role="tab" data-action="tab" data-tab="sections" aria-selected="${tab === "sections"}">Sections</button>
        <button type="button" role="tab" data-action="tab" data-tab="pages" aria-selected="${tab === "pages"}">Before and after cleaning</button>
      </div>`;
    const summary = keyNumbers([
      { value: pages.length, label: pages.length === 1 ? "page" : "pages" },
      { value: headed, label: headed === 1 ? "heading found" : "headings found" },
      { value: data.removed_lines.length, label: "repeated lines removed" },
    ]);
    return sectionBlock({
      title: "Structured content",
      actions: tabs,
      body: summary + (tab === "sections" ? parsingSections(data) : parsingPages(data)),
    });
  },

  chunking() {
    if (!hasDocuments()) return needDocuments();
    const { data, html } = prepareData(pl.chunks, loadChunks, "Loading the chunks…");
    if (!data) return html;
    const chunks = data.chunks;
    const average = Math.round(chunks.reduce((sum, c) => sum + c.chars, 0) / chunks.length);
    const overlaps = chunks.filter((c) => c.overlap > 0);
    const averageOverlap = overlaps.length ? Math.round(overlaps.reduce((sum, c) => sum + c.overlap, 0) / overlaps.length) : 0;
    const body = keyNumbers([
      { value: chunks.length, label: "chunks" },
      { value: average, label: "characters on average" },
      { value: averageOverlap, label: "characters shared with the previous chunk" },
    ]) + masterDetail("chunks", {
      listTitle: "Chunks",
      items: chunks.map((c, i) => ({ label: `<b>#${i + 1}</b> ${escapeHtml(snippet(c.text, 44))}`, meta: `p. ${c.page}` })),
      head: (i) => `Chunk ${i + 1} of ${chunks.length} · page ${chunks[i].page} · ${chunks[i].chars} characters`,
      detail: (i) => {
        const c = chunks[i];
        return `
          ${c.section ? `<p class="sp-kv"><span>Section</span>${escapeHtml(c.section)}</p>` : ""}
          ${c.overlap ? `<p class="sp-kv"><span>Overlap</span>The highlighted ${c.overlap} characters repeat the end of chunk #${i}.</p>` : ""}
          ${chunkText(c.text, c.overlap)}
          <div class="pl-actions"><button type="button" class="btn btn-ghost" data-action="open" data-stage="embeddings">See its vector ${PL_ICONS.next}</button></div>`;
      },
    });
    return sectionBlock({ title: "Chunks", body });
  },

  embeddings() {
    if (!hasDocuments()) return needDocuments();
    const { data, html } = prepareData(pl.chunks, loadChunks, "Loading the chunks…");
    if (!data) return html;
    const chunks = data.chunks;
    const index = cursorFor("chunks", chunks.length);
    const position = chunks[index].position;
    const vector = pl.vectors.get(position);
    const vectorError = pl.loadErrors.get(`vector:${position}`);
    if (!vector) loadVector(position);
    const s = state.status;
    const body = keyNumbers([
      { value: vector ? vector.dimensions.toLocaleString("en-US") : "1,024", label: "numbers per chunk" },
      { value: s.chunks.toLocaleString("en-US"), label: "vectors in the index" },
      { value: escapeHtml(s.embed_model), label: "model" },
    ]) + masterDetail("chunks", {
      listTitle: "Chunks",
      items: chunks.map((c, i) => ({ label: `<b>#${i + 1}</b> ${escapeHtml(snippet(c.text, 44))}`, meta: `p. ${c.page}` })),
      head: (i) => `Chunk ${i + 1} of ${chunks.length} · page ${chunks[i].page}`,
      detail: () => (vector ? vectorDetail(vector) : vectorError ? errorBox(vectorError) : loadingState("Loading the vector…")),
    });
    return sectionBlock({ title: "Vectors", body });
  },

  retrieval() {
    if (!hasDocuments()) return needDocuments();
    const run = pl.run;
    if (!run) return needQuestion("Retrieval");
    const question = `<p class="sp-question">“${escapeHtml(run.question)}”</p>`;
    if (!run.candidates) return question + waitingFor(run, "Embedding the question and searching…");

    const hits = run.candidates.hits;
    const body = question + keyNumbers([
      { value: run.candidates.searched, label: "chunks compared" },
      { value: hits.length, label: "closest kept as candidates" },
      { value: formatMs(run.embedding.ms + run.candidates.ms), label: "" },
    ]) + masterDetail("retrieval", {
      listTitle: "Ranked by cosine similarity",
      items: hits.map((h) => ({ label: `<b>#${h.rank}</b> ${escapeHtml(snippet(h.text, 40))}`, meta: h.score.toFixed(2) })),
      head: (i) => `Candidate ${hits[i].rank} of ${hits.length}`,
      detail: (i) => {
        const h = hits[i];
        return sourceLine(h)
          + scoreBlock("Cosine similarity", h.score, "1 = the vectors point the same way, 0 = unrelated. Fast, because every chunk was embedded once in advance.")
          + chunkText(h.text);
      },
    });
    return sectionBlock({ title: "Candidates", body });
  },

  reranking() {
    if (!hasDocuments()) return needDocuments();
    const run = pl.run;
    if (!run) return needQuestion("Reranking");
    if (!run.reranked) return waitingFor(run, "Waiting for the candidates…");
    const event = run.reranked;
    const texts = new Map(run.candidates.hits.map((h) => [h.position, h]));
    const reranked = Boolean(event.model) && !event.skipped;
    const note = !event.model
      ? `<p class="sp-note">Reranking is off, so the vector-search order is kept and the top ${event.kept} go to the model.</p>`
      : event.skipped
        ? `<div class="notice" data-kind="warn">${escapeHtml(event.skipped)} The multilingual vector search (bge-m3) still works; its top ${event.kept} go to the model.</div>`
        : "";
    const moved = event.ranking.filter((r) => r.rank !== r.vector_rank).length;
    const entered = event.ranking.slice(0, event.kept).filter((r) => r.vector_rank > event.kept).length;
    const body = `<p class="sp-question">“${escapeHtml(run.question)}”</p>` + note + (reranked
      ? keyNumbers([
        { value: moved, label: `of ${event.ranking.length} changed place` },
        { value: entered, label: `new in the top ${event.kept}` },
        { value: formatMs(event.ms), label: "" },
      ])
      : "") + masterDetail("reranking", {
      listTitle: `The top ${event.kept} go to the model`,
      items: event.ranking.map((r) => ({
        label: `<b>#${r.rank}</b> ${escapeHtml(snippet(texts.get(r.position)?.text ?? "", 34))}`,
        meta: reranked ? movement(r) : r.cosine.toFixed(2),
        tone: r.rank > event.kept ? "is-muted" : "",
      })),
      head: (i) => {
        const r = event.ranking[i];
        return `Rank ${r.rank} of ${event.ranking.length} · ${r.rank <= event.kept ? "sent to the model" : "not sent to the model"}`;
      },
      detail: (i) => {
        const r = event.ranking[i];
        const hit = texts.get(r.position) ?? { source: r.source, page: r.page, text: "" };
        const verdict = r.vector_rank === r.rank
          ? "It keeps its place."
          : r.vector_rank > r.rank
            ? `It moves <b>up ${r.vector_rank - r.rank}</b>: read together with the question, it answers it better than its vector suggested.`
            : `It moves <b>down ${r.rank - r.vector_rank}</b>: it shares words with the question but answers it less well.`;
        return sourceLine(hit) + `
          <div class="sp-compare">
            ${scoreBlock("Vector search", r.cosine, `cosine similarity · rank #${r.vector_rank}`)}
            ${reranked ? scoreBlock("Cross-encoder", r.relevance, `relevance · rank #${r.rank}`) : ""}
          </div>
          ${reranked ? `<p class="sp-note">${verdict}</p>` : ""}
          ${chunkText(hit.text)}`;
      },
    });
    return sectionBlock({ title: "New order", body });
  },

  context() {
    if (!hasDocuments()) return needDocuments();
    const run = pl.run;
    if (!run) return needQuestion("Building the context");
    if (!run.prompt) return waitingFor(run, "Waiting for the reranked chunks…");
    const prompt = run.prompt;
    const [system, user] = prompt.messages;
    const hits = run.sources?.hits ?? [];
    const tokens = run.done?.prompt_tokens
      ? run.done.prompt_tokens.toLocaleString("en-US")
      : `≈ ${prompt.approx_tokens.toLocaleString("en-US")}`;
    const parts = [
      { label: "Rules", meta: "system", text: system.content },
      ...hits.map((h) => ({ label: `[${h.rank}] ${escapeHtml(h.source)}`, meta: `p. ${h.page}`, text: `[${h.rank}] (${h.source}, page ${h.page})\n${h.text}` })),
      { label: "Question", meta: "last", text: `Question: ${run.question}` },
      { label: "The whole prompt", meta: "as sent", text: `### system\n${system.content}\n\n### user\n${user.content}` },
    ];
    const body = `<p class="sp-question">“${escapeHtml(run.question)}”</p>` + keyNumbers([
      { value: prompt.chunks, label: "chunks" },
      { value: tokens, label: "tokens in total" },
    ]) + masterDetail("context", {
      listTitle: "Parts, in order",
      items: parts.map((p) => ({ label: p.label, meta: p.meta })),
      head: (i) => `${parts[i].label.replace(/<[^>]+>/g, "")} · ${parts[i].text.length.toLocaleString("en-US")} characters`,
      detail: (i) => `<pre class="pl-prompt">${escapeHtml(parts[i].text)}</pre>`,
    });
    return sectionBlock({ title: "Prompt", body });
  },

  answer() {
    if (!hasDocuments()) return needDocuments();
    const run = pl.run;
    if (!run) return needQuestion("The answer");
    if (!run.rag) {
      if (run.error) return errorBox(run.error);
      return run.running ? loadingState(run.prompt ? "Waiting for the first token…" : "Retrieving chunks…") : needQuestion("The answer");
    }
    const done = run.done;
    const notFound = !run.running && NOT_FOUND_PHRASES.some((p) => run.rag.trim().startsWith(p));
    const answerHtml = run.running && !done ? withCaret(renderMarkdown(run.rag)) : renderMarkdown(run.rag);
    const answer = sectionBlock({
      title: "Answer",
      body: `<p class="sp-question">“${escapeHtml(run.question)}”</p>` + (done
        ? keyNumbers([
          { value: `${done.rag_s.toFixed(1)} s`, label: "to write" },
          { value: done.tokens_per_s ? `${done.tokens_per_s}` : "–", label: "tokens per second" },
        ])
        : "") + `
        <div class="pl-answer${notFound ? " is-not-found" : ""}">${answerHtml}</div>
        ${notFound ? '<p class="sp-note">None of the chunks answers this question, so the model said so instead of guessing.</p>' : ""}
        ${run.plain ? `<div class="compare-block"><p class="compare-label">Same model without your documents</p><div class="compare-text">${renderMarkdown(run.plain)}</div></div>` : ""}
        ${run.stopped ? '<p class="sp-note">Stopped before the end.</p>' : ""}`,
    });
    const hits = run.sources?.hits ?? [];
    if (!hits.length) return answer;
    const sources = sectionBlock({
      title: "Sources",
      meta: "The [1], [2]… in the answer point to these chunks.",
      body: masterDetail("answer", {
        listTitle: "Cited as",
        items: hits.map((h) => ({ label: `<b>[${h.rank}]</b> ${escapeHtml(snippet(h.text, 36))}`, meta: `p. ${h.page}` })),
        head: (i) => `Source [${hits[i].rank}] of ${hits.length}`,
        detail: (i) => {
          const h = hits[i];
          return sourceLine(h)
            + (h.relevance != null
              ? scoreBlock("Cross-encoder relevance", h.relevance, `vector-search rank #${h.vector_rank}`)
              : scoreBlock("Cosine similarity", h.score, `vector-search rank #${h.vector_rank}`))
            + chunkText(h.text);
        },
      }),
    });
    return answer + sources;
  },

  evaluation() {
    if (!hasDocuments()) return needDocuments();
    if (pl.suggested === null) loadSuggestedCases();
    const known = new Set(plDocs().map((d) => d.source));
    const rows = pl.cases.map((c, i) => {
      const sources = [...(c.source && !known.has(c.source) ? [c.source] : []), ...known];
      const options = sources.map((source) =>
        `<option value="${escapeHtml(source)}" ${source === c.source ? "selected" : ""}>${escapeHtml(source)}${known.has(source) ? "" : " (not loaded)"}</option>`).join("")
        + `<option value="${NOT_COVERED}" ${c.source === null ? "selected" : ""}>Not in the documents</option>`;
      const covered = c.source !== null;
      return `
        <tr>
          <td><input type="text" data-field="question" data-index="${i}" value="${escapeHtml(c.question)}" placeholder="A question to test" aria-label="Question ${i + 1}"></td>
          <td><select data-field="source" data-index="${i}" aria-label="Where the answer is">${options}</select></td>
          <td><input type="number" min="1" data-field="page" data-index="${i}" value="${c.page ?? ""}" placeholder="${covered ? "any" : "–"}" aria-label="Page" ${covered ? "" : "disabled"}></td>
          <td><input type="text" data-field="answer" data-index="${i}" value="${escapeHtml(covered ? c.answer : "")}" placeholder="${covered ? "optional" : "“not covered”"}" aria-label="Expected answer" ${covered ? "" : "disabled"}></td>
          <td><button type="button" class="row-action is-visible" data-action="eval-remove" data-index="${i}" aria-label="Remove question ${i + 1}">${ICONS.x}</button></td>
        </tr>`;
    }).join("");
    const table = pl.cases.length
      ? `<div class="table-card"><table class="pl-cases">
          <thead><tr><th scope="col">Question</th><th scope="col">Answer is in</th><th scope="col">Page</th><th scope="col">Expected answer</th><th scope="col"><span class="visually-hidden">Remove</span></th></tr></thead>
          <tbody>${rows}</tbody></table></div>`
      : '<p class="sp-note">No test questions yet. Add a question and say where its answer is.</p>';
    const builtIn = pl.suggested?.length
      ? `<button type="button" class="btn btn-ghost" data-action="eval-builtin">Use the ${pl.suggested.length} built-in questions</button>`
      : "";
    const checking = pl.answerCheck?.running;
    const questions = sectionBlock({
      title: "Test questions",
      meta: "Where each answer is (for retrieval) and what it says (for the answers). Alternatives in the expected answer are separated by |.",
      actions: `<button type="button" class="btn btn-ghost" data-action="eval-add">${PL_ICONS.plus}Add question</button>${builtIn}`,
      body: `${table}
        <div class="pl-actions">
          <button type="button" class="btn btn-primary" data-action="eval-run" ${pl.evaluating || !pl.cases.length ? "disabled" : ""}>${pl.evaluating ? "Measuring…" : "Measure retrieval"}</button>
          <button type="button" class="btn btn-ghost" data-action="eval-answers" ${checking || !pl.cases.length ? "disabled" : ""}>${checking ? "Checking the answers…" : "Check the answers"}</button>
          <span class="sp-note">Retrieval takes seconds; checking the answers asks the model every question.</span>
        </div>
        ${pl.evalError ? errorBox(pl.evalError) : ""}`,
    });
    return questions
      + (pl.evaluation ? evaluationResults(pl.evaluation) : "")
      + (pl.answerCheck ? answerResults(pl.answerCheck) : "");
  },
};

function parsingSections(data) {
  const sections = data.sections;
  return masterDetail("parsing-sections", {
    listTitle: "Contents",
    items: sections.map((s) => ({
      label: s.title ? escapeHtml(s.title) : "Before the first heading",
      meta: `p. ${s.page}`,
      tone: s.title ? "" : "is-muted",
    })),
    head: (i) => `Section ${i + 1} of ${sections.length} · ${plural(sections[i].elements.length, "element")}`,
    detail: (i) => sections[i].elements.map((e) => `
      <div class="sp-el">
        <span class="sp-el-kind">${PL_ELEMENT_KINDS[e.kind]} · p. ${e.page}</span>
        <div class="sp-el-text is-${e.kind}">${escapeHtml(e.text)}</div>
      </div>`).join(""),
  });
}

function parsingPages(data) {
  const pages = data.pages;
  return masterDetail("parsing-pages", {
    listTitle: "Pages",
    items: pages.map((p) => ({ label: `Page ${p.page}`, meta: p.kept ? plural(p.chunks, "chunk") : "dropped", tone: p.kept ? "" : "is-muted" })),
    head: (i) => `Page ${pages[i].page} of ${pages.length} · ${pages[i].raw.length.toLocaleString("en-US")} → ${pages[i].clean.length.toLocaleString("en-US")} characters`,
    detail: (i) => {
      const page = pages[i];
      const keys = new Set(data.removed_lines.map((l) => l.key));
      const onPage = new Set(page.raw.split("\n").map(lineKey));
      const removed = data.removed_lines.filter((l) => onPage.has(l.key));
      const rawHtml = page.raw.split("\n").map((line) =>
        line.trim() && keys.has(lineKey(line)) ? `<del class="pl-removed-line">${escapeHtml(line)}</del>` : escapeHtml(line)).join("\n");
      const cleanHtml = page.kept
        ? escapeHtml(page.clean)
        : `<span class="muted">Dropped: fewer than ${data.min_page_chars} characters of text were left (an image-only slide?).</span>`;
      return `
        ${removed.length ? `<ul class="pl-removed">${removed.map((l) => `<li><del>${escapeHtml(l.text)}</del><span>repeated on ${l.pages} of ${pages.length} pages</span></li>`).join("")}</ul>` : ""}
        <div class="pl-columns">
          <div><p class="pl-col-title">As extracted</p><pre class="pl-text">${rawHtml}</pre></div>
          <div><p class="pl-col-title">After cleaning</p><pre class="pl-text">${cleanHtml}</pre></div>
        </div>`;
    },
  });
}

function vectorDetail(vector) {
  const context = vector.embedded_text.slice(0, vector.embedded_text.length - vector.text.length);
  const preview = vector.vector.slice(0, 8).map((v) => signed(v)).join(", ");
  const neighbours = vector.neighbours.map((n) => chunkItem({
    rank: n.rank,
    text: n.text,
    source: n.source,
    page: n.page,
    score: n.score,
    scoreTitle: "Cosine similarity",
    explanation: `Cosine similarity <b>${n.score.toFixed(2)}</b> with the selected chunk: a question about this topic would likely retrieve both.`,
  })).join("");
  return `
    <div class="pl-embed">
      <figure class="pl-heat">
        <canvas width="256" height="256" data-role="heatmap" data-position="${vector.position}" aria-label="The ${vector.dimensions} numbers of the vector as coloured squares"></canvas>
        <figcaption>Each square is one of the ${vector.dimensions} numbers: <span class="pl-neg">blue</span> below zero, <span class="pl-pos">orange</span> above.</figcaption>
      </figure>
      <div class="pl-embed-side">
        <p class="sp-label">The text that was embedded</p>
        <pre class="sp-embedded"><span class="sp-context" title="Added for the embedding only; the model reads the chunk text">${escapeHtml(context)}</span>${escapeHtml(vector.text)}</pre>
        <p class="sp-label">Its vector</p>
        <code class="trace-vector">[${preview}, … ${vector.dimensions - 8} more]</code>
      </div>
    </div>
    <p class="sp-label">Chunks with the closest vectors</p>
    <ul class="trace-list">${neighbours}</ul>
    <button type="button" class="trace-link pl-more" data-action="view" data-view="map">Open the embedding map</button>`;
}

function suggestedQuestions() {
  const docs = plDocs();
  const questions = [];
  if (docs.some((d) => d.sample)) questions.push(...SAMPLE_QUESTIONS);
  if (docs.some((d) => d.source === "test_lecture.pdf")) questions.push(...PL_TEST_LECTURE_QUESTIONS);
  return questions.slice(0, 5);
}

/** While a file is being added: what each Prepare stage reported, as it reported it. */
function indexingBody() {
  const { source, details } = pl.indexing;
  const lines = {
    document: (e) => `Read ${plural(e.pages, "page")} of text (${formatSize(e.size)})`,
    parsing: (e) => `Cleaned the text: ${e.characters.toLocaleString("en-US")} characters on ${plural(e.pages_kept, "page")} kept, ${plural(e.removed_lines, "repeated line")} removed`,
    chunking: (e) => `Cut into ${plural(e.chunks, "chunk")}`,
    embeddings: (e) => `Turned every chunk into a ${e.dimensions}-dimensional vector and added it to the index`,
  };
  const rows = PL_STAGES.filter((s) => s.group === "prepare").map((stage) => {
    const event = details[stage.id];
    const status = event ? "done" : stageRunning(stage.id) ? "running" : "pending";
    return `
      <li class="pl-step" data-state="${status}">
        <span class="pl-step-icon">${PL_ICONS[stage.id]}</span>
        <span class="pl-step-name">${stage.name}</span>
        <span class="pl-step-text">${event ? lines[stage.id](event) : status === "running" ? "Working…" : "Waiting"}</span>
        <span class="pl-step-ms">${event ? formatMs(event.ms) : ""}</span>
      </li>`;
  }).join("");
  return sectionBlock({
    title: `Adding ${escapeHtml(source)}`,
    meta: "Each stage turns green when the server reports it finished.",
    body: `<ol class="pl-steps">${rows}</ol>`,
  });
}

const NOT_COVERED = "__not_covered__";

// Categorical slots 1-3 of the reference palette, in fixed order (validated: CVD and normal-vision
// separation pass; the third is below 3:1 against the surface, so every line also has a legend entry
// and its values are in the tooltip and the table)
const EVAL_METHODS = [
  { key: "bm25", name: "Keyword search (BM25)", short: "BM25", color: "#2a78d6" },
  { key: "vector", name: "Vector search", short: "Vector", color: "#eb6834" },
  { key: "rerank", name: "After rerank", short: "Reranked", color: "#1baf7a" },
];

function rankCell(rank, k) {
  const kind = rank == null ? "is-miss" : rank === 1 ? "is-first" : rank <= k ? "is-kept" : "is-out";
  return `<span class="pl-rank ${kind}">${rank == null ? "—" : `#${rank}`}</span>`;
}

function evaluationResults(report) {
  if (!report.bm25 || !report.curve) {
    return errorBox("These results come from an older server. Restart the server, reload the page and measure again.");
  }
  const k = report.top_k;
  const reranking = Boolean(report.rerank_model);
  const methods = EVAL_METHODS.filter((m) => m.key !== "rerank" || reranking);
  const metric = (label, key, note) => `
    <div class="pl-metric">
      <p class="pl-metric-label">${label}</p>
      <div class="pl-metric-values">
        ${methods.map((m, i) => `${i ? `<span class="pl-metric-arrow">${PL_ICONS.next}</span>` : ""}<span><small>${m.short}</small><b>${percent(report[m.key][key])}</b></span>`).join("")}
      </div>
      <p class="pl-metric-note">${note}</p>
    </div>`;
  const comparison = report.comparison;
  const titles = (on) => (on ? "with section titles" : "without section titles");
  const rows = report.results.map((r) => `
    <tr>
      <td>${escapeHtml(r.question)}</td>
      <td class="muted">${escapeHtml(r.source)}${r.page ? ` · p. ${r.page}` : ""}</td>
      <td class="num">${rankCell(r.bm25_rank, k)}</td>
      <td class="num">${rankCell(r.vector_rank, k)}</td>
      <td class="num">${r.skipped ? '<span class="pl-rank is-skipped" title="Reranking skipped: not English">skipped</span>' : rankCell(r.rerank_rank, k)}</td>
      ${comparison ? `<td class="num">${rankCell(r.comparison_rank, k)}</td>` : ""}
    </tr>`).join("");
  const skipped = report.results.filter((r) => r.skipped).length;

  let experiment = "";
  if (comparison) {
    const used = report.vector.hit_1;
    const other = comparison.hit_1;
    const titlesHelp = comparison.section_titles ? other - used : used - other;
    const verdict = Math.abs(titlesHelp) < 0.005
      ? "made no difference to Hit@1 here"
      : titlesHelp > 0 ? `raised Hit@1 by ${percent(titlesHelp)} here` : `lowered Hit@1 by ${percent(-titlesHelp)} here`;
    experiment = `
      <div class="sp-experiment">
        <p class="sp-label">Experiment: embed each chunk with its section title</p>
        <div class="pl-metric-values">
          <span><small>Vector search ${titles(report.section_titles)} (in use)</small><b>${percent(used)}</b></span>
          <span class="pl-metric-arrow">vs</span>
          <span><small>Vector search ${titles(comparison.section_titles)}</small><b>${percent(other)}</b></span>
        </div>
        <p class="sp-note">Hit@1 on the same questions with a second index built the other way. Adding section titles ${verdict}${reranking ? "; reranking reads the chunk text itself, so it is not affected" : ""}. Set <code>RAG_SECTION_TITLES=1</code> to use them.</p>
      </div>`;
  }

  return sectionBlock({
    title: "Retrieval",
    meta: `${report.cases} questions in ${formatMs(report.ms)}`,
    body: `
      <div class="pl-metrics">
        ${metric("Hit@1", "hit_1", "the right chunk is ranked first")}
        ${metric(`Hit@${k}`, "hit_k", `the right chunk is among the ${k} the model reads`)}
      </div>
      <p class="sp-note">The paper made the same comparison (Table 6): BM25 was far behind its learned retriever on Natural Questions (29.7 vs 43.5 exact match) but slightly ahead on FEVER (75.1 vs 74.5), whose claims name entities word for word.</p>
      <div class="sp-chart">
        <p class="sp-label">Hit@k: how often the right chunk is among the first k</p>
        ${hitCurve(report.curve, methods)}
        <p class="sp-note">Like the paper's Figure 3, which retrieves more documents: a larger k finds the answer more often but gives the model more text to read. This demo gives the model ${k}.</p>
      </div>
      ${experiment}
      <div class="table-card"><table class="pl-results">
        <thead><tr><th scope="col">Question</th><th scope="col">Expected</th><th scope="col" class="num" title="Keyword search (BM25)">BM25</th><th scope="col" class="num" title="Vector search, as used">Vector</th><th scope="col" class="num" title="After the cross-encoder reranked the candidates">Reranked</th>${comparison ? `<th scope="col" class="num" title="Vector search on an index built ${comparison.section_titles ? "with" : "without"} section titles">${comparison.section_titles ? "+ titles" : "− titles"}</th>` : ""}</tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="sp-note">The rank is the position of the first chunk from the expected document${report.results.some((r) => r.page) ? " and page" : ""};
        “—” means it was not among the ${report.candidates} candidates.${skipped ? ` Reranking was skipped for ${plural(skipped, "question")} not in English, so the vector order counts there.` : ""}${reranking ? "" : " Reranking is off."}</p>`,
  });
}

/** A line per method: x = k (evenly spaced), y = Hit@k from 0 to 100%. Hover shows the values for one k. */
function hitCurve(curve, methods) {
  const width = 560;
  const height = 220;
  const pad = { left: 40, right: 16, top: 12, bottom: 30 };
  const x = (i) => pad.left + (curve.k.length === 1 ? 0 : (i / (curve.k.length - 1)) * (width - pad.left - pad.right));
  const y = (value) => pad.top + (1 - value) * (height - pad.top - pad.bottom);
  const grid = [0, 0.5, 1].map((v) => `
    <line class="sp-grid" x1="${pad.left}" x2="${width - pad.right}" y1="${y(v)}" y2="${y(v)}"/>
    <text class="sp-axis" x="${pad.left - 8}" y="${y(v) + 4}" text-anchor="end">${percent(v)}</text>`).join("");
  const ticks = curve.k.map((k, i) => `<text class="sp-axis" x="${x(i)}" y="${height - 8}" text-anchor="middle">k = ${k}</text>`).join("");
  const lines = methods.map((m) => {
    const points = curve[m.key].map((v, i) => `${x(i)},${y(v)}`).join(" ");
    const dots = curve[m.key].map((v, i) => `<circle class="sp-dot" cx="${x(i)}" cy="${y(v)}" r="4" fill="${m.color}"/>`).join("");
    return `<polyline class="sp-line" points="${points}" stroke="${m.color}"/>${dots}`;
  }).join("");
  const legend = methods.map((m) => `<span><i style="background:${m.color}"></i>${m.name}</span>`).join("");
  const data = escapeHtml(JSON.stringify({ k: curve.k, methods: methods.map((m) => ({ name: m.short, values: curve[m.key] })) }));
  return `
    <div class="legend sp-legend">${legend}</div>
    <div class="sp-plot" data-curve="${data}" data-left="${pad.left}" data-right="${pad.right}" data-width="${width}">
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Hit at k for each search method">${grid}${ticks}
        <line class="sp-cross" x1="0" x2="0" y1="${pad.top}" y2="${height - pad.bottom}" visibility="hidden"/>${lines}</svg>
      <div class="sp-tip" hidden></div>
    </div>`;
}

function showCurveTip(event) {
  const plot = event.target.closest(".sp-plot");
  if (!plot) return;
  const data = JSON.parse(plot.dataset.curve);
  const box = plot.getBoundingClientRect();
  const scale = box.width / Number(plot.dataset.width);
  const left = Number(plot.dataset.left) * scale;
  const span = box.width - left - Number(plot.dataset.right) * scale;
  const step = data.k.length > 1 ? span / (data.k.length - 1) : 0;
  const index = Math.max(0, Math.min(data.k.length - 1, Math.round((event.clientX - box.left - left) / (step || 1))));
  const cross = plot.querySelector(".sp-cross");
  const svgX = (left + index * step) / scale;
  cross.setAttribute("x1", svgX);
  cross.setAttribute("x2", svgX);
  cross.setAttribute("visibility", "visible");
  const tip = plot.querySelector(".sp-tip");
  tip.innerHTML = `<b>k = ${data.k[index]}</b>${data.methods.map((m) => `<span>${m.name} <b>${percent(m.values[index])}</b></span>`).join("")}`;
  tip.hidden = false;
  const tipX = left + index * step;
  tip.style.left = `${tipX > box.width - 170 ? tipX - tip.offsetWidth - 12 : tipX + 12}px`;
}

function hideCurveTip(event) {
  const plot = event.target.closest(".sp-plot");
  if (!plot || plot.contains(event.relatedTarget)) return;
  plot.querySelector(".sp-tip").hidden = true;
  plot.querySelector(".sp-cross").setAttribute("visibility", "hidden");
}

/** The answer check: one row per question as the model answers it. */
function answerResults(check) {
  const done = check.done;
  const rows = check.results.map((r) => `
    <tr>
      <td>${escapeHtml(r.question)}</td>
      <td class="muted">${r.expected == null ? "“not covered”" : escapeHtml(r.expected.split("|").join(" or "))}</td>
      <td><span class="sp-answer" title="${escapeHtml(r.answer)}">${escapeHtml(snippet(r.answer, 140))}</span></td>
      <td class="num"><span class="pl-rank ${r.correct ? "is-first" : "is-miss"}">${r.correct ? "Correct" : "Wrong"}</span></td>
    </tr>`).join("");
  const summary = done
    ? keyNumbers([
      { value: `${done.correct} / ${done.cases}`, label: "correct" },
      { value: `${done.covered.correct} / ${done.covered.cases}`, label: "answered from the documents" },
      { value: `${done.uncovered.correct} / ${done.uncovered.cases}`, label: "said “not covered” when it should" },
    ])
    : "";
  const progress = check.running
    ? loadingState(`Asking the model… ${check.results.length}${check.total ? ` of ${check.total}` : ""}`)
    : "";
  return sectionBlock({
    title: "Answers",
    meta: done ? `${escapeHtml(done.model)} · ${formatMs(done.ms)}` : "The full pipeline answers every question",
    body: `${summary}${progress}${check.error ? errorBox(check.error) : ""}
      ${rows ? `<div class="table-card"><table class="pl-results pl-answers">
        <thead><tr><th scope="col">Question</th><th scope="col">Expected</th><th scope="col">The model's answer</th><th scope="col" class="num"><span class="visually-hidden">Result</span></th></tr></thead>
        <tbody>${rows}</tbody></table></div>` : ""}
      <p class="sp-note">Correct = the answer contains the expected text (ignoring case, spaces and punctuation), or, for a question the documents do not cover, the model says so instead of guessing. The paper scores short answers by exact match; a sentence-long answer needs “contains” instead.</p>`,
  });
}

// ------------------------------------------------------------------ the vector heatmap

function drawHeatmap() {
  const canvas = plEl("pl-page").querySelector('[data-role="heatmap"]');
  const values = canvas && pl.vectors.get(Number(canvas.dataset.position))?.vector;
  if (!values) return;
  const context = canvas.getContext("2d");
  const side = Math.ceil(Math.sqrt(values.length));
  const cell = canvas.width / side;
  const scale = Math.max(...values.map(Math.abs)) || 1;
  const negative = [37, 99, 235];
  const positive = [234, 88, 12];
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  values.forEach((value, i) => {
    const strength = Math.pow(Math.min(1, Math.abs(value) / scale), 0.6);
    const color = (value < 0 ? negative : positive).map((c) => Math.round(255 + (c - 255) * strength));
    context.fillStyle = `rgb(${color.join(",")})`;
    context.fillRect((i % side) * cell, Math.floor(i / side) * cell, cell - 1, cell - 1);
  });
}

// ------------------------------------------------------------------ interaction

function casesForServer() {
  return pl.cases
    .filter((c) => c.question.trim())
    .map((c) => ({ question: c.question.trim(), source: c.source, page: c.source ? c.page || null : null, answer: c.source ? c.answer.trim() || null : null }));
}

async function runEvaluation() {
  const cases = casesForServer().filter((c) => c.source);
  if (!cases.length) {
    pl.evalError = "Fill in at least one question and the document that answers it.";
    renderPage();
    return;
  }
  pl.evaluating = true;
  pl.evalError = null;
  renderPipeline();
  try {
    pl.evaluation = await requestJson("/api/evaluation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cases }),
    });
  } catch (error) {
    pl.evalError = error.message;
  } finally {
    pl.evaluating = false;
    renderPipeline();
  }
}

/** Streams the answer check: each answered question appears as soon as the model is done with it. */
async function checkAnswers() {
  const cases = casesForServer();
  pl.answerCheck = { running: true, results: [], total: 0, done: null, error: null };
  pl.evalError = null;
  renderPage();
  try {
    const events = streamEvents("/api/evaluation/answers", { cases });
    for await (const event of events) {
      if (event.type === "answer") {
        pl.answerCheck.results.push(event);
        pl.answerCheck.total = event.total;
      } else if (event.type === "done") pl.answerCheck.done = event;
      else if (event.type === "error") throw new Error(event.message);
      if (plVisible() && pl.page === "evaluation") renderPage();
    }
  } catch (error) {
    pl.answerCheck.error = error.message;
  } finally {
    pl.answerCheck.running = false;
    if (plVisible() && pl.page === "evaluation") renderPage();
  }
}

function chooseDocument(source) {
  pl.source = source;
  delete pl.cursor.chunks;
  delete pl.cursor["parsing-sections"];
  delete pl.cursor["parsing-pages"];
  delete pl.cursor.document;
}

function handlePageClick(event) {
  const cite = event.target.closest(".cite");
  if (cite) {
    pl.cursor.answer = Number(cite.dataset.rank) - 1;
    renderPage();
    plEl("pl-page").querySelector(".md")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    return;
  }
  const target = event.target.closest("[data-action]");
  if (!target || target.disabled) return;
  const { action } = target.dataset;
  if (action === "overview") openOverview();
  else if (action === "open" && target.dataset.stage) openStage(target.dataset.stage);
  else if (action === "md-select" || action === "md-move") {
    const key = target.dataset.key;
    pl.cursor[key] = action === "md-select" ? Number(target.dataset.index) : (pl.cursor[key] ?? 0) + Number(target.dataset.step);
    if (key === "document") chooseDocument(plDocs()[pl.cursor.document]?.source ?? pl.source);
    renderPage();
  } else if (action === "tab") {
    pl.parsingTab = target.dataset.tab;
    renderPage();
  } else if (action === "upload") plEl("pl-file-input").click();
  else if (action === "paste") openTextDialog();
  else if (action === "focus-chat") els.question.focus();
  else if (action === "samples") loadSamples();
  else if (action === "view") showView(target.dataset.view);
  else if (action === "open-doc") {
    chooseDocument(target.dataset.source);
    openStage("parsing");
  } else if (action === "eval-add") {
    pl.cases.push({ question: "", source: currentSource(), page: null, answer: "" });
    saveCases();
    renderPage();
    plEl("pl-page").querySelector(`[data-field="question"][data-index="${pl.cases.length - 1}"]`)?.focus();
  } else if (action === "eval-remove") {
    pl.cases.splice(Number(target.dataset.index), 1);
    saveCases();
    renderPage();
  } else if (action === "eval-builtin") {
    pl.cases = pl.suggested.map((c) => ({ ...c, answer: c.answer ?? "" }));
    saveCases();
    renderPage();
  } else if (action === "eval-run") runEvaluation();
  else if (action === "eval-answers") checkAnswers();
}

function handlePageChange(event) {
  if (event.target.dataset.role === "doc") {
    chooseDocument(event.target.value);
    renderPage();
  }
}

/** Test questions are edited in place; the table is not redrawn while typing, so focus stays put. */
function handlePageInput(event) {
  const { field, index } = event.target.dataset;
  if (!field) return;
  const item = pl.cases[Number(index)];
  if (!item) return;
  if (field === "page") item.page = Number.parseInt(event.target.value, 10) || null;
  else if (field === "source") {
    item.source = event.target.value === NOT_COVERED ? null : event.target.value;
    renderPage(); // page and expected answer do not apply to a question the documents do not cover
  } else item[field] = event.target.value;
  saveCases();
}

function initPipeline() {
  const input = plEl("pl-file-input");
  const dropzone = plEl("pl-dropzone");
  input.addEventListener("change", () => addFiles(input.files).finally(() => { input.value = ""; }));
  dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("is-over");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-over"));
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-over");
    addFiles(event.dataTransfer.files);
  });
  plEl("pl-sample-button").addEventListener("click", (event) => {
    event.preventDefault(); // the button sits inside the upload label: do not open the file picker
    loadSamples();
  });
  plEl("pl-upload-more").addEventListener("click", () => input.click());
  plEl("pl-paste-text").addEventListener("click", openTextDialog);
  plEl("pl-doc").addEventListener("change", (event) => {
    chooseDocument(event.target.value);
    openStage("parsing");
  });
  plEl("pl-journey").addEventListener("click", (event) => {
    const node = event.target.closest(".pl-node");
    if (node) openStage(node.dataset.stage);
  });
  plEl("pl-continue").addEventListener("click", () => {
    const next = PL_STAGES.find((s) => !stageDone(s.id));
    openStage(next?.id ?? "retrieval");
    if (!next || next.id === "retrieval") els.question.focus(); // questions are asked in the chat
  });

  const page = plEl("pl-page");
  page.addEventListener("mousemove", showCurveTip);
  page.addEventListener("mouseout", hideCurveTip);
  page.addEventListener("click", handlePageClick);
  page.addEventListener("change", handlePageChange);
  page.addEventListener("input", handlePageInput);
}
