"use strict";

// Example questions, offered in the chat only while the sample notes are loaded (they are about those notes)
const SAMPLE_QUESTIONS = [
  "What is the difference between RLHF and DPO?",
  "Why is attention divided by the square root of d_k?",
  "When and where is the final exam?",
  "How do I sort a list in Python?",
];

const NOT_FOUND_PHRASES = ["This is not covered in the course notes", "Bu bilgi ders notlarında yok"];
// Muted, colour-blind friendly document colours for the embedding map
const PALETTE = ["#4f46e5", "#ea580c", "#0f766e", "#be185d", "#0284c7", "#65a30d", "#9333ea", "#a16207"];
const MAP = { width: 640, height: 440, pad: 32 };

const ICONS = {
  file: '<svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M3 6h18"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M18 6L6 18M6 6l12 12"/></svg>',
  fileAdded: '<svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M12 12v6M9 15h6"/></svg>',
  fileRemoved: '<svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M9 15h6"/></svg>',
  retry: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 15.5-6.2L21 8"/><path d="M21 3v5h-5"/></svg>',
  bot: '<img src="logo.png" alt="">',
  user: '<svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></svg>',
};

const $ = (id) => document.getElementById(id);
const els = {
  course: $("course"),
  crumbCourse: $("crumb-course"),
  navCount: $("nav-count"),
  navDocs: $("nav-docs"),
  statusDot: $("status-dot"),
  systemModel: $("system-model"),
  systemDetail: $("system-detail"),
  knowledgeView: $("view-knowledge"),
  kbTable: $("kb-table"),
  kbUpload: $("kb-upload"),
  fileInput: $("file-input"),
  openTextDialog: $("open-text-dialog"),
  notice: $("notice"),
  files: $("files"),
  filesEmpty: $("files-empty"),
  libraryMeta: $("library-meta"),
  clearButton: $("clear-button"),
  mapSvg: $("map-svg"),
  map: $("map"),
  mapTooltip: $("map-tooltip"),
  mapEmpty: $("map-empty"),
  legend: $("legend"),
  ragDot: $("rag-dot"),
  ragState: $("rag-state"),
  compare: $("compare"),
  newChat: $("new-chat"),
  chatLog: $("chat-log"),
  askForm: $("ask-form"),
  question: $("question"),
  askButton: $("ask-button"),
  textDialog: $("text-dialog"),
  textForm: $("text-form"),
  textName: $("text-name"),
  textToFile: $("text-to-file"),
  docText: $("doc-text"),
  cancelText: $("cancel-text"),
  textError: $("text-error"),
  composerAdd: $("composer-add"),
  composerMenu: $("composer-menu"),
  accessDialog: $("access-dialog"),
  accessForm: $("access-form"),
  accessCode: $("access-code"),
  accessError: $("access-error"),
  accessButton: $("access-button"),
};

const state = {
  status: null,
  points: [],
  pending: new Map(), // file name -> { status: "processing" | "failed", reason, size }
  lastHits: [],
  lastQuery: null,
  activeRank: null,
  freshSources: new Set(),
  controller: null,
  lastQuestion: "",
  conversationStarted: false,
  busy: false,
  session: { guest: false, authorized: true, can_remove: true }, // visitors through the share link are guests
};

// ------------------------------------------------------------------ helpers

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

function formatSize(bytes) {
  if (!bytes) return "–";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function formatAdded(epochSeconds) {
  if (!epochSeconds) return "–";
  const date = new Date(epochSeconds * 1000);
  const seconds = (Date.now() - date.getTime()) / 1000;
  if (seconds < 60) return "Just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  const time = date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return date.toDateString() === new Date().toDateString() ? `Today, ${time}` : date.toLocaleDateString();
}

function fileType(name) {
  const ext = name.split(".").pop().toLowerCase();
  return ["pdf", "md", "txt"].includes(ext) ? ext : "other";
}

function colorFor(source) {
  const docs = state.status ? state.status.documents.map((d) => d.source) : [];
  const index = docs.indexOf(source);
  return PALETTE[(index === -1 ? docs.length : index) % PALETTE.length];
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (response.status === 401 && url !== "/api/login") askForAccessCode();
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  }
  return body;
}

/** Reads a server-sent event stream from a POST request with a JSON body. */
function streamEvents(url, payload, signal) {
  return streamRequest(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

/** Reads a server-sent event stream: yields one parsed `data:` object at a time. */
async function* streamRequest(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    if (response.status === 401) askForAccessCode();
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of block.split("\n")) {
        if (line.startsWith("data: ")) yield JSON.parse(line.slice(6));
      }
    }
  }
}

// ------------------------------------------------------------------ markdown (small, safe subset)

function renderInline(text) {
  return text
    .replace(/^#{1,6}\s+/, "")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[(\d+(?:\s*[,;]\s*\d+)*)\]/g, (_, numbers) =>
      numbers
        .split(/\s*[,;]\s*/)
        .map((n) => `<button type="button" class="cite" data-rank="${n}" aria-label="Source ${n}">${n}</button>`)
        .join(""),
    );
}

/** Paragraphs, bullet and numbered lists, bold, code and [n] citations. Input is escaped first. */
function renderMarkdown(text) {
  let html = "";
  let paragraph = [];
  let list = null;
  const flushParagraph = () => {
    if (paragraph.length) html += `<p>${renderInline(paragraph.join(" "))}</p>`;
    paragraph = [];
  };
  const closeList = () => {
    if (list) html += `</${list}>`;
    list = null;
  };
  for (const raw of escapeHtml(text).split("\n")) {
    const line = raw.trim();
    const item = line.match(/^(?:([-*•])|\d+[.)])\s+(.*)$/);
    if (item) {
      flushParagraph();
      const tag = item[1] ? "ul" : "ol";
      if (list !== tag) {
        closeList();
        html += `<${tag}>`;
        list = tag;
      }
      html += `<li>${renderInline(item[2])}</li>`;
    } else if (!line) {
      flushParagraph();
      closeList();
    } else {
      closeList();
      paragraph.push(line);
    }
  }
  flushParagraph();
  closeList();
  return html;
}

function withCaret(html) {
  const caret = '<span class="caret" aria-hidden="true"></span>';
  return /<\/(p|li)>(<\/(ul|ol)>)?$/.test(html)
    ? html.replace(/(<\/(?:p|li)>)((?:<\/(?:ul|ol)>)?)$/, `${caret}$1$2`)
    : html + caret;
}

// ------------------------------------------------------------------ chat

function scrollChatToEnd() {
  els.chatLog.scrollTop = els.chatLog.scrollHeight;
}

function addMessage(role, html) {
  const message = document.createElement("div");
  message.className = `msg msg-${role}`;
  message.innerHTML = `
    <span class="avatar avatar-small avatar-${role}" aria-hidden="true">${role === "bot" ? ICONS.bot : ICONS.user}</span>
    <div class="msg-stack"><div class="bubble">${html}</div><span class="msg-meta">Just now</span></div>`;
  els.chatLog.appendChild(message);
  scrollChatToEnd();
  return message;
}

/** A change to the knowledge base, shown in the chat between messages: what changed, and a way to ask again. */
function addSystemNote({ icon, title, detail, action }) {
  const note = document.createElement("div");
  note.className = "system-note";
  note.setAttribute("role", "status");
  note.innerHTML = `
    <span class="system-note-icon" aria-hidden="true">${ICONS[icon]}</span>
    <span class="system-note-text"><b></b><small></small></span>`;
  note.querySelector("b").textContent = title;
  note.querySelector("small").textContent = detail;
  if (action) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "system-note-action";
    button.innerHTML = `${ICONS.retry}<span></span>`;
    button.querySelector("span").textContent = action.label;
    button.addEventListener("click", action.run);
    note.appendChild(button);
  }
  els.chatLog.appendChild(note);
  scrollChatToEnd();
}

function documentLinks(docs) {
  const names = docs.map((d) => `<span class="doc-link">${escapeHtml(d.source)}</span>`);
  if (names.length <= 3) return names.join(", ");
  return `${names.slice(0, 2).join(", ")} and ${docs.length - 2} more`;
}

/** The first message of a conversation describes what the assistant can see right now. */
function renderGreeting() {
  if (state.conversationStarted) return;
  els.chatLog.replaceChildren();
  const docs = state.status?.documents ?? [];
  const text = docs.length
    ? `<p>Hello! I'm ready to answer questions about your knowledge base. I have indexed ${documentLinks(docs)}.</p><p>Every answer cites the passages it is based on.</p>`
    : "<p>Hello! Upload your course materials and I'll answer questions about them, citing the exact passages I used.</p>";
  addMessage("bot", text).querySelector(".msg-meta").remove();

  const questions = suggestedQuestions();
  if (questions.length) {
    const list = document.createElement("div");
    list.className = "suggestions";
    for (const question of questions) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "suggestion";
      button.textContent = question;
      button.addEventListener("click", () => ask(question));
      list.appendChild(button);
    }
    els.chatLog.appendChild(list);
  }
}

function renderSourcesInto(container, hits) {
  container.className = "sources";
  container.innerHTML = `<p class="sources-title">${plural(hits.length, "source")}</p>`;
  for (const hit of hits) {
    const source = document.createElement("div");
    source.className = "source";
    source.dataset.rank = hit.rank;
    source.innerHTML = `
      <button type="button" class="source-row" aria-expanded="false">
        <span class="source-n">${hit.rank}</span>
        <span class="source-file">${escapeHtml(hit.source)}</span>
        <span class="source-page">p. ${hit.page}</span>
        <span class="source-score" title="${hit.relevance != null ? "Reranker relevance" : "Cosine similarity"}">${(hit.relevance ?? hit.score).toFixed(2)}</span>
      </button>
      <div class="source-text" hidden></div>`;
    source.querySelector(".source-text").textContent = hit.text;
    source.querySelector(".source-row").addEventListener("click", () => toggleSource(source));
    container.appendChild(source);
  }
}

function toggleSource(source, open) {
  const text = source.querySelector(".source-text");
  const show = open ?? text.hidden;
  text.hidden = !show;
  source.querySelector(".source-row").setAttribute("aria-expanded", String(show));
  source.classList.toggle("is-active", show);
}

function setAsking(asking) {
  els.askButton.classList.toggle("is-stop", asking);
  els.askButton.setAttribute("aria-label", asking ? "Stop" : "Send");
  els.askButton.disabled = !asking && !hasDocuments();
}

function hasDocuments() {
  return Boolean(state.status && state.status.documents.length);
}

async function ask(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question || state.controller || !hasDocuments()) return;

  state.conversationStarted = true;
  state.lastQuestion = question;
  els.chatLog.querySelector(".suggestions")?.remove();
  els.question.value = "";

  // The Pipeline page shows the latest question only, so only the newest answer links to it
  for (const link of els.chatLog.querySelectorAll(".pipeline-link")) link.remove();

  addMessage("user", `<p>${escapeHtml(question)}</p>`);
  const message = addMessage("bot", '<span class="typing" aria-label="Thinking"><span></span><span></span><span></span></span>');
  const stack = message.querySelector(".msg-stack");
  const bubble = message.querySelector(".bubble");
  const meta = message.querySelector(".msg-meta");
  const answer = document.createElement("div");
  const sources = document.createElement("div");
  const pipelineLink = document.createElement("button");
  pipelineLink.type = "button";
  pipelineLink.className = "pipeline-link";
  pipelineLink.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/><path d="M6 8.5V12a3 3 0 0 0 3 3h6.5"/></svg>See how this answer was made';
  pipelineLink.addEventListener("click", () => openPipelineStage("retrieval"));
  stack.insertBefore(pipelineLink, meta);

  const controller = new AbortController();
  state.controller = controller;
  setAsking(true);

  const compare = els.compare.checked;
  pipelineRunStarted(question, compare);
  let runError = null;
  let rag = "";
  let plain = "";
  let compareText = null;
  let searchMs = 0;

  const showAnswer = (streaming) => {
    answer.innerHTML = streaming ? withCaret(renderMarkdown(rag)) : renderMarkdown(rag);
    const trimmed = rag.trim();
    bubble.classList.toggle("is-not-found", !streaming && NOT_FOUND_PHRASES.some((p) => trimmed.startsWith(p)));
  };
  const showPlain = (streaming) => {
    compareText.innerHTML = streaming ? withCaret(renderMarkdown(plain)) : renderMarkdown(plain);
  };
  const finishPlain = () => {
    showPlain(false);
    const block = compareText.parentElement;
    if (compareText.scrollHeight <= compareText.clientHeight + 4) {
      block.classList.remove("is-clamped"); // short enough to show in full
      return;
    }
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "compare-toggle";
    toggle.textContent = "Show more";
    toggle.addEventListener("click", () => {
      const clamped = block.classList.toggle("is-clamped");
      toggle.textContent = clamped ? "Show more" : "Show less";
    });
    block.appendChild(toggle);
  };

  try {
    for await (const event of streamEvents("/api/ask", { question, compare }, controller.signal)) {
      pipelineRunEvent(event); // the stage-by-stage details are shown on the Pipeline page
      if (event.type === "sources") {
        searchMs = event.search_ms;
        state.lastHits = event.hits;
        state.lastQuery = event.query_point;
        renderMap();
        renderSourcesInto(sources, event.hits);
      } else if (event.type === "rag") {
        if (!rag) bubble.replaceChildren(answer, sources);
        rag += event.delta;
        showAnswer(true);
      } else if (event.type === "plain") {
        if (!compareText) {
          showAnswer(false);
          const block = document.createElement("div");
          block.className = "compare-block is-clamped";
          block.innerHTML = '<p class="compare-label">Same model without your documents</p><div class="compare-text"></div>';
          compareText = block.querySelector(".compare-text");
          stack.insertBefore(block, pipelineLink);
        }
        plain += event.delta;
        showPlain(true);
      } else if (event.type === "done") {
        showAnswer(false);
        if (compareText) finishPlain();
        if (NOT_FOUND_PHRASES.some((p) => rag.trim().startsWith(p))) stack.insertBefore(missingInfoHint(), pipelineLink);
        const parts = [`retrieval ${searchMs} ms`, `answer ${event.rag_s.toFixed(1)} s`];
        if (event.plain_s !== undefined) parts.push(`without documents ${event.plain_s.toFixed(1)} s`);
        meta.textContent = parts.join(" · ");
      } else if (event.type === "error") {
        throw new Error(event.message);
      }
      scrollChatToEnd();
    }
  } catch (error) {
    runError = error;
    if (error.name === "AbortError") {
      if (rag) showAnswer(false);
      if (compareText) finishPlain();
      meta.textContent = "Stopped";
    } else {
      bubble.innerHTML = `<p>${escapeHtml(error.message)}</p>`;
      meta.textContent = "Error";
    }
  } finally {
    state.controller = null;
    setAsking(false);
    pipelineRunEnded(runError);
    if (hasDocuments()) els.question.focus(); // ready for the follow-up question
  }
}

/** Under a "not covered" answer: add the missing document without leaving the chat. */
function missingInfoHint() {
  const hint = document.createElement("div");
  hint.className = "answer-hint";
  hint.innerHTML = "<span>Not in your documents yet. Add it, then ask again:</span>";
  for (const [label, run] of [["Paste text", openTextDialog], ["Upload a file", () => els.fileInput.click()]]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", run);
    hint.appendChild(button);
  }
  return hint;
}

// ------------------------------------------------------------------ adding from the chat

function toggleComposerMenu(open) {
  const show = open ?? els.composerMenu.hidden;
  els.composerMenu.hidden = !show;
  els.composerAdd.setAttribute("aria-expanded", String(show));
  if (show) els.composerMenu.querySelector("button").focus();
}

const NOTE_TITLE_CHARS = 40;

/**
 * A readable name for pasted text, from its first words: "Final exam announcement" -> "Final exam announcement.txt".
 * Cut at a word boundary, and numbered when the name is taken ("… (2).txt"), so a new note never
 * silently replaces an earlier one that starts the same way.
 */
function nameFromText(text) {
  const firstLine = text.trim().split("\n")[0].replace(/[\\/:*?"<>|#%]+/g, " ").replace(/\s+/g, " ").trim();
  let title = firstLine.length > NOTE_TITLE_CHARS
    ? firstLine.slice(0, NOTE_TITLE_CHARS + 1).replace(/\s+\S*$/, "") || firstLine.slice(0, NOTE_TITLE_CHARS)
    : firstLine;
  title = title.replace(/[.\s]+$/, "") || "Note";
  const taken = new Set((state.status?.documents ?? []).map((d) => d.source.toLowerCase()));
  let name = `${title}.txt`;
  for (let n = 2; taken.has(name.toLowerCase()); n += 1) name = `${title} (${n}).txt`;
  return name;
}

function showTextName() {
  els.textName.textContent = nameFromText(els.docText.value);
}

function openTextDialog() {
  showTextName();
  els.textError.hidden = true;
  els.textDialog.showModal();
  els.docText.focus();
}

// ------------------------------------------------------------------ knowledge base

function renderStatus() {
  const status = state.status;
  const docs = status.documents;

  els.course.textContent = status.course;
  els.crumbCourse.textContent = status.course;
  document.title = `${status.course} · Glassbox RAG`;
  els.statusDot.classList.add("is-ok");
  els.systemModel.textContent = status.chat_model;
  els.systemDetail.textContent = state.session.guest
    ? `${status.embed_model} · shared by the presenter`
    : `${status.embed_model} · runs locally`;
  els.navCount.textContent = docs.length || "";
  for (const element of document.querySelectorAll("[data-bind]")) {
    const value = status[element.dataset.bind];
    if (value !== undefined) element.textContent = value;
  }

  els.navDocs.replaceChildren();
  if (!docs.length) els.navDocs.innerHTML = '<li class="nav-docs-empty">No documents yet</li>';
  for (const doc of docs) {
    const item = document.createElement("li");
    item.textContent = doc.source;
    item.title = doc.source;
    els.navDocs.appendChild(item);
  }

  els.ragDot.classList.toggle("is-ok", docs.length > 0);
  els.ragState.textContent = docs.length ? `RAG active · ${plural(docs.length, "document")}` : "Waiting for documents";
  els.question.disabled = !docs.length;
  els.question.placeholder = docs.length ? "Ask a question about your documents…" : "Upload documents to start asking…";
  if (!state.controller) els.askButton.disabled = !docs.length;

  els.libraryMeta.textContent = docs.length ? `${plural(docs.length, "document")} · ${plural(status.chunks, "chunk")} in the index` : "";
  els.clearButton.hidden = !docs.length || !state.session.can_remove;
  renderFiles();
  renderGreeting();
  renderPipeline();
}

function renderFiles() {
  const docs = state.status?.documents ?? [];
  const indexed = new Set(docs.map((d) => d.source));
  const rows = [
    ...[...state.pending].filter(([name]) => !indexed.has(name)).map(([name, p]) => ({ source: name, ...p })),
    ...[...docs].reverse().map((d) => ({ ...d, status: "indexed" })),
  ];

  els.files.replaceChildren();
  els.filesEmpty.hidden = rows.length > 0;
  for (const row of rows) {
    const tr = document.createElement("tr");
    const badge = {
      indexed: '<span class="badge badge-ok">Indexed</span>',
      processing: '<span class="badge badge-warn">Processing</span>',
      failed: '<span class="badge badge-err">Failed</span>',
    }[row.status];
    tr.innerHTML = `
      <td>
        <span class="file-name">
          <span class="file-icon" data-type="${fileType(row.source)}">${ICONS.file}</span>
          <span class="file-title"><b></b>${row.reason ? "<small></small>" : ""}</span>
          ${row.sample ? '<span class="badge badge-neutral">Sample</span>' : ""}
        </span>
      </td>
      <td>${badge}</td>
      <td class="added">${row.status === "indexed" ? formatAdded(row.added_at) : "–"}</td>
      <td class="num">${row.chunks ?? "–"}</td>
      <td class="num">${formatSize(row.size)}</td>
      <td class="num"></td>`;
    tr.querySelector(".file-title b").textContent = row.source;
    tr.querySelector(".file-title b").title = row.source;
    if (row.reason) tr.querySelector(".file-title small").textContent = row.reason;

    // Guests can dismiss their own failed uploads, but only the presenter removes indexed documents
    if (row.status === "failed" || (row.status === "indexed" && state.session.can_remove)) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "row-action";
      button.innerHTML = row.status === "failed" ? ICONS.x : ICONS.trash;
      button.title = row.status === "failed" ? "Dismiss" : "Remove from the knowledge base";
      button.setAttribute("aria-label", `${button.title}: ${row.source}`);
      button.addEventListener("click", () =>
        row.status === "failed" ? dismissFailed(row.source) : removeDocument(row.source),
      );
      tr.lastElementChild.appendChild(button);
    }
    els.files.appendChild(tr);
  }
}

function showNotice(message, kind = "ok") {
  for (const notice of [els.notice, document.getElementById("pl-notice")]) {
    notice.hidden = false;
    notice.dataset.kind = kind;
    notice.textContent = message;
  }
}

async function refreshStatus(status) {
  state.status = status ?? (await requestJson("/api/status"));
  // Earlier answers point at chunk positions that may no longer exist on the map
  state.lastHits = [];
  state.lastQuery = null;
  pipelineLibraryChanged();
  renderStatus();
  await loadMap();
}

/** A note in the chat after adding documents. Pasted notes are quoted, since they have no meaningful file name. */
function announceAdded(names, notes = false) {
  if (!state.conversationStarted || !names.length) return;
  const title = notes ? "Note added" : names.length === 1 ? "Document added" : `${names.length} documents added`;
  const what = notes
    ? `“${names[0].replace(/\.txt$/i, "")}”`
    : names.length <= 2 ? names.join(", ") : `${names.slice(0, 2).join(", ")} and ${names.length - 2} more`;
  addSystemNote({ icon: "fileAdded", title, detail: `${what} · The model was not retrained.`, action: askAgainAction() });
}

function askAgainAction() {
  return state.lastQuestion ? { label: "Ask again", run: () => ask(state.lastQuestion) } : null;
}

async function runLibraryAction(action) {
  if (state.busy) return;
  state.busy = true;
  for (const zone of document.querySelectorAll(".dropzone")) zone.classList.add("is-busy");
  try {
    await action();
  } catch (error) {
    showNotice(error.message, "error");
  } finally {
    state.busy = false;
    for (const zone of document.querySelectorAll(".dropzone")) zone.classList.remove("is-busy");
  }
}

/** Adds files one at a time; `note` marks text pasted by the user, which is announced by its content. */
async function addFiles(fileList, { note = false } = {}) {
  const files = [...fileList];
  if (!files.length) return;
  els.fileInput.value = "";
  await runLibraryAction(async () => {
    for (const file of files) state.pending.set(file.name, { status: "processing", size: file.size });
    renderFiles();

    const added = [];
    const failed = [];
    for (const file of files) {
      pipelineIndexingStarted(file.name);
      try {
        let result = null;
        const events = streamRequest("/api/documents/file/stream", {
          method: "POST",
          headers: { "X-Filename": encodeURIComponent(file.name) },
          body: file,
        });
        for await (const event of events) {
          if (event.type === "stage") pipelineIndexingStage(event);
          else if (event.type === "done") result = event;
          else if (event.type === "error") throw new Error(event.message);
        }
        if (!result) throw new Error("The upload stopped before it finished.");
        for (const skipped of result.skipped) {
          state.pending.set(skipped.source, { status: "failed", reason: skipped.reason, size: file.size });
          failed.push(`${skipped.source}: ${skipped.reason}`);
        }
        if (result.added.length) {
          state.pending.delete(file.name);
          added.push(file.name);
          state.freshSources.add(file.name);
        }
        state.status = result.status;
        renderStatus();
      } catch (error) {
        const reason = error.message.replace(/\.$/, "");
        state.pending.set(file.name, { status: "failed", reason, size: file.size });
        failed.push(`${file.name}: ${reason}`);
        renderFiles();
      } finally {
        pipelineIndexingEnded();
      }
    }
    pipelineDocumentsAdded(added);
    await refreshStatus(state.status);
    if (failed.length) showNotice(`Could not add ${failed.join("; ")}.`, "error");
    else showNotice(`${plural(added.length, note ? "note" : "document")} indexed. The model was not retrained; only the index changed.`);
    announceAdded(added, note);
  });
}

function dismissFailed(name) {
  state.pending.delete(name);
  renderFiles();
}

/** Pasted text becomes a .txt file and is added like an upload, so the Prepare stages light up for it too. */
async function addText(event) {
  event.preventDefault();
  const text = els.docText.value.trim();
  const name = nameFromText(text);
  if (!text) {
    els.textError.textContent = "There is no text to add.";
    els.textError.hidden = false;
    return;
  }
  els.textDialog.close();
  await addFiles([new File([text], name, { type: "text/plain" })], { note: true });
}

async function loadSamples() {
  await runLibraryAction(async () => {
    const result = await requestJson("/api/documents/sample", { method: "POST" });
    result.added.forEach((a) => state.freshSources.add(a.source));
    await refreshStatus(result.status);
    showNotice(`${plural(result.added.length, "sample document")} indexed. Try a suggested question in the chat.`);
  });
}

async function removeDocument(source) {
  await runLibraryAction(async () => {
    const result = await requestJson(`/api/documents/${encodeURIComponent(source)}`, { method: "DELETE" });
    await refreshStatus(result.status);
    showNotice(`${source} was removed from the knowledge base.`);
    if (state.conversationStarted) {
      addSystemNote({
        icon: "fileRemoved",
        title: "Document removed",
        detail: `${source} · The next answer no longer uses it.`,
        action: askAgainAction(),
      });
    }
  });
}

async function clearLibrary() {
  await runLibraryAction(async () => {
    const status = await requestJson("/api/documents", { method: "DELETE" });
    state.pending.clear();
    await refreshStatus(status);
    showNotice("The knowledge base is empty.");
  });
}

// ------------------------------------------------------------------ embedding map

function svg(tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
}

async function loadMap() {
  state.points = await requestJson("/api/map");
  renderMap();
  renderLegend();
}

function renderMap() {
  const points = state.points;
  els.mapSvg.replaceChildren();
  els.mapEmpty.hidden = points.length > 0;
  if (!points.length) return;

  const all = state.lastQuery ? [...points, state.lastQuery] : points;
  const xs = all.map((p) => p.x);
  const ys = all.map((p) => p.y);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const sx = (x) => MAP.pad + ((x - minX) / (maxX - minX || 1)) * (MAP.width - 2 * MAP.pad);
  const sy = (y) => MAP.height - MAP.pad - ((y - minY) / (maxY - minY || 1)) * (MAP.height - 2 * MAP.pad);

  const hits = state.lastHits.filter((h) => points[h.position]);
  const hitPositions = new Set(hits.map((h) => h.position));
  const query = state.lastQuery ? { x: sx(state.lastQuery.x), y: sy(state.lastQuery.y) } : null;

  if (query) {
    for (const hit of hits) {
      const p = points[hit.position];
      els.mapSvg.appendChild(svg("line", { class: "link", x1: query.x, y1: query.y, x2: sx(p.x), y2: sy(p.y) }));
    }
  }
  points.forEach((p, index) => {
    const classes = ["point"];
    if (hitPositions.size && !hitPositions.has(index)) classes.push("is-dim");
    if (state.freshSources.has(p.source)) classes.push("is-new");
    els.mapSvg.appendChild(svg("circle", {
      class: classes.join(" "), cx: sx(p.x), cy: sy(p.y), r: 5, fill: colorFor(p.source), "data-index": index,
    }));
  });
  for (const hit of hits) {
    const p = points[hit.position];
    els.mapSvg.appendChild(svg("circle", {
      class: `hit-ring${hit.rank === state.activeRank ? " is-active" : ""}`, cx: sx(p.x), cy: sy(p.y), r: 10,
    }));
  }
  if (query) {
    els.mapSvg.appendChild(svg("rect", {
      class: "query", x: query.x - 4.5, y: query.y - 4.5, width: 9, height: 9, transform: `rotate(45 ${query.x} ${query.y})`,
    }));
    const label = svg("text", { class: "query-label", x: query.x + 11, y: query.y - 9 });
    label.textContent = "question";
    els.mapSvg.appendChild(label);
  }
  state.freshSources.clear();
}

function renderLegend() {
  els.legend.replaceChildren();
  for (const doc of state.status?.documents ?? []) {
    const entry = document.createElement("span");
    entry.innerHTML = `<i style="background:${colorFor(doc.source)}"></i>`;
    entry.append(doc.source);
    els.legend.appendChild(entry);
  }
}

function showTooltip(event) {
  const target = event.target.closest(".point");
  if (!target) {
    els.mapTooltip.hidden = true;
    return;
  }
  const point = state.points[Number(target.dataset.index)];
  els.mapTooltip.replaceChildren();
  const title = document.createElement("b");
  title.textContent = `${point.source} · p. ${point.page}`;
  els.mapTooltip.append(title, `${point.preview}…`);
  const box = els.map.getBoundingClientRect();
  const x = event.clientX - box.left;
  const y = event.clientY - box.top;
  els.mapTooltip.hidden = false;
  els.mapTooltip.style.left = `${x > box.width - 300 ? x - els.mapTooltip.offsetWidth - 12 : x + 12}px`;
  els.mapTooltip.style.top = `${y + 12}px`;
}

// ------------------------------------------------------------------ access code (visitors via share link)

function askForAccessCode() {
  if (els.accessDialog.open) return;
  els.accessError.hidden = true;
  els.accessDialog.showModal();
  els.accessCode.focus();
}

async function submitAccessCode(event) {
  event.preventDefault();
  els.accessButton.disabled = true;
  try {
    await requestJson("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: els.accessCode.value }),
    });
    els.accessDialog.close();
    await start();
  } catch (error) {
    els.accessError.textContent = error.message;
    els.accessError.hidden = false;
    els.accessCode.select();
  } finally {
    els.accessButton.disabled = false;
  }
}

// ------------------------------------------------------------------ views

function showView(name) {
  for (const button of document.querySelectorAll(".nav-item[data-view]")) {
    button.classList.toggle("is-active", button.dataset.view === name);
  }
  for (const view of document.querySelectorAll(".view")) {
    view.hidden = view.id !== `view-${name}`;
  }
  if (name === "map") renderMap();
  if (name === "pipeline") renderPipeline();
}

// ------------------------------------------------------------------ wiring

function bindEvents() {
  for (const button of document.querySelectorAll(".nav-item[data-view]")) {
    button.addEventListener("click", () => showView(button.dataset.view));
  }
  initPipeline();

  els.askForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.controller) state.controller.abort();
    else ask(els.question.value);
  });

  els.chatLog.addEventListener("click", (event) => {
    const cite = event.target.closest(".cite");
    if (!cite) return;
    const message = cite.closest(".msg");
    const source = message?.querySelector(`.source[data-rank="${cite.dataset.rank}"]`);
    if (!source) return;
    for (const other of message.querySelectorAll(".source")) toggleSource(other, other === source);
    source.scrollIntoView({ behavior: "smooth", block: "nearest" });
    state.activeRank = Number(cite.dataset.rank);
    renderMap();
  });

  els.newChat.addEventListener("click", () => {
    state.controller?.abort();
    state.conversationStarted = false;
    state.lastQuestion = "";
    renderGreeting();
  });

  for (const link of document.querySelectorAll("[data-view-link]")) {
    link.addEventListener("click", () => showView(link.dataset.viewLink));
  }
  els.kbUpload.addEventListener("click", () => els.fileInput.click());
  els.clearButton.addEventListener("click", clearLibrary);
  els.openTextDialog.addEventListener("click", openTextDialog);
  els.docText.addEventListener("input", showTextName);
  els.textToFile.addEventListener("click", () => {
    els.textDialog.close();
    els.fileInput.click();
  });

  els.composerAdd.addEventListener("click", () => toggleComposerMenu());
  els.composerMenu.addEventListener("click", (event) => {
    const item = event.target.closest("[data-add]");
    if (!item) return;
    toggleComposerMenu(false);
    if (item.dataset.add === "file") els.fileInput.click();
    else openTextDialog();
  });
  document.addEventListener("click", (event) => {
    if (!els.composerMenu.hidden && !event.target.closest("#composer-menu, #composer-add")) toggleComposerMenu(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || els.composerMenu.hidden) return;
    toggleComposerMenu(false);
    els.composerAdd.focus();
  });
  els.cancelText.addEventListener("click", () => els.textDialog.close());
  els.textForm.addEventListener("submit", addText);

  els.fileInput.addEventListener("change", () => addFiles(els.fileInput.files));
  // No separate drop box here: files dropped anywhere on the Knowledge base page are added
  els.knowledgeView.addEventListener("dragover", (event) => {
    event.preventDefault();
    els.kbTable.classList.add("is-over");
  });
  els.knowledgeView.addEventListener("dragleave", (event) => {
    if (!els.knowledgeView.contains(event.relatedTarget)) els.kbTable.classList.remove("is-over");
  });
  els.knowledgeView.addEventListener("drop", (event) => {
    event.preventDefault();
    els.kbTable.classList.remove("is-over");
    addFiles(event.dataTransfer.files);
  });

  els.mapSvg.addEventListener("mousemove", showTooltip);
  els.mapSvg.addEventListener("mouseleave", () => { els.mapTooltip.hidden = true; });

  els.accessForm.addEventListener("submit", submitAccessCode);
  // The code dialog cannot be dismissed with Escape: nothing works without the code
  els.accessDialog.addEventListener("cancel", (event) => event.preventDefault());

  // Keep "Added" times fresh ("Just now" → "3 min ago")
  setInterval(() => { if (state.status) renderFiles(); }, 30_000);}

async function start() {
  state.session = await requestJson("/api/session");
  if (!state.session.authorized) {
    askForAccessCode();
    return;
  }
  await refreshStatus();
}

async function init() {
  bindEvents();
  try {
    await start();
  } catch (error) {
    if (els.accessDialog.open) return;
    els.statusDot.classList.add("is-err");
    els.systemModel.textContent = "Server unreachable";
    els.systemDetail.textContent = "Start it with baslat.bat";
  }
}

init();
