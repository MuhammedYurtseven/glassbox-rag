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
  bot: '<svg viewBox="0 0 24 24"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/></svg>',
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
  dropzone: $("dropzone"),
  fileInput: $("file-input"),
  sampleButton: $("sample-button"),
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
  docName: $("doc-name"),
  docText: $("doc-text"),
  cancelText: $("cancel-text"),
  addTextButton: $("add-text-button"),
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

/** Reads a server-sent event stream from a POST request. */
async function* streamEvents(url, payload, signal) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) {
    if (response.status === 401) askForAccessCode();
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Could not send the question.");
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

function addSystemNote(html, action) {
  const note = document.createElement("div");
  note.className = "system-note";
  note.innerHTML = `<span>${html}</span>`;
  if (action) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = action.label;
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
    : "<p>Hello! Upload your course materials on the left and I'll answer questions about them, citing the exact passages I used.</p>";
  addMessage("bot", text).querySelector(".msg-meta").remove();

  if (docs.some((d) => d.sample)) {
    const list = document.createElement("div");
    list.className = "suggestions";
    for (const question of SAMPLE_QUESTIONS) {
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

  // Only the newest answer keeps its pipeline trace open
  for (const open of els.chatLog.querySelectorAll(".trace.is-open")) open.querySelector(".trace-head").click();

  addMessage("user", `<p>${escapeHtml(question)}</p>`);
  const message = addMessage("bot", '<span class="typing" aria-label="Thinking"><span></span><span></span><span></span></span>');
  const stack = message.querySelector(".msg-stack");
  const bubble = message.querySelector(".bubble");
  const meta = message.querySelector(".msg-meta");
  const answer = document.createElement("div");
  const sources = document.createElement("div");
  const trace = createTrace();
  stack.insertBefore(trace.el, bubble);
  let retrievalMs = 0;
  let candidateTexts = new Map(); // chunk position -> text, for the rerank step

  const controller = new AbortController();
  state.controller = controller;
  setAsking(true);

  const compare = els.compare.checked;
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
      if (event.type === "embedding") {
        retrievalMs += event.ms;
        trace.complete(0, event.ms, embeddingDetail(event));
      } else if (event.type === "candidates") {
        retrievalMs += event.ms;
        candidateTexts = new Map(event.hits.map((h) => [h.position, h.text]));
        trace.complete(1, event.ms, candidatesDetail(event));
      } else if (event.type === "reranked") {
        retrievalMs += event.ms;
        trace.complete(2, event.ms, rerankDetail(event, candidateTexts));
      } else if (event.type === "prompt") {
        trace.complete(3, null, promptDetail(event));
      } else if (event.type === "sources") {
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
          stack.insertBefore(block, meta);
        }
        plain += event.delta;
        showPlain(true);
      } else if (event.type === "done") {
        showAnswer(false);
        if (compareText) finishPlain();
        trace.complete(4, event.rag_s * 1000, generationDetail(event));
        trace.setPromptTokens(event.prompt_tokens);
        trace.finish(`retrieval ${formatMs(retrievalMs)} · answer ${event.rag_s.toFixed(1)} s`);
        const parts = [`retrieval ${searchMs} ms`, `answer ${event.rag_s.toFixed(1)} s`];
        if (event.plain_s !== undefined) parts.push(`without documents ${event.plain_s.toFixed(1)} s`);
        meta.textContent = parts.join(" · ");
      } else if (event.type === "error") {
        throw new Error(event.message);
      }
      scrollChatToEnd();
    }
  } catch (error) {
    trace.stop();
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
    if (hasDocuments()) els.question.focus();
  }
}

// ------------------------------------------------------------------ pipeline trace

const TRACE_STEPS = ["Embed the question", "Vector search", "Rerank", "Build the prompt", "Generate the answer"];

function formatMs(ms) {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** The "How this answer was made" timeline; each step fills in as its event arrives. */
function createTrace() {
  const el = document.createElement("div");
  el.className = "trace is-open";
  el.innerHTML = `
    <button type="button" class="trace-head" aria-expanded="true">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg>
      <span>How this answer was made</span>
      <span class="trace-summary"></span>
      <svg class="trace-chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>
    </button>
    <ol class="trace-steps">
      ${TRACE_STEPS.map((name, i) => `
        <li class="trace-step" data-state="${i === 0 ? "running" : "pending"}">
          <span class="trace-dot" aria-hidden="true"></span>
          <div class="trace-body">
            <div class="trace-row"><span class="trace-name">${name}</span><span class="trace-ms"></span></div>
            <div class="trace-detail"></div>
          </div>
        </li>`).join("")}
    </ol>`;
  const steps = [...el.querySelectorAll(".trace-step")];
  const head = el.querySelector(".trace-head");
  head.addEventListener("click", () => head.setAttribute("aria-expanded", String(el.classList.toggle("is-open"))));
  el.addEventListener("click", (event) => {
    const more = event.target.closest(".trace-more");
    if (more) {
      const list = more.previousElementSibling;
      const collapsed = list.dataset.collapsed === "true";
      list.dataset.collapsed = String(!collapsed);
      more.textContent = collapsed ? "Show fewer" : `Show all ${list.children.length} candidates`;
      return;
    }
    const link = event.target.closest(".trace-link");
    if (!link) return;
    const prompt = link.nextElementSibling;
    prompt.hidden = !prompt.hidden;
    link.textContent = prompt.hidden ? "View the full prompt" : "Hide the prompt";
  });

  return {
    el,
    complete(index, ms, html) {
      const step = steps[index];
      step.dataset.state = "done";
      if (ms !== null && ms !== undefined) step.querySelector(".trace-ms").textContent = formatMs(ms);
      if (html) step.querySelector(".trace-detail").innerHTML = html;
      const next = steps[index + 1];
      if (next && next.dataset.state === "pending") next.dataset.state = "running";
    },
    setPromptTokens(tokens) {
      const target = el.querySelector(".prompt-tokens");
      if (target && tokens) target.textContent = `${tokens.toLocaleString()} tokens (counted by the model)`;
    },
    stop() {
      for (const step of steps) if (step.dataset.state === "running") step.dataset.state = "pending";
    },
    finish(summary) {
      el.querySelector(".trace-summary").textContent = summary;
    },
  };
}

function bar(fraction) {
  return `<span class="tl-bar"><i style="width:${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%"></i></span>`;
}

function snippet(text, length = 90) {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > length ? `${flat.slice(0, length).trimEnd()}…` : flat;
}

/**
 * One retrieved chunk in the trace. The first words of the chunk identify it (several chunks often
 * come from the same file); clicking opens the full text and an explanation of its scores.
 */
function chunkItem({ rank, text, source, page, score, scoreTitle, badge = "", explanation }) {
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
          ${badge}
        </summary>
        <div class="chunk-body">
          <p class="chunk-explanation">${explanation}</p>
          <blockquote class="chunk-text">${escapeHtml(text)}</blockquote>
        </div>
      </details>
    </li>`;
}

function embeddingDetail(event) {
  const preview = event.preview.map((v) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3)).join(", ");
  return `<p><code>${escapeHtml(event.model)}</code> turned the question into a ${event.dimensions}-dimensional vector.</p>
    <code class="trace-vector">[${preview}, …]</code>`;
}

const SHOWN_CANDIDATES = 5;

function candidatesDetail(event) {
  const rows = event.hits.map((h) => chunkItem({
    rank: h.rank,
    text: h.text,
    source: h.source,
    page: h.page,
    score: h.score,
    scoreTitle: "Cosine similarity",
    explanation: `Cosine similarity <b>${h.score.toFixed(2)}</b> between the question vector and this chunk's vector `
      + "(1 = pointing the same way, 0 = unrelated). Fast, because every chunk was embedded once in advance.",
  }));
  const hidden = rows.length - SHOWN_CANDIDATES;
  return `<p>Compared the question vector with all ${plural(event.searched, "chunk")} by cosine similarity; the ${event.hits.length} closest become candidates. Click a row to read it.</p>
    <ul class="trace-list" data-collapsed="true">${rows.join("")}</ul>
    ${hidden > 0 ? `<button type="button" class="trace-link trace-more" data-more="${hidden}">Show all ${event.hits.length} candidates</button>` : ""}`;
}

function movement(item) {
  if (item.vector_rank === item.rank) return '<span class="tl-move is-same">= same</span>';
  const up = item.vector_rank > item.rank;
  return `<span class="tl-move ${up ? "is-up" : "is-down"}">${up ? "↑" : "↓"} from #${item.vector_rank}</span>`;
}

function rerankItem(item, texts) {
  const verdict = item.vector_rank === item.rank
    ? "It keeps its place."
    : item.vector_rank > item.rank
      ? `It moves <b>up ${item.vector_rank - item.rank}</b> place${item.vector_rank - item.rank === 1 ? "" : "s"}: read together with the question, it answers it better than its vector suggested.`
      : `It moves <b>down ${item.rank - item.vector_rank}</b> place${item.rank - item.vector_rank === 1 ? "" : "s"}: it shares words with the question but answers it less well.`;
  return chunkItem({
    rank: item.rank,
    text: texts.get(item.position) ?? "",
    source: item.source,
    page: item.page,
    score: item.relevance,
    scoreTitle: "Cross-encoder relevance",
    badge: movement(item),
    explanation: `Vector search: cosine <b>${item.cosine.toFixed(2)}</b>, rank #${item.vector_rank} → `
      + `cross-encoder: relevance <b>${item.relevance.toFixed(2)}</b>, rank #${item.rank}. ${verdict}`,
  });
}

function rerankDetail(event, texts) {
  if (!event.model) {
    return `<p>Reranking is off, so the vector-search order is kept and the top ${event.kept} go to the model.</p>`;
  }
  if (event.skipped) {
    return `<p><b>Skipped.</b> ${escapeHtml(event.skipped)} The multilingual vector search (bge-m3) still works; its top ${event.kept} go to the model.</p>`;
  }
  const kept = event.ranking.slice(0, event.kept).map((r) => rerankItem(r, texts));
  const dropped = event.ranking
    .filter((r) => r.vector_rank <= event.kept && r.rank > event.kept)
    .map((r) => rerankItem(r, texts));
  return `<p><code>${escapeHtml(event.model.split("/").pop())}</code> reads the question and each candidate <i>together</i> and scores how well the chunk answers it (0–1). Slower than vector search, so it only re-orders the ${event.ranking.length} candidates; the top ${event.kept} go to the model.</p>
    <ul class="trace-list">${kept.join("")}</ul>
    ${dropped.length ? `<p class="trace-dropped">Dropped from the vector top ${event.kept}:</p><ul class="trace-list is-dropped">${dropped.join("")}</ul>` : ""}`;
}

function promptDetail(event) {
  const text = event.messages.map((m) => `### ${m.role}\n${m.content}`).join("\n\n");
  return `<p>The rules, ${plural(event.chunks, "numbered chunk")} and the question: <span class="prompt-tokens">about ${event.approx_tokens.toLocaleString()} tokens</span>.</p>
    <button type="button" class="trace-link">View the full prompt</button>
    <pre class="trace-prompt" hidden>${escapeHtml(text)}</pre>`;
}

function generationDetail(event) {
  const parts = [`<code>${escapeHtml(event.model)}</code> wrote the answer`];
  if (event.output_tokens) parts.push(`${event.output_tokens} tokens at ${event.tokens_per_s} tokens/s`);
  const first = event.first_token_s != null ? `; the first token appeared after ${event.first_token_s} s` : "";
  return `<p>${parts.join(": ")}${first}.</p>`;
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
  els.notice.hidden = false;
  els.notice.dataset.kind = kind;
  els.notice.textContent = message;
}

async function refreshStatus(status) {
  state.status = status ?? (await requestJson("/api/status"));
  // Earlier answers point at chunk positions that may no longer exist on the map
  state.lastHits = [];
  state.lastQuery = null;
  renderStatus();
  await loadMap();
}

function announceAdded(names) {
  if (!state.conversationStarted || !names.length) return;
  const label = names.length === 1 ? `<b>${escapeHtml(names[0])}</b> was added` : `<b>${names.length} documents</b> were added`;
  const action = state.lastQuestion
    ? { label: "Ask again", run: () => ask(state.lastQuestion) }
    : null;
  addSystemNote(`${label} to the knowledge base. The model was not retrained.`, action);
}

async function runLibraryAction(action) {
  if (state.busy) return;
  state.busy = true;
  els.dropzone.classList.add("is-busy");
  try {
    await action();
  } catch (error) {
    showNotice(error.message, "error");
  } finally {
    state.busy = false;
    els.dropzone.classList.remove("is-busy");
  }
}

async function addFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  els.fileInput.value = "";
  await runLibraryAction(async () => {
    for (const file of files) state.pending.set(file.name, { status: "processing", size: file.size });
    renderFiles();

    const added = [];
    for (const file of files) {
      try {
        const result = await requestJson("/api/documents/file", {
          method: "POST",
          headers: { "X-Filename": encodeURIComponent(file.name) },
          body: file,
        });
        for (const skipped of result.skipped) {
          state.pending.set(skipped.source, { status: "failed", reason: skipped.reason, size: file.size });
        }
        if (result.added.length) {
          state.pending.delete(file.name);
          added.push(file.name);
          state.freshSources.add(file.name);
        }
        state.status = result.status;
        renderStatus();
      } catch (error) {
        state.pending.set(file.name, { status: "failed", reason: error.message.replace(/\.$/, ""), size: file.size });
        renderFiles();
      }
    }
    await refreshStatus(state.status);
    if (added.length) showNotice(`${plural(added.length, "document")} indexed. The model was not retrained; only the index changed.`);
    else showNotice("No document could be indexed. See the reasons in the table.", "error");
    announceAdded(added);
  });
}

function dismissFailed(name) {
  state.pending.delete(name);
  renderFiles();
}

async function addText(event) {
  event.preventDefault();
  const name = els.docName.value;
  await runLibraryAction(async () => {
    els.addTextButton.disabled = true;
    try {
      const result = await requestJson("/api/documents/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, text: els.docText.value }),
      });
      els.textDialog.close();
      result.added.forEach((a) => state.freshSources.add(a.source));
      await refreshStatus(result.status);
      showNotice(`${result.added[0].source} indexed. The model was not retrained; only the index changed.`);
      announceAdded(result.added.map((a) => a.source));
    } finally {
      els.addTextButton.disabled = false;
    }
  });
}

async function loadSamples() {
  await runLibraryAction(async () => {
    els.sampleButton.disabled = true;
    try {
      const result = await requestJson("/api/documents/sample", { method: "POST" });
      result.added.forEach((a) => state.freshSources.add(a.source));
      await refreshStatus(result.status);
      showNotice(`${plural(result.added.length, "sample document")} indexed. Try a suggested question in the chat.`);
    } finally {
      els.sampleButton.disabled = false;
    }
  });
}

async function removeDocument(source) {
  await runLibraryAction(async () => {
    const result = await requestJson(`/api/documents/${encodeURIComponent(source)}`, { method: "DELETE" });
    await refreshStatus(result.status);
    showNotice(`${source} was removed from the knowledge base.`);
    if (state.conversationStarted) {
      const action = state.lastQuestion ? { label: "Ask again", run: () => ask(state.lastQuestion) } : null;
      addSystemNote(`<b>${escapeHtml(source)}</b> was removed from the knowledge base.`, action);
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
}

// ------------------------------------------------------------------ wiring

function bindEvents() {
  for (const button of document.querySelectorAll(".nav-item[data-view]")) {
    button.addEventListener("click", () => showView(button.dataset.view));
  }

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

  els.sampleButton.addEventListener("click", loadSamples);
  els.clearButton.addEventListener("click", clearLibrary);
  els.openTextDialog.addEventListener("click", () => els.textDialog.showModal());
  els.cancelText.addEventListener("click", () => els.textDialog.close());
  els.textForm.addEventListener("submit", addText);

  els.fileInput.addEventListener("change", () => addFiles(els.fileInput.files));
  els.dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    els.dropzone.classList.add("is-over");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("is-over"));
  els.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    els.dropzone.classList.remove("is-over");
    addFiles(event.dataTransfer.files);
  });

  els.mapSvg.addEventListener("mousemove", showTooltip);
  els.mapSvg.addEventListener("mouseleave", () => { els.mapTooltip.hidden = true; });

  els.accessForm.addEventListener("submit", submitAccessCode);
  // The code dialog cannot be dismissed with Escape: nothing works without the code
  els.accessDialog.addEventListener("cancel", (event) => event.preventDefault());

  // Keep "Added" times fresh ("Just now" → "3 min ago")
  setInterval(() => { if (state.status) renderFiles(); }, 30_000);
}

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
