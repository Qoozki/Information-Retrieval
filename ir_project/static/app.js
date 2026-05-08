// ─── Retrieva — search interactions ───────────────────────────
const $ = (s) => document.querySelector(s);

const queryInput = $("#query");
const modelSelect = $("#model");
const searchBtn = $("#searchBtn");
const resultsEl = $("#results");
const resultsHeader = $("#resultsHeader");
const rcount = $("#rcount");
const rmodel = $("#rmodel");
const notesEl = $("#notes");
const emptyEl = $("#empty");
const tpl = $("#resultTpl");

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll("\"", "&quot;").replaceAll("'", "&#039;");
}

function shortenLink(url) {
  if (!url) return "";
  try {
    const u = new URL(url);
    let s = u.hostname.replace(/^www\./, "") + u.pathname;
    if (s.length > 70) s = s.slice(0, 70) + "…";
    return s;
  } catch { return url; }
}

function renderNotes(processed, notes) {
  if (!notes || !notes.length) {
    notesEl.classList.add("hidden");
    notesEl.innerHTML = "";
    return;
  }
  let html = `<ul>`;
  for (const n of notes) html += `<li>${escapeHtml(n)}</li>`;
  html += `</ul>`;
  if (processed && processed.expanded && processed.expanded !== processed.original.toLowerCase()) {
    html += `<div style="margin-top:8px"><b>Final query:</b> ${escapeHtml(processed.expanded)}</div>`;
  }
  notesEl.innerHTML = html;
  notesEl.classList.remove("hidden");
}

function renderResults(results, modelName) {
  resultsEl.innerHTML = "";
  if (!results.length) {
    resultsHeader.classList.add("hidden");
    resultsEl.innerHTML = `<p style="color:var(--ink-soft); font-style:italic; padding:32px 0">No results matched.</p>`;
    return;
  }
  rcount.innerHTML = `<strong>${results.length}</strong> RESULTS`;
  rmodel.textContent = modelName;
  resultsHeader.classList.remove("hidden");

  for (const r of results) {
    const node = tpl.content.cloneNode(true);
    node.querySelector(".result__rank").textContent = String(r.rank).padStart(2, "0");
    node.querySelector(".result__theme").textContent = r.theme || "—";
    node.querySelector(".result__type").textContent = r.type || "";
    node.querySelector(".result__score").textContent = `score: ${r.score.toFixed(4)}`;
    const a = node.querySelector(".result__title a");
    a.textContent = r.title;
    a.href = r.link || "#";
    node.querySelector(".result__snippet").textContent = r.snippet || "";
    const link = node.querySelector(".result__link");
    link.textContent = shortenLink(r.link);
    link.href = r.link || "#";
    resultsEl.appendChild(node);
  }
}

async function runSearch() {
  const query = queryInput.value.trim();
  const model = modelSelect.value;
  if (!query) {
    queryInput.focus();
    return;
  }
  searchBtn.textContent = "…";
  searchBtn.disabled = true;
  emptyEl.style.display = "none";
  try {
    const resp = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, model, top_k: 10 }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    renderNotes(data.processed_query, data.notes);
    renderResults(data.results, data.model_name);
  } catch (e) {
    notesEl.classList.remove("hidden");
    notesEl.innerHTML = `<b>Error:</b> ${escapeHtml(e.message)}`;
    resultsHeader.classList.add("hidden");
    resultsEl.innerHTML = "";
  } finally {
    searchBtn.textContent = "Search";
    searchBtn.disabled = false;
  }
}

searchBtn.addEventListener("click", runSearch);
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    runSearch();
  }
});
modelSelect.addEventListener("change", () => {
  if (queryInput.value.trim()) runSearch();
});
