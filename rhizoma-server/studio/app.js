// Rhizoma Studio frontend: stdlib JS only, no external request, no RNG, no
// time-based input in any layout or score computation. Every screen renders
// real data from the local read-only API; the Gaia views render the
// caretaker's real readouts and report the server's own honest unavailability
// payload whenever the caretaker is unconfigured or has never run.
"use strict";

const main = document.getElementById("view");
const nav = document.getElementById("nav");
const liveBox = document.getElementById("live-refresh");

let currentView = "dashboard";
let refreshTimer = null;
let renderSeq = 0;
const REFRESH_MS = 5000;

// The episode explorer page state, kept across re-renders.
const EP_LIMIT = 50;
let epState = { q: "", tag: "", offset: 0, month: "" };

// The graph display mode: "graph" (deterministic SVG) or "table".
let graphMode = "graph";

// The admin token cache: typed at runtime (the system view's password input
// or a prompt), never baked into the source and never persisted.
let adminTokenCache = "";

function esc(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function isoOf(value) {
  const millis = Number(value);
  if (!isFinite(millis)) return "";
  return new Date(millis).toISOString();
}

function describeFailure(status, payload, path) {
  const server = payload && payload.error ? payload.error : "HTTP " + status;
  if (status === 403) return "403 forbidden: " + server;
  if (status === 405) return "405 read-only: " + server;
  return server + " (" + path + ")";
}

async function api(path) {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new Error(describeFailure(response.status, payload, path));
  return payload;
}

async function apiPost(path, body, token) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Rhizoma-Admin-Token": token },
    body: JSON.stringify(body)
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new Error(describeFailure(response.status, payload, path));
  return payload;
}

function table(columns, rows, render) {
  if (!rows.length) return '<p class="muted">empty</p>';
  const head = columns.map((c) => "<th>" + esc(c) + "</th>").join("");
  const body = rows.map((row) => render(row)).join("");
  return "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>";
}

function kvTable(pairs) {
  return table(["key", "value"], pairs.map(([key, value]) => ({ key, value })),
    (row) => "<tr><td>" + esc(row.key) + "</td><td>" +
      esc(Array.isArray(row.value) ? row.value.join(", ") : JSON.stringify(row.value)) +
      "</td></tr>");
}

function tokenBar(used, max) {
  const pct = max > 0 ? Math.min(100, Math.round((used / max) * 100)) : 0;
  return '<div class="token-bar"><div class="bar"><div class="bar-fill' +
    (used > max ? " over" : "") + '" style="width: ' + pct + '%"></div></div></div>' +
    '<p class="muted">tokens_used ' + used + " / " + max + " (" + pct + "% of budget)</p>";
}

function scoreBar(value) {
  const pct = Math.max(0, Math.min(100, Math.round((Number(value) || 0) * 100)));
  return '<div class="bar score-bar"><div class="bar-fill" style="width: ' + pct + '%"></div></div>';
}

function stampUpdated() {
  const el = document.getElementById("last-updated");
  if (el) el.textContent = "last updated " + new Date().toLocaleTimeString();
}

function captureState() {
  const saved = {};
  for (const el of main.querySelectorAll("input[id], select[id]")) {
    saved[el.id] = el.type === "checkbox" ? el.checked : el.value;
  }
  return saved;
}

function restoreState(saved) {
  if (!saved) return;
  for (const el of main.querySelectorAll("input[id], select[id]")) {
    if (!(el.id in saved)) continue;
    if (el.type === "checkbox") el.checked = saved[el.id];
    else el.value = saved[el.id];
  }
}

// --- deterministic month strip (gpui-memory-view state.rs month buckets) -------

const MONTH_NAMES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];

function monthKeyOf(value) {
  if (typeof value !== "string") return null;
  const match = /^(\d\d\d\d)-(\d\d)/.exec(value);
  if (!match) return null;
  const month = parseInt(match[2], 10);
  if (month < 1 || month > 12) return null;
  return match[1] + "-" + match[2];
}

function monthOfMillis(value) {
  return monthKeyOf(isoOf(value));
}

// Twelve month cells from the earliest created month; zeros are real zeros.
function monthBuckets(rows, closedKeys) {
  let start = null;
  const counts = {};
  for (const row of rows) {
    const key = monthOfMillis(row.created_at);
    if (!key) continue;
    if (start === null || key < start) start = key;
    counts[key] = (counts[key] || 0) + 1;
  }
  if (start === null) return [];
  const startYear = parseInt(start.slice(0, 4), 10);
  const startMonth = parseInt(start.slice(5, 7), 10);
  const cells = [];
  for (let i = 0; i < 12; i++) {
    const total = startYear * 12 + startMonth - 1 + i;
    const year = Math.floor(total / 12);
    const month = (total % 12) + 1;
    const key = year + "-" + (month < 10 ? "0" + month : String(month));
    cells.push({
      key: key,
      label: MONTH_NAMES[month - 1] + " " + String(year % 100).padStart(2, "0"),
      count: counts[key] || 0,
      closed: !!(closedKeys && closedKeys.has(key))
    });
  }
  return cells;
}

function timelineStrip(cells) {
  if (!cells.length) return '<p class="muted">no dated memories to bucket by month</p>';
  const max = cells.reduce((top, cell) => Math.max(top, cell.count), 1);
  const cellW = 58, cellH = 52, gap = 6, pad = 8;
  const width = pad * 2 + cells.length * (cellW + gap) - gap;
  const height = cellH + 30;
  let svg = '<svg class="month-strip" viewBox="0 0 ' + width + " " + height +
    '" width="100%" height="' + height + '" role="img" aria-label="month timeline">';
  cells.forEach((cell, index) => {
    const x = pad + index * (cellW + gap);
    const heat = cell.count / max;
    const fill = cell.count > 0
      ? "rgba(74, 123, 166, " + (0.2 + 0.8 * heat).toFixed(3) + ")"
      : "#1a2129";
    const label = cell.label + " - " + cell.count + " record(s)" + (cell.closed ? " - closed" : "");
    svg += '<g class="month-cell" data-month="' + esc(cell.key) + '">' +
      '<rect x="' + x + '" y="6" width="' + cellW + '" height="' + cellH +
      '" rx="6" fill="' + fill + '"' +
      (cell.closed ? ' stroke="#e08585" stroke-dasharray="4 3"' : ' stroke="#2a333d"') +
      '><title>' + esc(label) + "</title></rect>" +
      '<text x="' + (x + cellW / 2) + '" y="' + (cellH - 6) +
      '" fill="#d7dee6" font-size="11" text-anchor="middle">' + esc(cell.label) + "</text>" +
      '<text x="' + (x + cellW / 2) + '" y="' + (cellH + 20) +
      '" fill="#8494a3" font-size="10" text-anchor="middle">' + esc(cell.count) +
      (cell.closed ? " x" : "") + "</text></g>";
  });
  svg += "</svg>";
  return svg + '<p class="muted">click a month to filter the episode view to it</p>';
}

// --- deterministic radial graph layout (gpui-memory-view layout.rs) ------------

const GRAPH_VIEWBOX = [824, 690];
const GRAPH_CENTER = [412, 352];
const GRAPH_RING_RADIUS = [58, 100, 148, 196, 240, 282];

function graphLayout(nodes) {
  const sorted = nodes.slice().sort((a, b) => {
    const left = String(a.id), right = String(b.id);
    return left < right ? -1 : left > right ? 1 : 0;
  });
  const total = sorted.length;
  const positions = {};
  let index = 0;
  while (index < total) {
    const ring = Math.min(5, Math.floor((index * 6) / total));
    let end = index;
    while (end < total && Math.min(5, Math.floor((end * 6) / total)) === ring) {
      end += 1;
    }
    const size = end - index;
    const start = -90 + ring * 17;
    for (let slot = index; slot < end; slot++) {
      const angle = ((start + (slot - index) * 360 / size) * Math.PI) / 180;
      const radius = GRAPH_RING_RADIUS[ring];
      positions[String(sorted[slot].id)] = {
        x: GRAPH_CENTER[0] + radius * Math.cos(angle),
        y: GRAPH_CENTER[1] + radius * Math.sin(angle)
      };
    }
    index = end;
  }
  return positions;
}

function graphEdgeControl(from, to) {
  const midX = (from.x + to.x) / 2;
  const midY = (from.y + to.y) / 2;
  return {
    x: midX + (GRAPH_CENTER[0] - midX) * 0.36,
    y: midY + (GRAPH_CENTER[1] - midY) * 0.36
  };
}

function graphNodeRadius(salience) {
  return 6.5 + salience * 9.0;
}

function graphSvg(nodes, edges) {
  const positions = graphLayout(nodes);
  const round = (value) => Math.round(value * 100) / 100;
  const width = GRAPH_VIEWBOX[0], height = GRAPH_VIEWBOX[1];
  let svg = '<svg class="graph-svg" viewBox="0 0 ' + width + " " + height +
    '" width="100%" height="' + height + '" role="img" aria-label="memory graph">';
  for (const edge of edges) {
    const from = positions[String(edge.src)];
    const to = positions[String(edge.dst)];
    if (!from || !to) continue;
    const control = graphEdgeControl(from, to);
    const label = "edge: " + edge.src + " -> " + edge.dst + " | kind: " + edge.kind +
      " | weight: " + edge.weight;
    svg += '<path class="graph-edge" d="M ' + round(from.x) + " " + round(from.y) +
      " Q " + round(control.x) + " " + round(control.y) + " " + round(to.x) + " " +
      round(to.y) + '" fill="none" stroke="#4a7ba6" stroke-width="1.2"' +
      ' stroke-opacity="0.7"><title>' + esc(label) + "</title></path>";
  }
  for (const node of nodes) {
    const point = positions[String(node.id)];
    if (!point) continue;
    const label = "id: " + node.id + " | kind: " + node.kind + " | status: " + node.status;
    svg += '<circle class="graph-node" data-id="' + esc(node.id) + '" cx="' +
      round(point.x) + '" cy="' + round(point.y) + '" r="' + graphNodeRadius(0.5) +
      '" fill="#7fb0d8" stroke="#101418" stroke-width="1"><title>' + esc(label) +
      "</title></circle>";
  }
  svg += "</svg>";
  return svg;
}

// --- gaia action timeline -----------------------------------------------------

function gaiaTimeline(entries) {
  const marks = [];
  let skipped = 0;
  for (const entry of entries || []) {
    const t = typeof entry.ts === "number" ? entry.ts : Date.parse(entry.ts);
    if (!isFinite(t)) { skipped += 1; continue; }
    marks.push({ t: t, entry: entry });
  }
  if (!marks.length) return '<p class="muted">no timestamped decisions to place on the axis</p>';
  marks.sort((a, b) => a.t - b.t);
  const min = marks[0].t;
  const max = marks[marks.length - 1].t;
  const span = max - min;
  const width = 720, height = 96, pad = 14, axisY = 62;
  const xOf = (t) => span > 0 ? pad + ((t - min) / span) * (width - 2 * pad) : width / 2;
  const colors = { purge: "#e08585", cure: "#7fb0d8", reorder: "#c9a86a",
    restore: "#8fc98f", review: "#8494a3" };
  let svg = '<svg class="gaia-timeline" viewBox="0 0 ' + width + " " + height +
    '" width="100%" height="' + height + '" role="img" aria-label="gaia action timeline">';
  svg += '<line x1="' + pad + '" y1="' + axisY + '" x2="' + (width - pad) +
    '" y2="' + axisY + '" stroke="#2a333d" stroke-width="2"></line>';
  for (const mark of marks) {
    const x = xOf(mark.t);
    const entry = mark.entry;
    const color = colors[entry.op] || "#4a7ba6";
    const target = (entry.target === null || entry.target === undefined) ? "-" : entry.target;
    const label = "id: " + target + " | op: " + entry.op + " | outcome: " +
      entry.outcome + " | ts: " + entry.ts;
    svg += '<rect x="' + (x - 4) + '" y="' + (axisY - 22) + '" width="8" height="22"' +
      ' rx="2" fill="' + color + '"><title>' + esc(label) + "</title></rect>";
    svg += '<circle cx="' + x + '" cy="' + axisY + '" r="3" fill="' + color + '"></circle>';
  }
  svg += '<text x="' + pad + '" y="' + (axisY + 18) + '" fill="#8494a3" font-size="10">' +
    esc(new Date(min).toISOString()) + "</text>";
  svg += '<text x="' + (width - pad) + '" y="' + (axisY + 18) +
    '" fill="#8494a3" font-size="10" text-anchor="end">' +
    esc(new Date(max).toISOString()) + "</text></svg>";
  const legend = Object.keys(colors).map((op) =>
    '<span class="muted"><span class="tl-swatch" style="background:' + colors[op] +
    '"></span>' + esc(op) + "</span>").join(" ");
  return svg + '<p class="muted">' + marks.length + " mark(s) on the axis" +
    (skipped ? "; " + skipped + " entr(ies) without a parseable timestamp left off" : "") +
    '</p><p class="muted">' + legend + "</p>";
}

// --- admin plan preview (two-step UX: preview, then confirm apply) -------------

function planPreviewPanel(plan) {
  if (plan.available === false) {
    return '<p class="muted">unavailable: ' + esc(plan.reason) + "</p>";
  }
  let html = '<div class="plan-preview"><h3>plan preview: ' + esc(plan.op) + "</h3>" +
    "<h4>what would change</h4>" +
    table(["finding", "count"], Object.entries(plan.counts || {}).map(([kind, count]) =>
      ({ kind, count })), (row) => "<tr><td>" + esc(row.kind) + "</td><td>" +
      esc(row.count) + "</td></tr>");
  html += '<p class="muted">store_mutated: ' + esc(plan.store_mutated) +
    " -- the preview never mutates; confirm apply performs the admin POST</p></div>";
  return html;
}

function contextResult(bundle) {
  let html = "<h3>token budget</h3>" + tokenBar(bundle.tokens_used, bundle.max_tokens);
  if (bundle.items && bundle.items.length) {
    html += "<h3>per-item token share</h3>" + table(["id", "title", "tokens", "share"],
      bundle.items, (item) => {
        const pct = bundle.tokens_used > 0
          ? Math.round((item.tokens / bundle.tokens_used) * 100) : 0;
        return "<tr><td>" + esc(item.id) + "</td><td>" + esc(item.title) +
          "</td><td>" + esc(item.tokens) + "</td><td>" + pct + "%</td></tr>";
      });
  }
  const dropped = bundle.dropped || [];
  html += "<h3>dropped (" + dropped.length + ")</h3>";
  html += dropped.length
    ? table(["id", "title"], dropped, (item) => "<tr><td>" + esc(item.id) +
      "</td><td>" + esc(item.title) + "</td></tr>")
    : '<p class="muted">none</p>';
  html += "<h3>assembled text</h3><pre>" + esc(bundle.text) + "</pre>" +
    "<h3>raw bundle</h3><pre>" + esc(JSON.stringify(bundle, null, 2)) + "</pre>";
  return html;
}

// --- structured memory detail --------------------------------------------------

function detailPanel(memory) {
  const fields = [
    ["id", memory.id], ["kind", memory.kind], ["status", memory.status],
    ["owner", memory.owner], ["scope", JSON.stringify(memory.scope)],
    ["tags", (memory.tags || []).join(", ")],
    ["entities", (memory.entities || []).join(", ")],
    ["created_at", isoOf(memory.created_at)], ["updated_at", isoOf(memory.updated_at)],
    ["confidence", memory.confidence], ["importance", memory.importance],
    ["record_time", isoOf(memory.bi_temporal && memory.bi_temporal.record_time)],
    ["valid_from", isoOf(memory.bi_temporal && memory.bi_temporal.valid_from)],
    ["invalidated_at", isoOf(memory.bi_temporal && memory.bi_temporal.invalidated_at)],
    ["source", memory.provenance && memory.provenance.source
      ? memory.provenance.source.system : ""],
    ["relations", (memory.relations || []).length],
    ["references", (memory.references || []).join(", ")]
  ];
  const rows = fields.map((pair) => "<tr><td>" + esc(pair[0]) + "</td><td>" +
    esc(pair[1]) + "</td></tr>").join("");
  const firstLine = String(memory.content || "").split("\n")[0].trim().slice(0, 120);
  const query = [firstLine].concat(memory.tags || [])
    .filter((part) => String(part || "").trim()).join(" ");
  const provHref = "#/provenance/" + encodeURIComponent(memory.id);
  const whyHref = "#/why-retrieved/" + encodeURIComponent(query);
  return '<div class="detail-panel"><h3>memory detail</h3>' +
    "<table><tbody>" + rows + "</tbody></table>" +
    '<h4>content</h4><pre>' + esc(memory.content) + "</pre>" +
    '<div class="row">' +
    '<a class="detail-link" href="' + esc(provHref) + '">provenance ledger</a>' +
    '<a class="detail-link" href="' + esc(whyHref) + '">why retrieved</a>' +
    '<button id="detail-raw-toggle">raw</button></div>' +
    '<pre id="detail-raw" style="display:none">' + esc(JSON.stringify(memory, null, 2)) +
    "</pre></div>";
}

async function showDetail(id) {
  const detail = main.querySelector("#detail");
  if (!detail) return;
  try {
    const memory = await api("/api/episodes/" + encodeURIComponent(id));
    detail.innerHTML = detailPanel(memory);
    const toggle = detail.querySelector("#detail-raw-toggle");
    const pre = detail.querySelector("#detail-raw");
    if (toggle && pre) {
      toggle.addEventListener("click", () => {
        pre.style.display = pre.style.display === "none" ? "block" : "none";
      });
    }
  } catch (error) {
    detail.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
  }
}

// --- views --------------------------------------------------------------------

const views = {
  async dashboard() {
    const [stats, system, config, recent] = await Promise.all([
      api("/api/stats"), api("/api/system"), api("/api/config"),
      api("/api/episodes?limit=5")
    ]);
    const server = system.server || {};
    const admin = config.admin || {};
    const cards =
      '<div class="cards">' +
      '<div class="card"><span class="muted">stored rows</span><strong>' +
      esc(stats.rows) + "</strong></div>" +
      '<div class="card"><span class="muted">schema version</span><strong>' +
      esc(stats.schema_version) + "</strong></div>" +
      '<div class="card"><span class="muted">store size (bytes)</span><strong>' +
      esc(stats.size_bytes) + "</strong></div>" +
      '<div class="card"><span class="muted">mode</span><strong>' +
      (server.read_only ? "read-only" : "admin session") + "</strong></div></div>";
    return "<h2>dashboard</h2>" + cards +
      "<h3>store</h3>" + kvTable([["path", stats.path], ["present", stats.present],
        ["journal_mode", stats.journal_mode], ["content_fingerprint", stats.content_fingerprint],
        ["kinds", stats.kinds], ["status", stats.status], ["vector_rows", stats.vector_rows],
        ["vector_note", stats.vector_note]]) +
      "<h3>server</h3>" + kvTable(Object.entries(server)) +
      "<h3>admin mode</h3>" +
      (admin.enabled
        ? '<p class="muted">admin mode is ON: only the allowlisted mutations ' +
          esc((admin.mutation_routes || []).join(", ")) + " accept the " +
          esc(admin.token_header) + " token.</p>"
        : '<p class="muted">admin mode is off: this server is the read-only inspector; ' +
          "every write is refused.</p>") +
      "<h3>recent memories</h3>" + table(["id", "kind", "status", "owner", "created_at"],
        recent, (row) => '<tr class="clickable" data-id="' + esc(row.id) + '"><td>' +
          esc(row.id) + "</td><td>" + esc(row.kind) + "</td><td>" + esc(row.status) +
          "</td><td>" + esc(row.owner) + "</td><td>" + esc(isoOf(row.created_at)) +
          "</td></tr>") +
      '<p class="muted">the export link in the header downloads the rhizoma-view/1 document ' +
      "from /api/export/view</p>";
  },
  async graph() {
    const graph = await api("/api/graph");
    const toggle = '<div class="toolbar">' +
      '<button data-mode="graph"' + (graphMode === "graph" ? ' class="active"' : "") +
      ">graph</button>" +
      '<button data-mode="table"' + (graphMode === "table" ? ' class="active"' : "") +
      ">table</button>" +
      '<span class="muted">' + graph.nodes.length + " node(s), " + graph.edges.length +
      " edge(s)" +
      (graphMode === "graph"
        ? " - deterministic radial layout (RadialRings, no RNG)" : "") +
      "</span></div>";
    const tables =
      "<h3>nodes (" + graph.nodes.length + ")</h3>" +
      table(["id", "kind", "status", "owner", "tags"], graph.nodes,
        (n) => "<tr><td>" + esc(n.id) + "</td><td>" + esc(n.kind) + "</td><td>" +
          esc(n.status) + "</td><td>" + esc(n.owner) + "</td><td>" +
          esc((n.tags || []).join(", ")) + "</td></tr>") +
      "<h3>edges (" + graph.edges.length + ")</h3>" +
      table(["src", "dst", "kind", "weight"], graph.edges,
        (e) => "<tr><td>" + esc(e.src) + "</td><td>" + esc(e.dst) + "</td><td>" +
          esc(e.kind) + "</td><td>" + esc(e.weight) + "</td></tr>");
    if (graphMode === "table") return "<h2>memory graph</h2>" + toggle + tables;
    return "<h2>memory graph</h2>" + toggle + graphSvg(graph.nodes, graph.edges) +
      '<p class="muted">click a node to inspect the full memory; hover a node or edge ' +
      'for its label</p><div id="detail"></div>';
  },
  async episodes() {
    const params = new URLSearchParams();
    params.set("limit", String(EP_LIMIT));
    if (epState.offset > 0) params.set("offset", String(epState.offset));
    if (epState.q) params.set("q", epState.q);
    if (epState.tag) params.set("tag", epState.tag);
    const episodes = await api("/api/episodes?" + params.toString());
    const rows = epState.month
      ? episodes.filter((row) => monthOfMillis(row.created_at) === epState.month)
      : episodes;
    const html = table(["id", "kind", "status", "owner", "tags", "created_at"],
      rows, (row) => '<tr class="clickable" data-id="' + esc(row.id) + '"><td>' +
        esc(row.id) + "</td><td>" + esc(row.kind) + "</td><td>" + esc(row.status) +
        "</td><td>" + esc(row.owner) + "</td><td>" + esc((row.tags || []).join(", ")) +
        "</td><td>" + esc(isoOf(row.created_at)) + "</td></tr>");
    const monthChip = epState.month
      ? '<button id="ep-month-clear">month: ' + esc(epState.month) + " (" + rows.length +
        " shown) - clear</button>" : "";
    return "<h2>episode explorer</h2>" +
      '<p class="muted">the list carries summaries only (no stored content); click a row ' +
      "to open the structured detail from /api/episodes/{id}</p>" +
      '<div class="toolbar">' +
      '<input id="ep-q" placeholder="search title/content" size="24" value="' + esc(epState.q) + '">' +
      '<input id="ep-tag" placeholder="tag" size="10" value="' + esc(epState.tag) + '">' +
      '<button id="ep-search">search</button>' +
      '<button id="ep-prev"' + (epState.offset === 0 ? " disabled" : "") + ">prev</button>" +
      '<button id="ep-next"' + (episodes.length < EP_LIMIT ? " disabled" : "") + ">next</button>" +
      monthChip +
      '<span class="muted">' + rows.length + " shown (page limit " + EP_LIMIT + ")</span></div>" +
      html + '<div id="detail"></div>';
  },
  async timeline() {
    const [timeline, graph] = await Promise.all([api("/api/timeline"), api("/api/graph")]);
    const closedKeys = new Set();
    for (const edge of graph.edges) {
      const key = monthKeyOf(edge.invalid_at);
      if (key) closedKeys.add(key);
    }
    const cells = monthBuckets(timeline, closedKeys);
    return "<h2>temporal history</h2><h3>month strip</h3>" + timelineStrip(cells) +
      "<h3>memories</h3>" + table(["created_at", "id", "kind", "valid_from", "updated_at"],
        timeline, (row) => "<tr><td>" + esc(isoOf(row.created_at)) + "</td><td>" +
          esc(row.id) + "</td><td>" + esc(row.kind) + "</td><td>" +
          esc(isoOf(row.valid_from)) + "</td><td>" + esc(isoOf(row.updated_at)) +
          "</td></tr>");
  },
  async contradictions() {
    const entries = await api("/api/contradictions");
    return "<h2>contradictions</h2>" +
      '<p class="muted">the invalidated (closed) records of the canonical bi-temporal ' +
      "history, with their superseded status</p>" +
      table(["id", "kind", "status", "invalidated_at", "record_time"], entries,
        (entry) => "<tr><td>" + esc(entry.id) + "</td><td>" + esc(entry.kind) +
          "</td><td>" + esc(entry.status) + "</td><td>" +
          esc(isoOf(entry.invalidated_at)) + "</td><td>" +
          esc(isoOf(entry.record_time)) + "</td></tr>");
  },
  async search() {
    return "<h2>search</h2>" +
      '<p class="muted">the retrieval engine over the injected providers: the default ' +
      "keyword floor consults no provider and touches no network</p>" +
      '<div class="row"><input id="search-query" placeholder="query" size="40">' +
      '<input id="search-topk" placeholder="top_k" size="6" value="10">' +
      '<button id="search-go">search</button></div><div id="search-result"></div>';
  },
  async provenance() {
    return "<h2>provenance inspector</h2>" +
      '<div class="row"><input id="prov-id" placeholder="memory id" size="32">' +
      '<button id="prov-go">look up</button></div><div id="prov-result"></div>';
  },
  async context() {
    return "<h2>context inspector</h2>" +
      '<p class="muted">keyword matching over the stored text, not the full semantic ' +
      "pipeline: this preview may not match what build_context/smart_search would return.</p>" +
      '<div class="row"><input id="ctx-query" placeholder="query" size="40">' +
      '<input id="ctx-tokens" placeholder="max tokens" size="8" value="2000">' +
      '<button id="ctx-go">build preview</button></div><div id="ctx-result"></div>';
  },
  async backups() {
    const report = await api("/api/backups");
    return "<h2>backups</h2>" +
      '<p class="muted">directory: ' + esc(report.backups_dir) + "</p>" +
      table(["name", "size_bytes", "modified_at"], report.bundles,
        (bundle) => "<tr><td>" + esc(bundle.name) + "</td><td>" +
          esc(bundle.size_bytes) + "</td><td>" + esc(bundle.modified_at) + "</td></tr>") +
      '<h3>registry kinds</h3><p class="muted">' +
      esc((report.known_kinds || []).join(", ")) + "</p>";
  },
  async stats() {
    const stats = await api("/api/stats");
    return "<h2>statistics</h2>" +
      kvTable([["path", stats.path], ["present", stats.present],
        ["schema_version", stats.schema_version], ["size_bytes", stats.size_bytes],
        ["journal_mode", stats.journal_mode], ["foreign_keys", stats.foreign_keys],
        ["rows", stats.rows], ["vector_rows", stats.vector_rows],
        ["vector_note", stats.vector_note],
        ["content_fingerprint", stats.content_fingerprint],
        ["kinds", stats.kinds], ["status", stats.status]]) +
      "<h3>observability</h3>" + kvTable(Object.entries(stats.observability || {}));
  },
  async "agent-network"() {
    const report = await api("/api/agent-network");
    if (!report.available) {
      return "<h2>agent network</h2>" +
        '<p class="muted">unavailable: ' + esc(report.reason) + "</p>";
    }
    const dist = (title, mapping) => "<h3>" + title + "</h3>" +
      table(["value", "rows"], Object.entries(mapping || {}).map(([value, count]) =>
        ({ value, count })), (row) => "<tr><td>" + esc(row.value) + "</td><td>" +
        esc(row.count) + "</td></tr>");
    let transactive = "";
    if (report.transactive) {
      transactive = "<h3>transactive memory (who knows what)</h3>" +
        table(["owner", "memories", "topics"], report.transactive.owners,
          (owner) => "<tr><td>" + esc(owner.owner) + "</td><td>" +
            esc(owner.memories) + "</td><td>" +
            esc((owner.topics || []).join(", ")) + "</td></tr>");
    }
    return "<h2>agent network</h2>" +
      '<p class="muted">' + report.rows_with_scope + " of " + report.rows +
      " stored row(s) carry scope metadata; " + report.rows_with_invalid_scope +
      " invalid</p>" +
      dist("kinds", report.kinds) + dist("agents", report.agents) +
      dist("projects", report.projects) + dist("users", report.users) +
      dist("visibility", report.visibility) + transactive;
  },
  async config() {
    const report = await api("/api/config");
    return "<h2>configuration and capabilities</h2>" +
      '<p class="muted">' + esc(report.credentials) + "</p>" +
      "<h3>settings</h3>" + kvTable(Object.entries(report.settings || {})) +
      "<h3>server</h3>" + kvTable(Object.entries(report.server || {})) +
      "<h3>admin mode</h3>" +
      (report.admin && report.admin.enabled
        ? '<p class="muted">admin mode is ON for this session: token header ' +
          esc(report.admin.token_header) + " -- allowlisted mutations: " +
          esc((report.admin.mutation_routes || []).join(", ")) +
          "; REST write routes: " + esc((report.admin.api_write_routes || []).join(", ")) +
          "</p>"
        : '<p class="muted">admin mode is off: this server is the read-only inspector; ' +
          "every write is refused.</p>") +
      '<p class="muted">' + esc(report.admin && report.admin.note) + "</p>";
  },
  async system() {
    const [report, metrics, doctor] = await Promise.all([
      api("/api/system"), api("/api/metrics"), api("/api/doctor")
    ]);
    const adminEnabled = !!(report.admin && report.admin.enabled);
    const adminPanel = adminEnabled
      ? '<p class="muted">admin mode is ON for this session: the host printed a random ' +
        "token at startup; it is never stored, logged or served by any GET endpoint. " +
        "Only the allowlisted mutations below accept it (" +
        esc((report.admin.mutation_routes || []).join(", ")) + ").</p>" +
        '<div class="row"><input id="admin-token" type="password" placeholder="' +
        esc(report.admin.token_header) + '" size="32"></div>' +
        '<div class="row"><select id="admin-op">' +
        (report.admin.apply_ops || []).map((op) => "<option>" + esc(op) + "</option>").join("") +
        '</select><button id="admin-preview">preview plan</button>' +
        '<button id="admin-apply" style="display:none">confirm apply</button></div>' +
        '<div id="admin-preview-result"></div>' +
        '<div class="row"><input id="admin-keys" placeholder="quarantine key to restore" ' +
        'size="32"><button id="admin-restore">restore item</button></div>' +
        '<div id="admin-result"></div>'
      : '<p class="muted">admin mode is off: this server is the read-only inspector. ' +
        "The opt-in admin flag enables the allowlisted Gaia mutations (plan apply, " +
        "quarantine restore) behind a per-session token; without it every write is refused " +
        "with 405 and a wrong token is refused with 403.</p>";
    return "<h2>observability and system</h2>" +
      "<h3>store</h3>" + kvTable(Object.entries(report.store || {})) +
      "<h3>tables</h3>" + (report.tables && report.tables.available
        ? '<p class="muted">' + esc((report.tables.names || []).join(", ")) + "</p>"
        : '<p class="muted">unavailable: ' + esc(report.tables && report.tables.reason) +
          "</p>") +
      "<h3>backups and recovery</h3>" +
      '<p class="muted">' + esc(report.recovery && report.recovery.bundles) +
      " bundle(s); " + esc(report.recovery && report.recovery.note) + "</p>" +
      "<h3>server</h3>" + kvTable(Object.entries(report.server || {})) +
      "<h3>observability diagnostics</h3>" +
      '<p class="muted">redaction is by-construction: observability events are redacted ' +
      "before storage or emission; diagnostics and traces carry counts, ids and digests only.</p>" +
      kvTable(Object.entries(report.observability || {})) +
      kvTable(Object.entries(doctor.observability || {})) +
      '<p class="muted">' + esc(doctor.disclosure) + "</p>" +
      "<h3>doctor checks</h3>" +
      table(["name", "ok", "detail"], doctor.checks || [], (check) =>
        "<tr><td>" + esc(check.name) + "</td><td>" + esc(check.ok) + "</td><td>" +
        esc(check.detail) + "</td></tr>") +
      "<h3>metrics export</h3>" +
      '<p class="muted">' + esc(metrics.disclosure) + "</p>" +
      kvTable([["schema", metrics.schema], ["local_only", metrics.local_only],
        ["export_enabled", metrics.export_enabled], ["capacity", metrics.capacity],
        ["entries", metrics.entries], ["dropped", metrics.dropped]]) +
      "<h3>counts</h3>" + kvTable(Object.entries(metrics.counts || {})) +
      "<h3>digests</h3>" + kvTable(Object.entries(metrics.digests || {})) +
      "<h3>admin mode</h3>" + adminPanel;
  },
  async gaia() {
    const status = await api("/api/gaia/status");
    if (status.available === false) {
      return "<h2>gaia</h2>" + '<p class="muted">unavailable: ' + esc(status.reason) + "</p>" +
        '<p class="muted">provision the caretaker with `rhiz gaia provision` (the opt-in ' +
        "approval) and restart the studio with `--admin` or `--gaia-state-dir`; no gaia state " +
        "is ever invented here</p>";
    }
    const lastRun = status.last_run || {};
    let html = "<h2>gaia</h2>" +
      '<p class="muted">state dir: ' + esc(status.state_dir) + " - " +
      (status.exists ? "caretaker state present" : "caretaker has never run") +
      " - opt-in " + (status.gaia_enabled ? "approved" : "not approved") + "</p>" +
      "<h3>status</h3>" + kvTable([["schema_version", status.schema_version],
        ["cursor", JSON.stringify(status.cursor || {})],
        ["last_run_id", lastRun.run_id],
        ["last_run_window", lastRun.window_count],
        ["last_run_actions", lastRun.actions],
        ["footprint_bytes", status.footprint && status.footprint.total_bytes],
        ["quarantine_records", status.quarantine && status.quarantine.records],
        ["quarantine_bytes", status.quarantine && status.quarantine.bytes],
        ["lock_held", status.lock && status.lock.held],
        ["store_rows", status.store_rows]]) +
      "<h3>counters</h3>" + kvTable(Object.entries(status.counters || {})) +
      "<h3>caps</h3>" + kvTable(Object.entries(status.caps || {})) +
      "<h3>audit metrics</h3>" + kvTable(Object.entries(status.audit || {}));
    const trace = await api("/api/gaia/trace?limit=20");
    html += "<h3>decision trace</h3>";
    if (trace.available === false) {
      html += '<p class="muted">unavailable: ' + esc(trace.reason) + "</p>";
    } else {
      html += table(["ts", "op", "target", "outcome", "detail"], trace.entries || [],
        (row) => "<tr><td>" + esc(row.ts) + "</td><td>" + esc(row.op) + "</td><td>" +
          esc(row.target) + "</td><td>" + esc(row.outcome) + "</td><td>" +
          esc(JSON.stringify(row.detail)) + "</td></tr>") +
        '<p class="muted">trace bytes: ' +
        esc(trace.bytes && trace.bytes.total) + " of the bounded budget; recorded actions: " +
        esc(trace.timeline && trace.timeline.total_recorded) + "</p>" +
        (trace.metrics && trace.metrics.validation
          ? "<h3>30-day validation metrics</h3>" +
            kvTable(Object.entries(trace.metrics.validation))
          : "");
    }
    const review = await api("/api/gaia/review");
    html += "<h3>review findings (plan preview)</h3>";
    if (review.available === false) {
      html += '<p class="muted">unavailable: ' + esc(review.reason) + "</p>";
    } else {
      html += table(["kind", "count"], Object.entries(review.counts || {}).map(([kind, count]) =>
        ({ kind, count })), (row) => "<tr><td>" + esc(row.kind) + "</td><td>" +
        esc(row.count) + "</td></tr>") +
        '<p class="muted">store mutated: ' + esc(review.store_mutated) +
        "; window: " + esc(JSON.stringify(review.window || {})) + "</p>" +
        table(["low-retention id", "score"], review.low_retention || [],
          (row) => "<tr><td>" + esc(row.id) + "</td><td>" + esc(row.score) +
            "</td></tr>") +
        table(["duplicate winner", "suppressed", "similarity"], review.duplicates || [],
          (row) => "<tr><td>" + esc(row.winner) + "</td><td>" +
            esc((row.suppressed || []).join(", ")) + "</td><td>" + esc(row.similarity) +
            "</td></tr>");
    }
    const quarantine = await api("/api/gaia/quarantine");
    html += "<h3>quarantine</h3>";
    if (quarantine.available === false) {
      html += '<p class="muted">unavailable: ' + esc(quarantine.reason) + "</p>";
    } else {
      html += '<p class="muted">' + esc(quarantine.note) + "</p>" +
        table(["key", "reason", "created_at", "expires_at", "restored_at", "restore"],
          quarantine.records || [], (row) => "<tr><td>" + esc(row.key) + "</td><td>" +
            esc(row.reason) + "</td><td>" + esc(row.created_at) + "</td><td>" +
            esc(row.expires_at) + "</td><td>" + esc(row.restored_at) + "</td><td>" +
            '<button class="quarantine-restore" data-key="' + esc(row.key) +
            '">restore</button></td></tr>') + '<div id="quarantine-result"></div>';
    }
    const decisions = await api("/api/gaia/decisions");
    html += "<h3>decision history (bounded)</h3>";
    if (decisions.available === false) {
      html += '<p class="muted">unavailable: ' + esc(decisions.reason) + "</p>";
    } else {
      html += table(["ts", "op", "target", "outcome", "detail"], decisions.entries || [],
        (row) => "<tr><td>" + esc(row.ts) + "</td><td>" + esc(row.op) + "</td><td>" +
          esc(row.target) + "</td><td>" + esc(row.outcome) + "</td><td>" +
          esc(JSON.stringify(row.detail)) + "</td></tr>") +
        "<h3>action timeline</h3>" + gaiaTimeline(decisions.entries);
    }
    return html + "<h3>before/after comparison</h3>" +
      '<div class="row"><input id="cmp-key" placeholder="memory id" size="30">' +
      '<button id="cmp-go">compare</button></div><div id="cmp-result"></div>' +
      "<h3>caretaker admin (opt-in two-step: preview, then confirm apply)</h3>" +
      '<div class="row"><input id="gaia-admin-token" type="password" ' +
      'placeholder="X-Rhizoma-Admin-Token" size="32"><select id="gaia-admin-op">' +
      "<option>cure</option><option>reorder</option><option>purge</option></select>" +
      '<button id="gaia-admin-preview">preview plan</button>' +
      '<button id="gaia-admin-apply" style="display:none">confirm apply</button></div>' +
      '<div id="gaia-admin-preview-result"></div><div id="gaia-admin-result"></div>';
  },
  async "why-retrieved"() {
    return "<h2>why each memory is retrieved</h2>" +
      '<p class="muted">keyword matching over the stored text, not the full semantic ' +
      "pipeline: this explanation may not match what MCP smart_search would return.</p>" +
      '<div class="row"><input id="why-query" placeholder="query" size="40">' +
      '<button id="why-go">explain</button></div><div id="why-result"></div>';
  }
};

// --- render + wiring ----------------------------------------------------------

function bindView(name, saved, focus) {
  const seq = ++renderSeq;
  currentView = name;
  for (const button of nav.querySelectorAll("button[data-view]")) {
    button.classList.toggle("active", button.dataset.view === name);
  }
  main.innerHTML = '<p class="muted">loading&hellip;</p>';
  views[name]().then((html) => {
    if (seq !== renderSeq) return;
    main.innerHTML = html;
    wireView(name, focus);
    if (focus && name === "episodes") showDetail(focus);
    restoreState(saved);
    stampUpdated();
  }).catch((error) => {
    if (seq !== renderSeq) return;
    main.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
  });
}

function wireView(name, focus) {
  if (name === "dashboard" || name === "episodes") {
    if (name === "episodes") {
      const qInput = main.querySelector("#ep-q");
      const tagInput = main.querySelector("#ep-tag");
      const apply = () => {
        epState = { q: qInput.value.trim(), tag: tagInput.value.trim(), offset: 0, month: "" };
        bindView("episodes");
      };
      main.querySelector("#ep-search").addEventListener("click", apply);
      qInput.addEventListener("keydown", (event) => { if (event.key === "Enter") apply(); });
      tagInput.addEventListener("keydown", (event) => { if (event.key === "Enter") apply(); });
      main.querySelector("#ep-prev").addEventListener("click", () => {
        epState = { q: epState.q, tag: epState.tag,
          offset: Math.max(0, epState.offset - EP_LIMIT), month: epState.month };
        bindView("episodes");
      });
      main.querySelector("#ep-next").addEventListener("click", () => {
        epState = { q: epState.q, tag: epState.tag, offset: epState.offset + EP_LIMIT,
          month: epState.month };
        bindView("episodes");
      });
      const monthClear = main.querySelector("#ep-month-clear");
      if (monthClear) {
        monthClear.addEventListener("click", () => {
          epState = { q: epState.q, tag: epState.tag, offset: epState.offset, month: "" };
          bindView("episodes");
        });
      }
    }
    for (const row of main.querySelectorAll("tr.clickable")) {
      row.addEventListener("click", () => {
        const target = "#/episodes/" + encodeURIComponent(row.dataset.id);
        if (location.hash === target) showDetail(row.dataset.id);
        else location.hash = target;
      });
    }
  }
  if (name === "timeline") {
    for (const cell of main.querySelectorAll(".month-cell")) {
      cell.addEventListener("click", () => {
        epState = { q: "", tag: "", offset: 0, month: cell.dataset.month };
        const target = "#/episodes";
        if (location.hash === target) bindView("episodes");
        else location.hash = target;
      });
    }
  }
  if (name === "graph") {
    for (const button of main.querySelectorAll("button[data-mode]")) {
      button.addEventListener("click", () => {
        graphMode = button.dataset.mode;
        bindView("graph");
      });
    }
    for (const node of main.querySelectorAll(".graph-node")) {
      node.addEventListener("click", () => { showDetail(node.dataset.id); });
    }
  }
  if (name === "search") {
    const run = async () => {
      const target = main.querySelector("#search-result");
      const query = main.querySelector("#search-query").value.trim();
      const topK = parseInt(main.querySelector("#search-topk").value, 10) || 10;
      if (!query) return;
      try {
        const report = await api("/api/search?query=" + encodeURIComponent(query) +
          "&top_k=" + topK);
        const results = report.results || [];
        target.innerHTML =
          '<p class="muted">degraded: ' +
          esc((report.degraded_reasons || []).join(", ") || "none") +
          " - abstained: " + esc(report.abstained) +
          " - results: " + results.length + "</p>" +
          table(["id", "title", "provider", "tier", "keyword", "semantic", "rerank",
            "fusion", "hybrid_score"], results,
            (hit) => "<tr><td>" + esc(hit.id) + "</td><td>" + esc(hit.title) + "</td><td>" +
              esc(hit.provider) + "</td><td>" + esc(hit.tier) + "</td><td>" +
              esc(hit.keyword_score) + "</td><td>" + esc(hit.semantic_score) +
              "</td><td>" + esc(hit.rerank_score) + "</td><td>" +
              esc(hit.fusion_score) + "</td><td>" + esc(hit.hybrid_score) +
              "</td></tr>") +
          '<p class="muted"><a class="detail-link" href="#/why-retrieved/' +
          esc(encodeURIComponent(query)) + '">why these are retrieved</a></p>';
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    };
    main.querySelector("#search-go").addEventListener("click", run);
  }
  if (name === "provenance") {
    const lookup = async () => {
      const target = main.querySelector("#prov-result");
      const id = main.querySelector("#prov-id").value.trim();
      if (!id) return;
      try {
        const report = await api("/api/provenance/" + encodeURIComponent(id));
        target.innerHTML =
          '<p class="muted">source: ' + esc(report.source && report.source.system) +
          " - contributions: " + (report.entries || []).length + "</p>" +
          table(["actor", "at", "operation"], report.entries || [],
            (entry) => "<tr><td>" + esc(entry.actor) + "</td><td>" +
              esc(isoOf(entry.at)) + "</td><td>" + esc(entry.operation) + "</td></tr>") +
          "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    };
    main.querySelector("#prov-go").addEventListener("click", lookup);
    if (focus) {
      main.querySelector("#prov-id").value = focus;
      lookup();
    }
  }
  if (name === "context") {
    main.querySelector("#ctx-go").addEventListener("click", async () => {
      const target = main.querySelector("#ctx-result");
      const query = main.querySelector("#ctx-query").value.trim();
      const tokens = parseInt(main.querySelector("#ctx-tokens").value, 10) || 2000;
      if (!query) return;
      try {
        const bundle = await api("/api/context?query=" + encodeURIComponent(query) +
          "&max_tokens=" + tokens);
        target.innerHTML = contextResult(bundle);
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    });
  }
  if (name === "gaia") {
    const gaiaPreview = main.querySelector("#gaia-admin-preview");
    const gaiaApply = main.querySelector("#gaia-admin-apply");
    if (gaiaPreview && gaiaApply) {
      gaiaPreview.addEventListener("click", async () => {
        const target = main.querySelector("#gaia-admin-preview-result");
        const op = main.querySelector("#gaia-admin-op").value;
        try {
          const plan = await api("/api/admin/gaia/preview?op=" + encodeURIComponent(op));
          target.innerHTML = planPreviewPanel(plan);
          gaiaApply.style.display = plan.available === false ? "none" : "";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
          gaiaApply.style.display = "none";
        }
      });
      gaiaApply.addEventListener("click", async () => {
        const target = main.querySelector("#gaia-admin-result");
        const token = (main.querySelector("#gaia-admin-token").value ||
          adminTokenCache || (window.prompt("X-Rhizoma-Admin-Token:") || "")).trim();
        const op = main.querySelector("#gaia-admin-op").value;
        if (!token) return;
        try {
          const report = await apiPost("/api/admin/gaia/apply", { op: op }, token);
          adminTokenCache = token;
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
          gaiaApply.style.display = "none";
        } catch (error) {
          if (/token/i.test(error.message)) adminTokenCache = "";
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
    const cmp = main.querySelector("#cmp-go");
    if (cmp) {
      cmp.addEventListener("click", async () => {
        const target = main.querySelector("#cmp-result");
        const key = main.querySelector("#cmp-key").value.trim();
        if (!key) return;
        try {
          const report = await api("/api/gaia/comparison?key=" + encodeURIComponent(key));
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
    for (const button of main.querySelectorAll(".quarantine-restore")) {
      button.addEventListener("click", async () => {
        const target = main.querySelector("#quarantine-result");
        const key = button.dataset.key;
        if (!confirm("restore quarantined item " + key + " back into the store?")) return;
        let token = adminTokenCache;
        const input = main.querySelector("#admin-token");
        if (input && input.value.trim()) token = input.value.trim();
        if (!token) token = (window.prompt("X-Rhizoma-Admin-Token:") || "").trim();
        if (!token) return;
        try {
          const report = await apiPost("/api/admin/gaia/restore", { keys: [key] }, token);
          adminTokenCache = token;
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          if (/token/i.test(error.message)) adminTokenCache = "";
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
  }
  if (name === "why-retrieved") {
    const explain = async () => {
      const target = main.querySelector("#why-result");
      const query = main.querySelector("#why-query").value.trim();
      if (!query) return;
      try {
        const report = await api("/api/retrieval-explain?query=" + encodeURIComponent(query));
        const trace = report.retrieval_trace || {};
        const planTrace = report.plan_trace || {};
        target.innerHTML =
          '<p class="muted">' + esc(report.disclosure) + "</p>" +
          '<p class="muted">' + esc(report.vector_disclosure) + "</p>" +
          '<p class="muted">store has vectors: ' + esc(report.has_vectors) +
          " - stage latency (ms): candidates " + esc(report.timing_ms.candidates) +
          ", scoring " + esc(report.timing_ms.scoring) +
          ", ranking " + esc(report.timing_ms.ranking) +
          " - capped: " + esc(report.capped) + "</p>" +
          table(["rank", "id", "title", "score", "score bar", "evidence", "scoring (ms)"],
            report.items || [], (item) => "<tr><td>" + esc(item.rank) + "</td><td>" +
              esc(item.id) + "</td><td>" + esc(item.title) + "</td><td>" +
              esc(item.score) + "</td><td>" + scoreBar(item.score_bar) + "</td><td>" +
              esc((item.evidence || []).map((e) => e.term + ":" + e.score +
                (e.in_title ? " (title)" : "") + (e.in_content ? " (content)" : ""))
                .join(", ")) + "</td><td>" + esc(item.timing_ms.scoring) + "</td></tr>") +
          "<h4>retrieval trace (ids, scores, latency and digests only)</h4>" +
          '<p class="muted">trace schema: ' + esc(trace.schema) +
          " - query digest: " + esc(trace.query_digest) +
          " - disclosure: " + esc(trace.disclosure) + "</p>" +
          table(["stage", "latency_ms", "count", "scores"], trace.stages || [],
            (stage) => "<tr><td>" + esc(stage.stage) + "</td><td>" +
              esc(stage.latency_ms) + "</td><td>" + esc(stage.count) + "</td><td>" +
              esc((stage.scores || []).map((s) => s.id + ":" + s.score).join(", ")) +
              "</td></tr>") +
          '<p class="muted">plan trace: ' + esc(planTrace.rule_id || "") +
          " - strategies: " + esc((planTrace.strategies || []).join(", ")) + "</p>";
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    };
    main.querySelector("#why-go").addEventListener("click", explain);
    if (focus) {
      main.querySelector("#why-query").value = focus;
      explain();
    }
  }
  if (name === "system") {
    const tokenInput = main.querySelector("#admin-token");
    if (tokenInput) {
      tokenInput.addEventListener("change", () => {
        adminTokenCache = tokenInput.value.trim();
      });
    }
    const preview = main.querySelector("#admin-preview");
    const apply = main.querySelector("#admin-apply");
    if (preview) {
      preview.addEventListener("click", async () => {
        const target = main.querySelector("#admin-preview-result");
        const op = main.querySelector("#admin-op").value;
        try {
          const plan = await api("/api/admin/gaia/preview?op=" + encodeURIComponent(op));
          target.innerHTML = planPreviewPanel(plan);
          if (apply) apply.style.display = "";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
          if (apply) apply.style.display = "none";
        }
      });
    }
    if (apply) {
      apply.addEventListener("click", async () => {
        const target = main.querySelector("#admin-result");
        const token = main.querySelector("#admin-token").value.trim();
        const op = main.querySelector("#admin-op").value;
        try {
          const report = await apiPost("/api/admin/gaia/apply", { op: op }, token);
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
      main.querySelector("#admin-restore").addEventListener("click", async () => {
        const target = main.querySelector("#admin-result");
        const token = main.querySelector("#admin-token").value.trim();
        const key = main.querySelector("#admin-keys").value.trim();
        if (!key) return;
        try {
          const report = await apiPost("/api/admin/gaia/restore", { keys: [key] }, token);
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
  }
}

nav.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-view]");
  if (!button) return;
  stopRefresh();
  const target = "#/" + button.dataset.view;
  if (location.hash === target) bindView(button.dataset.view);
  else location.hash = target;
});

// --- live refresh (opt-in, default OFF) ---------------------------------------

function stopRefresh() {
  if (refreshTimer !== null) { clearInterval(refreshTimer); refreshTimer = null; }
  if (liveBox && liveBox.checked) liveBox.checked = false;
}

if (liveBox) {
  liveBox.addEventListener("change", () => {
    if (refreshTimer !== null) { clearInterval(refreshTimer); refreshTimer = null; }
    if (liveBox.checked) {
      refreshTimer = setInterval(() => {
        const route = hashRoute();
        bindView(currentView, captureState(),
          route.view === currentView ? route.focus : null);
      }, REFRESH_MS);
    }
  });
}

window.addEventListener("pagehide", stopRefresh);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopRefresh();
});

// --- hash routing / deep-linking ----------------------------------------------

function hashRoute() {
  let hash = location.hash;
  if (hash.startsWith("#/")) hash = hash.slice(2);
  else if (hash.startsWith("#")) hash = hash.slice(1);
  else return { view: null, focus: null };
  if (!hash) return { view: null, focus: null };
  const slash = hash.indexOf("/");
  const view = slash === -1 ? hash : hash.slice(0, slash);
  if (!views[view]) return { view: null, focus: null };
  let focus = null;
  if (slash !== -1) {
    const rest = hash.slice(slash + 1);
    try { focus = decodeURIComponent(rest); } catch (error) { focus = rest; }
  }
  return { view: view, focus: focus };
}

function routeFromHash() {
  const route = hashRoute();
  stopRefresh();
  bindView(route.view || "dashboard", null, route.focus);
}

window.addEventListener("hashchange", routeFromHash);
routeFromHash();
