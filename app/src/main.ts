import { startDrag } from "@crabnebula/tauri-plugin-drag";
import { api, type Collection, type Facets, type Library, type Row, type SearchResult } from "./api";
import { Waveform, type Region } from "./waveform";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const inTauri = "__TAURI_INTERNALS__" in window;
const FAVORITES = 1;
const PAGE = 100;

const els = {
  q: $<HTMLInputElement>("q"), count: $("count"), rows: $("rows"), empty: $("empty"),
  category: $<HTMLSelectElement>("f-category"), library: $<HTMLSelectElement>("f-library"),
  duration: $<HTMLSelectElement>("f-duration"), channels: $<HTMLSelectElement>("f-channels"),
  commercial: $<HTMLInputElement>("f-commercial"), collections: $("collections"),
  play: $<HTMLButtonElement>("btn-play"), time: $("time"), loop: $<HTMLInputElement>("c-loop"),
  mono: $<HTMLInputElement>("c-mono"), auto: $<HTMLInputElement>("c-auto"), vol: $<HTMLInputElement>("c-vol"),
  rate: $<HTMLInputElement>("c-rate"), rateLabel: $("rate-label"), dragRegion: $("drag-region"),
  dragFile: $("drag-file"), reveal: $("btn-reveal"), nowName: $("now-name"), nowDesc: $("now-desc"),
  nowMeta: $("now-meta"), waveMsg: $("wave-msg"), menu: $("menu"), toast: $("toast"),
  scanStatus: $("scan-status"), mode: $<HTMLSelectElement>("f-mode"), similarChip: $("similar-chip"),
  regionSimilar: $("btn-region-similar"), libraries: $<HTMLDialogElement>("libraries"), libTable: $("lib-table"),
};

// ---------------------------------------------------------------- state
let results: Row[] = [];
let total = 0;
let sel = -1;
let collectionId: number | null = null;
let facets: Facets = { categories: [], libraries: [], sample_rates: [], collections: [] };
let current: Row | null = null;
let dragIcon = "";
let searchSeq = 0;
let loadingMore = false;
const dragPaths = new Map<number, string>();
let regionPath: { key: string; path: string } | null = null;
// When set, the list shows sounds similar to a sound or selection, not the text query.
let similar: { label: string; run: () => Promise<SearchResult> } | null = null;
let semanticReady = false;

// ---------------------------------------------------------------- formatting
function fmtTime(t: number | null): string {
  if (t === null || !isFinite(t)) return "–";
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}
function fmtFormat(r: Row): string {
  const ch = r.channels === 1 ? "mono" : r.channels === 2 ? "stereo" : r.channels ? `${r.channels}ch` : "";
  const sr = r.sample_rate ? `${+(r.sample_rate / 1000).toFixed(1)}k` : "";
  return [sr, r.bit_depth ? `${r.bit_depth}` : "", ch].filter(Boolean).join(" · ");
}
const licenseClass = (c: number | null) => (c === 1 ? "ok" : c === 0 ? "no" : "unk");
const licenseText = (c: number | null) =>
  c === 1 ? "Cleared for commercial use" : c === 0 ? "Not for commercial use" : "License not confirmed";

let toastTimer = 0;
function toast(msg: string) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (els.toast.hidden = true), 3500);
}

// ---------------------------------------------------------------- search
function searchParams(offset: number) {
  const [min, max] = els.duration.value ? els.duration.value.split("-") : ["", ""];
  return {
    q: els.q.value.trim() ? els.q.value : "", mode: els.mode.value, category: els.category.value, source_id: els.library.value,
    commercial_only: els.commercial.checked, min_duration: min, max_duration: max, channels: els.channels.value,
    collection_id: collectionId, include_duplicates: collectionId !== null, limit: PAGE, offset,
  };
}

async function runSearch() {
  const seq = ++searchSeq;
  let res: SearchResult;
  try {
    res = similar ? await similar.run() : await api.search(searchParams(0));
  } catch (e) {
    if (seq !== searchSeq) return;
    if (similar) { toast((e as Error).message); setSimilar(null); return; }
    showEmpty(`Cannot reach the search backend: ${(e as Error).message}`);
    return;
  }
  if (seq !== searchSeq) return; // a newer query has been sent
  results = res.results;
  total = res.total;
  sel = -1;
  els.rows.scrollTop = 0;
  renderRows();
  const n = total.toLocaleString();
  els.count.textContent = res.mode === "any" ? `${n} partial matches` : `${n} ${total === 1 ? "sound" : "sounds"}`;
  if (!results.length) {
    showEmpty(els.q.value.trim() || collectionId !== null || hasFilters()
      ? "No sounds match. Try fewer words or clear the filters."
      : "The index is empty. Open Libraries to add a folder and scan it.");
  } else {
    els.empty.hidden = true;
  }
}

async function loadMore() {
  if (loadingMore || similar || results.length >= total) return;
  loadingMore = true;
  const seq = searchSeq;
  try {
    const res = await api.search(searchParams(results.length));
    if (seq === searchSeq) {
      results = results.concat(res.results);
      els.rows.insertAdjacentHTML("beforeend", res.results.map((r, i) => rowHtml(r, results.length - res.results.length + i)).join(""));
    }
  } catch { /* scrolling again retries */ } finally {
    loadingMore = false;
  }
}

const hasFilters = () =>
  !!(els.category.value || els.library.value || els.duration.value || els.channels.value || els.commercial.checked);

function showEmpty(msg: string) {
  els.empty.textContent = msg;
  els.empty.hidden = false;
}

function rowHtml(r: Row, i: number): string {
  const cat = [r.category, r.subcategory].filter(Boolean).join(" · ");
  return `<div class="row${i === sel ? " sel" : ""}" data-i="${i}" draggable="true">
    <span class="star${r.fav ? " on" : ""}" data-star title="Favorite (F)">★</span>
    <span class="name" title="${esc(r.path)}">${esc(r.name)}</span>
    <span class="desc" title="${esc(r.description)}">${esc(r.description || r.keywords || "")}</span>
    <span class="cat">${esc(cat)}</span>
    <span class="lib"><i class="dot ${licenseClass(r.commercial_use)}" title="${licenseText(r.commercial_use)}"></i>${esc(r.library)}</span>
    <span class="num">${r.error ? "unreadable" : fmtTime(r.duration)}</span>
    <span class="num fmt">${esc(fmtFormat(r))}</span>
  </div>`;
}

function renderRows() {
  els.rows.innerHTML = results.map(rowHtml).join("");
}

function rowEl(i: number) {
  return els.rows.querySelector<HTMLElement>(`.row[data-i="${i}"]`);
}

function select(i: number, play = els.auto.checked) {
  if (i < 0 || i >= results.length) return;
  rowEl(sel)?.classList.remove("sel");
  sel = i;
  const el = rowEl(i);
  el?.classList.add("sel");
  el?.scrollIntoView({ block: "nearest" });
  if (i > results.length - 20) void loadMore();
  loadSound(results[i], play);
}

// ---------------------------------------------------------------- player
const audio = new Audio();
audio.crossOrigin = "anonymous";
audio.preload = "auto";
const wave = new Waveform($<HTMLCanvasElement>("wave"));
let actx: AudioContext | null = null;
let monoNode: GainNode | null = null;
let peaksAbort: AbortController | null = null;
let prefetchTimer = 0;

function ensureGraph() {
  // Built on first playback (browsers need a user gesture). The gain node's channel count does the mono fold-down.
  if (actx) { void actx.resume(); return; }
  try {
    actx = new AudioContext();
    monoNode = actx.createGain();
    monoNode.channelCountMode = "explicit";
    monoNode.channelInterpretation = "speakers";
    monoNode.channelCount = els.mono.checked ? 1 : 2;
    actx.createMediaElementSource(audio).connect(monoNode).connect(actx.destination);
  } catch {
    actx = null; // plain element playback still works, without the mono switch
  }
}

function applyRate() {
  const rate = +els.rate.value;
  audio.defaultPlaybackRate = rate;
  audio.playbackRate = rate;
  // Tape-style: slowing down lowers the pitch, which is what auditioning a pitched-down effect needs.
  (audio as unknown as Record<string, boolean>).preservesPitch = false;
  (audio as unknown as Record<string, boolean>).webkitPreservesPitch = false;
  const st = 12 * Math.log2(rate);
  els.rateLabel.textContent = `${rate.toFixed(2)}×  ${st >= 0 ? "+" : ""}${st.toFixed(1)} st`;
}

function loadSound(r: Row, play: boolean) {
  current = r;
  regionPath = null;
  audio.src = api.audioUrl(r.id);
  applyRate();
  audio.loop = els.loop.checked;
  wave.set([], r.duration ?? 0);
  updateRegionUi(null);
  els.nowName.textContent = r.name;
  els.nowDesc.textContent = r.description || r.keywords || "";
  els.nowMeta.innerHTML = [
    r.cat_id && `<b>${esc(r.cat_id)}</b>`, esc([r.category, r.subcategory].filter(Boolean).join(" · ")),
    esc(fmtFormat(r)), fmtTime(r.duration),
    `<span class="lic ${licenseClass(r.commercial_use)}">${esc(r.library)} — ${licenseText(r.commercial_use)}</span>`,
  ].filter(Boolean).join("<span class='sep'>|</span>");
  els.dragFile.hidden = !inTauri;
  els.reveal.hidden = false;
  els.waveMsg.textContent = r.error ? `This file could not be read (${r.error}).` : "";

  peaksAbort?.abort();
  peaksAbort = new AbortController();
  api.peaks(r.id, peaksAbort.signal).then((p) => {
    if (current?.id !== r.id) return;
    wave.peaks = p.peaks;
    if (p.duration) wave.duration = p.duration;
    wave.draw();
  }).catch((e) => { if (current?.id === r.id && e.name !== "AbortError") els.waveMsg.textContent = `No waveform: ${e.message}`; });

  // Get the Logic-ready path ahead of time so a drag can start the instant the mouse moves.
  clearTimeout(prefetchTimer);
  if (inTauri) prefetchTimer = window.setTimeout(() => void dragPathFor(r), 250);

  // A match inside a long file (say an owl two minutes into an ambience) starts playing at that spot.
  if (play && !r.error) void playFrom(r.match_start ?? 0);
}

async function playFrom(t: number | null) {
  if (!current) return;
  ensureGraph();
  if (t !== null) { try { audio.currentTime = t; } catch { /* not seekable yet */ } }
  try { await audio.play(); } catch (e) {
    if ((e as Error).name !== "AbortError") els.waveMsg.textContent = `Cannot play: ${(e as Error).message}`;
  }
}

function togglePlay() {
  if (!current) { if (results.length) select(Math.max(sel, 0), true); return; }
  if (audio.paused) {
    const r = wave.region;
    const outside = r && (audio.currentTime < r.start || audio.currentTime >= r.end - 0.01);
    void playFrom(outside ? r.start : audio.ended ? 0 : null);
  } else {
    audio.pause();
  }
}

function tick() {
  if (current) {
    const r = wave.region;
    if (r && !audio.paused && audio.currentTime >= r.end) {
      if (els.loop.checked) audio.currentTime = r.start;
      else { audio.pause(); audio.currentTime = r.end; }
    }
    wave.time = audio.currentTime;
    wave.draw();
    els.time.textContent = `${fmtTime(audio.currentTime)} / ${fmtTime(wave.duration)}`;
  }
  requestAnimationFrame(tick);
}

function updateRegionUi(r: Region | null) {
  audio.loop = els.loop.checked && !r; // with a selection, looping is handled in tick()
  els.regionSimilar.hidden = !(r && semanticReady);
  if (r && inTauri) {
    els.dragRegion.hidden = false;
    els.dragRegion.textContent = `Drag selection to Logic (${(r.end - r.start).toFixed(2)} s)`;
  } else {
    els.dragRegion.hidden = true;
  }
}

wave.onSeek = (t) => { if (current) { audio.currentTime = t; if (audio.paused && els.auto.checked) void playFrom(null); } };
wave.onRegion = (r, final) => {
  updateRegionUi(r);
  regionPath = null;
  if (final && r && current && inTauri) void regionPathFor(current, r); // export now so the drag is instant
};
audio.addEventListener("play", () => (els.play.textContent = "Pause"));
audio.addEventListener("pause", () => (els.play.textContent = "Play"));
audio.addEventListener("error", () => { if (current && audio.error) els.waveMsg.textContent = "This file cannot be played."; });

// ---------------------------------------------------------------- drag out (Tauri only)
async function dragPathFor(r: Row): Promise<string> {
  const have = dragPaths.get(r.id);
  if (have) return have;
  const { path } = await api.dragPath(r.id);
  dragPaths.set(r.id, path);
  return path;
}

async function regionPathFor(r: Row, region: Region): Promise<string> {
  const key = `${r.id}:${region.start.toFixed(4)}:${region.end.toFixed(4)}`;
  if (regionPath?.key === key) return regionPath.path;
  const { path } = await api.exportRegion(r.id, region.start, region.end);
  regionPath = { key, path };
  return path;
}

async function dragOut(getPath: () => Promise<string>) {
  if (!inTauri) { toast("Dragging files out works in the Mac app, not in the browser."); return; }
  try {
    await startDrag({ item: [await getPath()], icon: dragIcon, mode: "copy" });
  } catch (e) {
    toast(`Drag failed: ${(e as Error).message ?? e}`);
  }
}

els.rows.addEventListener("dragstart", (e) => {
  e.preventDefault(); // replace the web drag with a native file drag
  const row = (e.target as HTMLElement).closest<HTMLElement>(".row");
  if (row) void dragOut(() => dragPathFor(results[+row.dataset.i!]));
});
els.dragFile.addEventListener("dragstart", (e) => { e.preventDefault(); if (current) { const r = current; void dragOut(() => dragPathFor(r)); } });
els.dragRegion.addEventListener("dragstart", (e) => {
  e.preventDefault();
  if (current && wave.region) { const r = current, reg = wave.region; void dragOut(() => regionPathFor(r, reg)); }
});

// ---------------------------------------------------------------- favorites, collections, menu
async function toggleFav(i: number) {
  const r = results[i];
  if (!r) return;
  r.fav = r.fav ? 0 : 1;
  rowEl(i)?.querySelector(".star")?.classList.toggle("on", !!r.fav);
  try { await api.setInCollection(FAVORITES, r.id, !!r.fav); void refreshFacets(); } catch (e) { toast((e as Error).message); }
}

function setSimilar(next: typeof similar) {
  similar = next;
  els.similarChip.hidden = !next;
  els.similarChip.textContent = next ? `Like: ${next.label}` : "";
  void runSearch();
}

function moreLikeThis(r: Row) {
  setSimilar({ label: r.name, run: () => api.similar(r.id, els.commercial.checked) });
}

function likeSelection() {
  if (!current || !wave.region) return;
  const r = current, reg = { ...wave.region };
  setSimilar({
    label: `${(reg.end - reg.start).toFixed(1)} s of ${r.name}`,
    run: () => api.similarRegion(r.id, reg.start, reg.end, els.commercial.checked),
  });
}

function renderCollections() {
  const item = (id: number | null, name: string, n: number | null) =>
    `<div class="coll${collectionId === id ? " on" : ""}" data-id="${id ?? ""}"><span>${esc(name)}</span>${n === null ? "" : `<em>${n}</em>`}</div>`;
  els.collections.innerHTML = item(null, "All sounds", null) + facets.collections.map((c) => item(c.id, c.name, c.n)).join("");
}

type MenuItem = [label: string, run: () => void];

function showMenu(x: number, y: number, items: MenuItem[]) {
  els.menu.innerHTML = items.map(([label], k) => `<div data-k="${k}">${esc(label)}</div>`).join("");
  els.menu.hidden = false;
  els.menu.style.left = `${Math.min(x, innerWidth - els.menu.offsetWidth - 8)}px`;
  els.menu.style.top = `${Math.min(y, innerHeight - els.menu.offsetHeight - 8)}px`;
  els.menu.onclick = (e) => {
    const k = (e.target as HTMLElement).dataset.k;
    els.menu.hidden = true;
    if (k !== undefined) items[+k][1]();
  };
}

function openRowMenu(x: number, y: number, i: number) {
  const r = results[i];
  const fail = (e: unknown) => toast((e as Error).message);
  const inCollection = collectionId !== null && collectionId !== FAVORITES ? collectionId : null;
  showMenu(x, y, [
    [r.fav ? "Remove from Favorites" : "Add to Favorites", () => void toggleFav(i)],
    ...facets.collections.filter((c) => c.id !== FAVORITES).map((c: Collection): MenuItem => [`Add to “${c.name}”`, () => {
      api.setInCollection(c.id, r.id, true).then(() => { void refreshFacets(); toast(`Added to ${c.name}`); }, fail);
    }]),
    ...(inCollection !== null ? [["Remove from this collection", () => {
      api.setInCollection(inCollection, r.id, false).then(() => { void refreshFacets(); void runSearch(); }, fail);
    }] as MenuItem] : []),
    ["More like this", () => moreLikeThis(r)],
    ["Show in Finder", () => void api.reveal(r.id).catch(fail)],
    ["Copy file path", () => void navigator.clipboard.writeText(r.path).catch(fail)],
  ]);
}

// ---------------------------------------------------------------- facets, libraries, scan
function fillSelect(sel: HTMLSelectElement, first: string, opts: [string, string][]) {
  const keep = sel.value;
  sel.innerHTML = `<option value="">${first}</option>` + opts.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
  sel.value = opts.some(([v]) => v === keep) ? keep : "";
}

async function refreshFacets() {
  facets = await api.facets();
  fillSelect(els.category, "All categories", facets.categories.map((c) => [c.name, `${c.name}  (${c.n.toLocaleString()})`]));
  fillSelect(els.library, "All libraries", facets.libraries.filter((l) => l.n).map((l) => [String(l.id), `${l.name}  (${l.n.toLocaleString()})`]));
  renderCollections();
  if (els.libraries.open) renderLibraries();
}

function renderLibraries() {
  const field = (l: Library, k: keyof Library, type = "text", ph = "") =>
    `<input data-id="${l.id}" data-k="${k}" type="${type}" value="${esc(l[k] ?? "")}" placeholder="${ph}" />`;
  els.libTable.innerHTML = `<div class="lt head"><span>Library</span><span>Files</span><span>Vendor</span><span>License type</span><span>Commercial use</span><span>Access ends</span><span>Notes</span></div>` +
    facets.libraries.map((l) => `<div class="lt">
      <span title="${esc(l.name)}">${esc(l.name)}</span><span>${l.n.toLocaleString()}</span>
      ${field(l, "vendor")}${field(l, "license_type", "text", "e.g. perpetual, subscription")}
      <select data-id="${l.id}" data-k="commercial_use" class="${licenseClass(l.commercial_use)}">
        <option value=""${l.commercial_use === null ? " selected" : ""}>Not confirmed</option>
        <option value="1"${l.commercial_use === 1 ? " selected" : ""}>Yes</option>
        <option value="0"${l.commercial_use === 0 ? " selected" : ""}>No</option>
      </select>
      ${field(l, "access_ends", "date")}${field(l, "notes")}</div>`).join("") || `<p class="hint">No libraries yet. Add a folder below.</p>`;
}

els.libTable.addEventListener("change", async (e) => {
  const t = e.target as HTMLInputElement | HTMLSelectElement;
  const k = t.dataset.k;
  if (!k) return;
  const value = k === "commercial_use" ? (t.value === "" ? null : t.value === "1") : t.value;
  try { await api.patchSource(+t.dataset.id!, { [k]: value }); await refreshFacets(); void runSearch(); } catch (err) { toast((err as Error).message); }
});

let scanWasRunning = false;
async function pollStatus() {
  try {
    const s = await api.status();
    dragIcon = s.drag_icon;
    const em = s.embeddings;
    semanticReady = em.ready;
    els.mode.hidden = !em.ready;
    const sc = s.scan;
    if (sc.running) {
      const where = sc.root ? sc.root.split("/").pop() : "";
      els.scanStatus.textContent = sc.phase === "indexing" ? `Indexing ${where}: ${sc.done.toLocaleString()} / ${sc.total.toLocaleString()}` : `Scanning ${where}…`;
    } else {
      els.scanStatus.textContent = sc.error ? `Scan failed: ${sc.error}`
        : em.error ? `Sound matching unavailable: ${em.error}`
        : em.loading ? "Loading sound-matching model…"
        : em.embedded > 0 && em.embedded < em.total ? `Sound matching covers ${em.embedded.toLocaleString()} of ${em.total.toLocaleString()} sounds` : "";
      if (scanWasRunning) { await refreshFacets(); void runSearch(); toast("Scan finished"); }
    }
    scanWasRunning = sc.running;
    return true;
  } catch {
    els.scanStatus.textContent = "Backend not running";
    return false;
  }
}

// ---------------------------------------------------------------- events
let debounce = 0;
els.q.addEventListener("input", () => {
  clearTimeout(debounce);
  if (similar) { similar = null; els.similarChip.hidden = true; } // typing goes back to text search
  debounce = window.setTimeout(runSearch, 80);
});
els.similarChip.addEventListener("click", () => setSimilar(null));
els.regionSimilar.addEventListener("click", likeSelection);
for (const el of [els.category, els.library, els.duration, els.channels, els.commercial, els.mode]) el.addEventListener("change", () => void runSearch());

els.rows.addEventListener("click", (e) => {
  const t = e.target as HTMLElement;
  const row = t.closest<HTMLElement>(".row");
  if (!row) return;
  const i = +row.dataset.i!;
  if (t.hasAttribute("data-star")) void toggleFav(i);
  else select(i);
});
els.rows.addEventListener("contextmenu", (e) => {
  const row = (e.target as HTMLElement).closest<HTMLElement>(".row");
  if (!row) return;
  e.preventDefault();
  select(+row.dataset.i!, false);
  openRowMenu(e.clientX, e.clientY, +row.dataset.i!);
});
els.rows.addEventListener("scroll", () => {
  if (els.rows.scrollTop + els.rows.clientHeight > els.rows.scrollHeight - 600) void loadMore();
});
document.addEventListener("mousedown", (e) => { if (!els.menu.contains(e.target as Node)) els.menu.hidden = true; });

els.collections.addEventListener("click", (e) => {
  const c = (e.target as HTMLElement).closest<HTMLElement>(".coll");
  if (!c) return;
  collectionId = c.dataset.id ? +c.dataset.id : null;
  renderCollections();
  void runSearch();
});
els.collections.addEventListener("contextmenu", (e) => {
  const c = (e.target as HTMLElement).closest<HTMLElement>(".coll");
  const id = c?.dataset.id ? +c.dataset.id : null;
  if (!id || id === FAVORITES) return;
  e.preventDefault();
  // Deleting a collection only removes the list; the sounds and their files are untouched.
  showMenu(e.clientX, e.clientY, [[`Delete collection “${c!.querySelector("span")!.textContent}”`, async () => {
    try {
      await api.deleteCollection(id);
      if (collectionId === id) collectionId = null;
      await refreshFacets();
      void runSearch();
    } catch (err) { toast((err as Error).message); }
  }]]);
});
$<HTMLInputElement>("new-collection").addEventListener("keydown", async (e) => {
  const input = e.target as HTMLInputElement;
  if (e.key === "Escape") { input.value = ""; input.blur(); }
  if (e.key !== "Enter" || !input.value.trim()) return;
  try { await api.createCollection(input.value); input.value = ""; input.blur(); await refreshFacets(); } catch (err) { toast((err as Error).message); }
});

els.play.addEventListener("click", togglePlay);
els.loop.addEventListener("change", () => updateRegionUi(wave.region));
els.mono.addEventListener("change", () => { if (monoNode) monoNode.channelCount = els.mono.checked ? 1 : 2; });
els.vol.addEventListener("input", () => (audio.volume = +els.vol.value));
els.rate.addEventListener("input", applyRate);
els.rate.addEventListener("dblclick", () => { els.rate.value = "1"; applyRate(); });
els.reveal.addEventListener("click", () => { if (current) void api.reveal(current.id).catch((e) => toast(e.message)); });

$("btn-libraries").addEventListener("click", () => { renderLibraries(); els.libraries.showModal(); });
$("lib-close").addEventListener("click", () => els.libraries.close());
$("lib-add").addEventListener("click", async () => {
  const input = $<HTMLInputElement>("lib-path");
  if (!input.value.trim()) return;
  try { await api.addRoot(input.value.trim()); input.value = ""; await refreshFacets(); toast("Folder added. Scan to index it."); } catch (e) { toast((e as Error).message); }
});
$("lib-scan").addEventListener("click", async () => { await api.scan(); scanWasRunning = true; void pollStatus(); });

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || els.libraries.open) return;
  const t = e.target as HTMLElement;
  const inSearch = t === els.q;
  const typing = !inSearch && (t.tagName === "INPUT" && (t as HTMLInputElement).type !== "range" && (t as HTMLInputElement).type !== "checkbox" || t.tagName === "SELECT");
  if (typing) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    select(sel < 0 ? 0 : Math.max(0, Math.min(results.length - 1, sel + (e.key === "ArrowDown" ? 1 : -1))));
    return;
  }
  if (inSearch) {
    if (e.key === "Enter") { e.preventDefault(); els.q.blur(); select(Math.max(sel, 0), true); }
    else if (e.key === "Escape") els.q.blur();
    return;
  }
  const k = e.key.toLowerCase();
  if (e.key === "/") { e.preventDefault(); els.q.focus(); els.q.select(); }
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "Enter") { if (sel >= 0) { e.preventDefault(); void playFrom(wave.region?.start ?? 0); } }
  else if (k === "f") void toggleFav(sel);
  else if (k === "s") { if (wave.region && current) likeSelection(); else if (results[sel]) moreLikeThis(results[sel]); }
  else if (k === "l") { els.loop.checked = !els.loop.checked; updateRegionUi(wave.region); }
  else if (k === "m") { els.mono.checked = !els.mono.checked; els.mono.dispatchEvent(new Event("change")); }
  else if (e.key === "Escape") wave.setRegion(null, true);
});

// ---------------------------------------------------------------- start
async function start() {
  audio.volume = +els.vol.value;
  requestAnimationFrame(tick);
  // The Mac app starts the backend itself; wait for it to answer.
  for (let i = 0; !(await pollStatus()); i++) {
    showEmpty(i < 40 ? "Starting the search backend…" : "The search backend is not answering on port 47810. Start it with: uv run sfx serve");
    await new Promise((r) => setTimeout(r, 500));
  }
  await refreshFacets();
  els.q.value = new URLSearchParams(location.search).get("q") ?? ""; // lets a link or script open the app on a query
  await runSearch();
  els.q.focus();
  setInterval(pollStatus, 2000);
}
void start();
