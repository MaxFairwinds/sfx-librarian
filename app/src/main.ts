import { invoke } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { startDrag } from "@crabnebula/tauri-plugin-drag";
import { initChat } from "./chat";
import { initSuggest } from "./suggest";
import { api, type Collection, type Facets, type Group, type Library, type Row, type SearchResult, type Timeline } from "./api";
import { initLayers } from "./layers";
import { HAS_LABEL, initTraits, type Trait } from "./traits";
import { Waveform } from "./waveform";
import { addKey, baseName, fileManager, isLinux, isMac, isWindows } from "./platform";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const inTauri = "__TAURI_INTERNALS__" in window;
const FAVORITES = 1;
$("btn-reveal").textContent = `Show in ${fileManager}`;
if (!isMac) $("key-add").textContent = "Ctrl";
if (isLinux && inTauri) { $("c-mono").parentElement!.hidden = true; $("key-mono").hidden = true; }
const PAGE = 100;

const els = {
  q: $<HTMLInputElement>("q"), count: $("count"), rows: $("rows"), empty: $("empty"),
  category: $<HTMLSelectElement>("f-category"), library: $<HTMLSelectElement>("f-library"),
  duration: $<HTMLSelectElement>("f-duration"), channels: $<HTMLSelectElement>("f-channels"),
  collections: $("collections"), sort: $<HTMLSelectElement>("f-sort"),
  play: $<HTMLButtonElement>("btn-play"), time: $("time"), loop: $<HTMLInputElement>("c-loop"),
  mono: $<HTMLInputElement>("c-mono"), auto: $<HTMLInputElement>("c-auto"), vol: $<HTMLInputElement>("c-vol"),
  rate: $<HTMLInputElement>("c-rate"), rateLabel: $("rate-label"), 
  reveal: $("btn-reveal"), nowName: $("now-name"), nowDesc: $("now-desc"),
  nowMeta: $("now-meta"), waveMsg: $("wave-msg"), menu: $("menu"), toast: $("toast"),
  scanStatus: $("scan-status"), mode: $<HTMLSelectElement>("f-mode"), similarChip: $("similar-chip"),
  edit: $<HTMLDialogElement>("edit"),
  newCollection: $<HTMLInputElement>("new-collection"), libraries: $<HTMLDialogElement>("libraries"), libTable: $("lib-table"),
};

// ---------------------------------------------------------------- state
let results: Row[] = [];
let total = 0;
let sel = -1;
const picked = new Set<number>(); // row indexes selected together (always includes `sel` once something is selected)
let renamingCollection: number | null = null;
let collectionId: number | null = null;
let facets: Facets = { categories: [], libraries: [], sample_rates: [], collections: [] };
let current: Row | null = null;
let dragIcon = "";
let searchSeq = 0;
let loadingMore = false;
const dragPaths = new Map<number, string>();
// When set, the list shows sounds similar to a sound, or the assistant's picks, not the text query.
let similar: { label: string; run: () => Promise<SearchResult>; group?: boolean } | null = null;
// Group by sound: the list sorted into a few groups, of which one can be open. `whole` is the list they were made from.
let grouping = false;
let groupList: Group[] = [];
let openGroup: number | null = null;
let whole: Row[] = [];
let wholeCount = "";
const GROUPED = 500; // as many of a search's results as are grouped
const grouped = () => (similar ? similar.group ?? grouping : grouping);

const traits = initTraits($<HTMLButtonElement>("btn-sound"), $("sound-pop"), () => void runSearch());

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

let toastTimer = 0;
function toast(msg: string) {
  // An open dialog covers the rest of the page, so the message has to sit inside it to be seen.
  const host = document.querySelector("dialog[open]") ?? document.body;
  if (els.toast.parentElement !== host) host.append(els.toast);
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
    min_duration: min, max_duration: max, channels: els.channels.value,
    collection_id: collectionId, include_duplicates: collectionId !== null, limit: PAGE, offset, sort: els.sort.value,
    ...traits.params(),
  };
}

async function runSearch() {
  const seq = ++searchSeq;
  let res: SearchResult;
  try {
    res = similar ? await similar.run() : await api.search({ ...searchParams(0), ...(grouped() && narrowed() ? { limit: GROUPED } : {}) });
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
  picked.clear();
  els.rows.scrollTop = 0;
  renderRows();
  const n = total.toLocaleString();
  els.count.textContent = res.mode === "any" ? `${n} partial matches` : `${n} ${total === 1 ? "sound" : "sounds"}`;
  void refreshGroups(seq);
  if (!results.length) {
    showEmpty(els.q.value.trim() || collectionId !== null || hasFilters()
      ? "No sounds match. Try fewer words or clear the filters."
      : "The index is empty. Open Libraries to add a folder and scan it.");
  } else {
    els.empty.hidden = true;
  }
}

/** Something was asked for: grouping every sound there is would say nothing. */
const narrowed = () => !!(els.q.value.trim() || collectionId !== null || hasFilters());

async function refreshGroups(seq = searchSeq) {
  groupList = [];
  openGroup = null;
  whole = results;
  wholeCount = els.count.textContent ?? "";
  $("btn-group").classList.toggle("on", grouped());
  renderGroups();
  if (!grouped() || !results.length || (!similar && !narrowed())) return;
  const starts: Record<number, number> = {};
  for (const r of results) if (typeof r.match_start === "number") starts[r.id] = r.match_start; // 0 as well: the first part is not the whole
  try {
    const got = await api.groups(results.slice(0, 1000).map((r) => r.id), starts);
    if (seq !== searchSeq || !grouped()) return;
    whole = results;
    groupList = got.groups;
    renderGroups();
  } catch (e) { if (seq === searchSeq) toast((e as Error).message); }
}

function renderGroups() {
  const strip = $("groups");
  strip.hidden = !grouped() || (!similar && !narrowed());
  if (strip.hidden) return;
  strip.innerHTML = groupList.length
    ? `<button data-g="" class="${openGroup === null ? "on" : ""}" title="The whole list"><b>All</b><em>${whole.length.toLocaleString()}</em><kbd>0</kbd></button>` +
      groupList.map((g, i) => `<button data-g="${i}" class="${openGroup === i ? "on" : ""}" title="${esc(g.like ? `Sounds most like: ${g.like}` : "")}"><b>${esc(g.label)}</b><em>${g.ids.length}</em>${i < 9 ? `<kbd>${i + 1}</kbd>` : ""}</button>`).join("")
    : `<span class="hint">${whole.length < 12 ? "Too few sounds to group." : "Sorting the list by how it sounds…"}</span>`;
  strip.querySelector(".on")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

/** Show one group (its most typical sound first, and played), or the whole list again. */
function showGroup(i: number | null) {
  if (i !== null && !groupList[i]) return;
  openGroup = i;
  if (i === null) { results = whole; els.count.textContent = wholeCount; }
  else {
    const by = new Map(whole.map((r) => [r.id, r]));
    results = groupList[i].ids.map((id) => by.get(id)).filter((r): r is Row => !!r);
    els.count.textContent = `${results.length} of ${whole.length.toLocaleString()} sounds`;
  }
  sel = -1;
  picked.clear();
  els.rows.scrollTop = 0;
  renderRows();
  renderGroups();
  if (i !== null) select(0);
}
$("groups").addEventListener("click", (e) => {
  const g = (e.target as HTMLElement).closest<HTMLElement>("[data-g]")?.dataset.g;
  if (g !== undefined) showGroup(g === "" ? null : +g);
});
function toggleGrouping() {
  if (similar) similar.group = !grouped(); else grouping = !grouping;
  if (!similar && !narrowed() && grouping) toast("Search for something, and its results are grouped by how they sound.");
  if (openGroup !== null) showGroup(null);
  if (!similar && grouping && results.length < Math.min(total, GROUPED)) void runSearch(); else void refreshGroups();
}
$("btn-group").addEventListener("click", toggleGrouping);

async function loadMore() {
  if (openGroup !== null || groupList.length || loadingMore || similar || results.length >= total) return;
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
  !!(els.category.value || els.library.value || els.duration.value || els.channels.value || traits.active());

/** Show a sound's file in the file manager. On Windows the window asks Explorer itself, so it opens in front. */
const revealRow = (r: Row): Promise<unknown> =>
  inTauri && isWindows ? invoke("reveal", { path: r.path }) : api.reveal(r.id);

/** A message in place of the list; `detail` is a smaller line under it (what the setup is doing right now). */
function showEmpty(msg: string, detail = "") {
  els.empty.textContent = msg;
  if (detail) {
    const line = document.createElement("div");
    line.className = "detail";
    line.textContent = detail;
    els.empty.append(line);
  }
  els.empty.hidden = false;
}

/** True when the text shown as the description came from a suggestion. */
const descSuggested = (r: Row) => !!r.suggested?.includes(r.description ? "description" : "keywords");

function rowHtml(r: Row, i: number): string {
  const cat = [r.category, r.subcategory].filter(Boolean).join(" · ");
  return `<div class="row${i === sel ? " sel" : ""}${picked.has(i) ? " picked" : ""}${r.no ? " no" : ""}" data-i="${i}" draggable="true">
    <span class="star${r.fav ? " on" : ""}" data-star title="Favorite (F)">★</span>
    <span class="name" title="${esc(r.path)}">${esc(r.name)}</span>
    <span class="desc${descSuggested(r) ? " sug" : ""}" title="${descSuggested(r) ? "Suggested, not from the library's maker: " : ""}${esc(r.description)}">${esc(r.description || r.keywords || "")}</span>
    <span class="cat${r.suggested?.includes("category") ? " sug" : ""}"${r.suggested?.includes("category") ? ' title="Suggested category"' : ""}>${esc(cat)}</span>
    <span class="lib">${esc(r.library)}</span>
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

/** The rows an action applies to: everything picked, or just the current row. */
function targets(): Row[] {
  const idx = picked.size ? [...picked].sort((a, b) => a - b) : sel >= 0 ? [sel] : [];
  return idx.map((i) => results[i]).filter(Boolean);
}

function paintPicked() {
  els.rows.querySelectorAll(".row.picked").forEach((el) => el.classList.remove("picked"));
  for (const i of picked) rowEl(i)?.classList.add("picked");
}

function select(i: number, play = els.auto.checked, how: "one" | "toggle" | "range" | "keep" = "one") {
  if (i < 0 || i >= results.length) return;
  if (how === "one") { picked.clear(); picked.add(i); }
  else if (how === "toggle") { if (picked.has(i) && picked.size > 1) picked.delete(i); else picked.add(i); }
  else if (how === "range") { for (let k = Math.min(Math.max(sel, 0), i); k <= Math.max(sel, i); k++) picked.add(k); }
  else picked.add(i);
  paintPicked();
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
  // On Linux, sound sent through this graph comes out a second or more late, so the playhead runs ahead of
  // what is heard. There the player is left to play by itself, and the Mono switch is not offered.
  if (isLinux && inTauri) return;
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

// Set while one part of a file is playing (a hit the assistant pointed at): playback stops there.
let stopAt: number | null = null;
function loadSound(r: Row, play: boolean) {
  current = r;
  heard = 0;
  stopAt = null;
  audio.src = api.audioUrl(r.id);
  applyRate();
  audio.loop = els.loop.checked;
  wave.set([], r.duration ?? 0);
  renderNow(r);
  els.reveal.hidden = false;
  els.waveMsg.textContent = r.error ? `This file could not be read (${r.error}).` : "";
  loadSoundMedia(r, play);
  void lookInside(r);
}

// ---------------------------------------------------------------- what is in a long recording
// Under the waveform: which things the matching model hears in it. Clicking one marks where it is, and lists the
// parts without it, to play and to drag out. The choice stays for the sounds after it.
const unwanted = new Set<Trait>();
let timeline: Timeline | null = null;
let insideAbort: AbortController | null = null;
const HEARD_WHOLE = 300; // seconds: longer recordings were only sampled, so the rest is listened to when asked for
async function lookInside(r: Row, asked = false) {
  insideAbort?.abort();
  insideAbort = new AbortController();
  const signal = insideAbort.signal;
  timeline = null;
  renderInside();
  const long = r.duration ?? 0;
  if (r.error || long < 20) return;
  if (long > HEARD_WHOLE && !asked) { $("inside").innerHTML = `<button class="ghost" data-listen title="Listen through this recording for engines, voices, birds, water, wind and insects">What is in it?</button>`; return; }
  if (asked) $("inside").innerHTML = `<span class="hint">Listening through it…</span>`;
  try {
    const got = await api.timeline(r.id, signal);
    if (current?.id !== r.id) return;
    timeline = got;
    renderInside();
  } catch (e) { if (!signal.aborted && current?.id === r.id && asked) $("inside").innerHTML = `<span class="hint">${esc((e as Error).message)}</span>`; }
}
/** The stretches of the timeline for which `test` holds, joined up. */
function stretches(test: (w: Timeline["windows"][number]) => boolean): [number, number][] {
  const out: [number, number][] = [];
  for (const w of timeline?.windows ?? []) {
    if (!test(w)) continue;
    const last = out[out.length - 1];
    if (last && w.start <= last[1] + 0.05) last[1] = w.end; else out.push([w.start, w.end]);
  }
  return out;
}
const short = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
function renderInside() {
  const box = $("inside");
  if (!timeline?.windows.length) { box.innerHTML = ""; wave.shade = []; return; }
  const n = timeline.windows.length;
  const here = timeline.present as Trait[];
  const avoid = here.filter((t) => unwanted.has(t));
  const chips = here.map((t) => {
    const k = timeline!.windows.filter((w) => w.in.includes(t)).length;
    const where = k === n ? "all through" : stretches((w) => w.in.includes(t)).slice(0, 2).map(([a, b]) => `${short(a)}–${short(b)}`).join(", ") + (stretches((w) => w.in.includes(t)).length > 2 ? "…" : "");
    return `<button data-avoid="${t}" class="${unwanted.has(t) ? "without" : ""}" title="Click for the parts without ${HAS_LABEL[t]}">${HAS_LABEL[t]} <em>${where}</em></button>`;
  }).join("");
  wave.shade = avoid.length ? stretches((w) => avoid.some((t) => w.in.includes(t))) : [];
  const clean = avoid.length ? stretches((w) => !avoid.some((t) => w.in.includes(t))).sort((a, b) => b[1] - b[0] - (a[1] - a[0])).slice(0, 4) : [];
  box.innerHTML = `<span class="lab">In it</span>${chips || `<span class="hint">nothing it knows by name</span>`}` + (avoid.length
    ? `<span class="lab">Without ${avoid.map((t) => HAS_LABEL[t]).join(" or ")}</span>` + (clean.map(([a, b]) =>
      `<a class="part" draggable="true" data-a="${a}" data-b="${b}" title="Click to play this part, drag to take it out as a WAV">${short(a)}–${short(b)}</a>`).join("") || `<span class="hint">no part</span>`) : "");
}
$("inside").addEventListener("click", (e) => {
  const t = (e.target as HTMLElement).closest<HTMLElement>("[data-avoid], [data-a], [data-listen]");
  if (!t || !current) return;
  if (t.dataset.avoid) { const k = t.dataset.avoid as Trait; if (!unwanted.delete(k)) unwanted.add(k); renderInside(); }
  else if (t.dataset.a) { void playFrom(+t.dataset.a); stopAt = +t.dataset.b!; }
  else void lookInside(current, true);
});
$("inside").addEventListener("dragstart", (e) => {
  const t = (e.target as HTMLElement).closest<HTMLElement>("[data-a]"), r = current;
  if (!t || !r) return;
  e.preventDefault(); // replace the web drag with a native file drag
  void dragOut(async () => [(await api.regionPath(r.id, +t.dataset.a!, +t.dataset.b!)).path], [r]);
});
$("inside").addEventListener("contextmenu", (e) => {
  const t = (e.target as HTMLElement).closest<HTMLElement>("[data-a]"), r = current;
  if (!t || !r) return;
  e.preventDefault();
  showMenu(e.clientX, e.clientY, [["Add this part to layers", () => layers.add([{ row: r, db: 0, start: +t.dataset.a!, end: +t.dataset.b! }])]]);
});

const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
/** The measured properties in a few words: "−18 dB · A2 (110 Hz) · bright · sharp attack". */
function measured(r: Row): string {
  if (r.loudness === null || r.loudness === undefined) return "";
  const parts = [`${r.loudness.toFixed(0).replace("-", "−")} dB`];
  if (r.pitch && (r.tonal ?? 0) >= 0.6) {
    const n = Math.round(69 + 12 * Math.log2(r.pitch / 440));
    parts.push(`${NOTES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1} (${r.pitch.toFixed(0)} Hz)`);
  }
  const b = r.brightness ?? 0;
  if (b < 700) parts.push("dark"); else if (b > 4500) parts.push("bright");
  if (r.attack !== null && r.attack !== undefined) { if (r.attack <= 8) parts.push("sharp attack"); else if (r.attack >= 150) parts.push("slow attack"); }
  return parts.join(" · ");
}

function renderNow(r: Row) {
  els.nowName.textContent = r.name;
  els.nowDesc.textContent = (descSuggested(r) ? "Suggested: " : "") + (r.description || r.keywords || "");
  els.nowMeta.innerHTML = [
    r.cat_id && `<b>${esc(r.cat_id)}</b>`,
    esc([r.category, r.subcategory].filter(Boolean).join(" · ")) + (r.suggested?.includes("category") ? " (suggested)" : ""),
    esc(fmtFormat(r)), fmtTime(r.duration), measured(r) && `<span title="Measured: level of the audible part, pitch if it has one, brightness, attack">${measured(r)}</span>`,
    esc(r.library),
    r.used_in && `<span class="used">Used in ${esc(r.used_in)}</span>`,
  ].filter(Boolean).join("<span class='sep'>|</span>");
}

function loadSoundMedia(r: Row, play: boolean) {

  peaksAbort?.abort();
  peaksAbort = new AbortController();
  const signal = peaksAbort.signal;
  api.peaks(r.id, signal).then(async (p) => {
    if (current?.id !== r.id) return;
    wave.peaks = p.peaks;
    if (p.duration) wave.duration = p.duration;
    wave.draw();
    // The next sounds down the list get their waveforms worked out now, one at a time, so stepping on
    // with the arrow keys finds them ready. Choosing any other sound stops this.
    const at = results.findIndex((x) => x.id === r.id);
    for (const next of at < 0 ? [] : results.slice(at + 1, at + 3)) {
      if (signal.aborted || next.error) break;
      await api.peaks(next.id, signal, true).catch(() => null);
    }
  }).catch((e) => { if (current?.id === r.id && !signal.aborted) els.waveMsg.textContent = `No waveform: ${e.message}`; });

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
  stopAt = null;
  if (!current) { if (results.length) select(Math.max(sel, 0), true); return; }
  if (audio.paused) void playFrom(audio.ended ? 0 : null);
  else audio.pause();
}

// Seconds of the loaded sound heard so far; once it is a real listen (not just arrowing past) the assistant is told.
let heard = 0, heardAt = 0;
function tick() {
  const now = performance.now();
  if (current && !audio.paused && heard >= 0) {
    heard += Math.min(0.25, (now - heardAt) / 1000);
    if (heard >= Math.min(2, (wave.duration || 2) * 0.8)) { heard = -1; api.activity([current.id], "played"); }
  }
  heardAt = now;
  if (stopAt !== null && current && !audio.paused && audio.currentTime >= stopAt) { audio.pause(); stopAt = null; }
  if (current) {
    wave.time = audio.currentTime;
    wave.draw();
    const clock = `${fmtTime(audio.currentTime)} / ${fmtTime(wave.duration)}`;
    if (els.time.textContent !== clock) els.time.textContent = clock;
  }
  requestAnimationFrame(tick);
}

wave.onSeek = (t) => { stopAt = null; if (current) { audio.currentTime = t; if (audio.paused && els.auto.checked) void playFrom(null); } };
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

function activeProject(): Collection | null {
  return facets.collections.find((c) => c.id === collectionId && c.id !== FAVORITES) ?? null;
}

let draggingOut = false;
// The sounds being dragged, and the collection in the sidebar they are over: let go there, they join it.
let dragged: Row[] = [];
let overCollection: number | null = null;
let overLayers = false;
function markDropTarget(id: number | null, tray = false) {
  overCollection = id;
  overLayers = tray;
  $("layers").classList.toggle("drop", tray);
  for (const el of els.collections.querySelectorAll<HTMLElement>(".coll")) el.classList.toggle("drop", id !== null && el.dataset.id === String(id));
}
// Where the mouse last was, as the page sees it. A drag's own events say where it is in their own way: in
// screen pixels on Windows, and measured from a corner that is not always the page's (on macOS the title
// bar can come into it). So the drag's first report is set against where the page last saw the mouse, and
// the difference is taken off every report after it.
let mouseAt: [number, number] | null = null;
let dragShift: [number, number] | null = null;
document.addEventListener("mousemove", (e) => { mouseAt = [e.clientX, e.clientY]; }, true);
document.addEventListener("mousedown", (e) => { mouseAt = [e.clientX, e.clientY]; }, true);
document.addEventListener("dragstart", (e) => { mouseAt = [e.clientX, e.clientY]; }, true);
/** What a drag is over: the collection under a point of the window, as the drag events give it, or the Layers tray. */
function targetAt(x: number, y: number): [collection: number | null, tray: boolean] {
  const k = isWindows ? devicePixelRatio : 1;
  x /= k; y /= k;
  if (!dragShift) {
    const dx = mouseAt ? x - mouseAt[0] : 0, dy = mouseAt ? y - mouseAt[1] : 0;
    dragShift = Math.abs(dx) < 80 && Math.abs(dy) < 80 ? [dx, dy] : [0, 0]; // further off than that is not the same spot
  }
  const el = document.elementFromPoint(x - dragShift[0], y - dragShift[1]);
  const id = el?.closest<HTMLElement>("#collections .coll")?.dataset.id;
  return [id ? +id : null, !!el?.closest("#layers")];
}
async function dropOnCollection(id: number, rows: Row[]) {
  const name = facets.collections.find((c) => c.id === id)?.name ?? "the collection";
  try {
    await Promise.all(rows.map((r) => api.setInCollection(id, r.id, true)));
    if (id === FAVORITES) for (const r of rows) {
      r.fav = 1;
      const i = results.indexOf(r);
      if (i >= 0) rowEl(i)?.querySelector(".star")?.classList.add("on");
    }
    await refreshFacets();
    toast(`Added ${rows.length === 1 ? "1 sound" : `${rows.length.toLocaleString()} sounds`} to ${name}`);
  } catch (e) { toast((e as Error).message); }
}
async function dragOut(getPaths: () => Promise<string[]>, rows: Row[]) {
  if (!inTauri) { toast("Dragging files out works in the Mac app, not in the browser."); return; }
  try {
    draggingOut = true; // a sound dragged out and let go over this window is not a file dropped on the app
    dragged = rows;
    dragShift = null;
    await startDrag({ item: await getPaths(), icon: dragIcon, mode: "copy" }, (ev) => {
      // Let go over a collection: that is filing the sound, not using it.
      const filed = overCollection !== null || overLayers;
      window.setTimeout(() => { draggingOut = false; markDropTarget(null); }, 300);
      // Dropped while a project collection is open: record that the sound was used in it.
      const project = activeProject();
      if (ev.result !== "Dropped" || filed) return;
      api.activity(rows.map((r) => r.id), "dragged");
      if (project) void markUsed(rows, project.name, true);
    });
  } catch (e) {
    draggingOut = false;
    toast(`Drag failed: ${(e as Error).message ?? e}`);
  }
}

els.rows.addEventListener("dragstart", (e) => {
  e.preventDefault(); // replace the web drag with a native file drag
  const row = (e.target as HTMLElement).closest<HTMLElement>(".row");
  if (!row) return;
  const i = +row.dataset.i!;
  const rows = picked.has(i) && picked.size > 1 ? targets() : [results[i]]; // dragging one of several picked rows takes them all
  void dragOut(() => Promise.all(rows.map(dragPathFor)), rows);
});

// ---------------------------------------------------------------- favorites, collections, menu
async function toggleFav(i: number) {
  const r = results[i];
  if (!r) return;
  r.fav = r.fav ? 0 : 1;
  rowEl(i)?.querySelector(".star")?.classList.toggle("on", !!r.fav);
  try { await api.setInCollection(FAVORITES, r.id, !!r.fav); void refreshFacets(); } catch (e) { toast((e as Error).message); }
}

/** Mark a sound as not the one wanted here, or take the mark off. The assistant reads these marks, and the same
 *  search, run again, puts the sound last and leans away from sounds like it. */
let toldAboutNo = false;
async function toggleNo(i: number) {
  const r = results[i];
  if (!r) return;
  r.no = r.no ? 0 : 1;
  rowEl(i)?.classList.toggle("no", !!r.no);
  try {
    await api.judge(r.id, !!r.no, similar ? similar.label : els.q.value.trim());
    if (r.no && !toldAboutNo) { toldAboutNo = true; toast("Marked as not this. The assistant sees it, and this search will lean away from sounds like it."); }
  } catch (e) { toast((e as Error).message); }
}

function setSimilar(next: typeof similar) {
  similar = next;
  els.similarChip.hidden = !next;
  els.similarChip.textContent = next?.label ?? "";
  void runSearch();
}

function moreLikeThis(r: Row) {
  setSimilar({ label: `Like: ${r.name}`, run: () => api.similar(r.id, traits.params()) });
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

async function markUsed(rows: Row[], project: string, used: boolean) {
  try {
    await api.setUsage(rows.map((r) => r.id), project, used);
    for (const r of rows) {
      const list = (r.used_in ? r.used_in.split(", ") : []).filter((p) => p !== project);
      if (used) list.push(project);
      r.used_in = list.join(", ") || null;
      r.used = list.length ? 1 : 0;
    }
    toast(used ? `Marked ${rows.length === 1 ? "1 sound" : `${rows.length} sounds`} as used in ${project}` : `Removed the “used in ${project}” mark`);
    const cur = current && rows.find((r) => r.id === current!.id);
    if (cur) renderNow(cur);
  } catch (e) { toast((e as Error).message); }
}

function openRowMenu(x: number, y: number, i: number) {
  const r = results[i];
  const rows = targets();
  const many = rows.length > 1 ? ` (${rows.length} sounds)` : "";
  const fail = (e: unknown) => toast((e as Error).message);
  const inCollection = collectionId !== null && collectionId !== FAVORITES ? collectionId : null;
  const projects = facets.collections.filter((c) => c.id !== FAVORITES);
  const all = (fn: (row: Row) => Promise<unknown>) => Promise.all(rows.map(fn));
  showMenu(x, y, [
    [r.fav ? "Remove from Favorites" : "Add to Favorites", () => void toggleFav(i)],
    [r.no ? "Take off “Not this”" : "Not this", () => void toggleNo(i)],
    ...projects.map((c: Collection): MenuItem => [`Add to “${c.name}”${many}`, () => {
      all((row) => api.setInCollection(c.id, row.id, true)).then(() => { void refreshFacets(); toast(`Added to ${c.name}`); }, fail);
    }]),
    ...(inCollection !== null ? [[`Remove from this collection${many}`, () => {
      all((row) => api.setInCollection(inCollection, row.id, false)).then(() => { void refreshFacets(); void runSearch(); }, fail);
    }] as MenuItem] : []),
    ...projects.map((c: Collection): MenuItem => {
      const already = rows.every((row) => (row.used_in ?? "").split(", ").includes(c.name));
      return [already ? `Remove “used in ${c.name}” mark${many}` : `Mark as used in “${c.name}”${many}`, () => void markUsed(rows, c.name, !already)];
    }),
    [`Edit details…${many}`, () => openEdit()],
    ["More like this", () => moreLikeThis(r)],
    [`Add to layers${many}`, () => layers.add(rows.map((row) => ({ row, db: 0 })))],
    [`Show in ${fileManager}`, () => void revealRow(r).catch(fail)],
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
  if (els.libraries.open) void renderLibraries();
}

async function renderLibraries() {
  // Per library, how much of it sound matching covers; without it the column is left empty.
  const m = await api.matching().catch(() => null);
  const cover = new Map(m?.libraries.map((l) => [l.id, l]) ?? []);
  const matched = (id: number) => {
    const c = cover.get(id);
    if (!m || !c) return "";
    if (!m.built) return "not built";
    const parts = [c.waiting ? `${c.waiting.toLocaleString()} waiting` : c.matched ? "all" : "",
      c.unreadable ? `${c.unreadable.toLocaleString()} unreadable` : ""].filter(Boolean);
    return `<span class="${c.waiting ? "todo" : ""}" title="${c.matched.toLocaleString()} of ${c.total.toLocaleString()} sounds are in sound matching">${parts.join(", ")}</span>`;
  };
  const field = (l: Library, k: keyof Library, type = "text", ph = "") =>
    `<input data-id="${l.id}" data-k="${k}" type="${type}" value="${esc(l[k] ?? "")}" placeholder="${ph}" />`;
  els.libTable.innerHTML = `<div class="lt head"><span>Library</span><span>Files</span><span>Sound matching</span><span>Notes</span></div>` +
    facets.libraries.map((l) => `<div class="lt">
      <span title="${esc(l.name)}">${esc(l.name)}</span><span>${l.n.toLocaleString()}</span><span>${matched(l.id)}</span>
      ${field(l, "notes")}</div>`).join("") || `<p class="hint">No libraries yet. Add a folder below.</p>`;
}

els.libTable.addEventListener("change", async (e) => {
  const t = e.target as HTMLInputElement | HTMLSelectElement;
  const k = t.dataset.k;
  if (!k) return;
  try { await api.patchSource(+t.dataset.id!, { [k]: t.value }); await refreshFacets(); void runSearch(); } catch (err) { toast((err as Error).message); }
});

let scanWasRunning = false, embedRunning = false, embedWasRunning = false;
// False until the backend answers; in the downloaded app that includes the first-launch setup.
let ready = false;
const NOT_READY = "SFX Librarian is still starting up. The first launch takes a few minutes; try again when the list appears.";
let collectionsSeen: string | null = null;
async function pollStatus() {
  try {
    const s = await api.status();
    dragIcon = s.drag_icon;
    suggestions.setCount(s.suggestions);
    const em = s.embeddings;
    els.mode.hidden = !em.ready;
    const sc = s.scan;
    embedRunning = s.embed.running;
    $("lib-embed").textContent = embedRunning ? "Stop building sound matching" : "Build sound matching";
    // The app's own look for new files says nothing unless it finds some to index.
    const scanning = sc.running && !(sc.auto && sc.phase !== "indexing");
    if (embedRunning !== embedWasRunning && els.libraries.open) void renderLibraries();
    embedWasRunning = embedRunning;
    if (s.embed.running && !scanning) {
      els.scanStatus.textContent = s.embed.total ? `Listening to sounds: ${s.embed.done.toLocaleString()} / ${s.embed.total.toLocaleString()}` : "Preparing sound matching (the first time downloads a model)…";
    } else if (scanning) {
      const where = sc.root ? baseName(sc.root) : "";
      els.scanStatus.textContent = sc.phase === "indexing" ? `Indexing ${where}: ${sc.done.toLocaleString()} / ${sc.total.toLocaleString()}` : `Scanning ${where}…`;
    } else {
      els.scanStatus.textContent = sc.error ? `Scan failed: ${sc.error}`
        : s.embed.error ? `Sound matching stopped: ${s.embed.error}`
        : em.error ? `Sound matching unavailable: ${em.error}`
        : em.loading ? (em.to_read ? `Loading sound matching: ${Math.floor((100 * (em.read ?? 0)) / em.to_read)}%` : "Loading the sound-matching model…")
        // A few files can never be read, so "all" is never quite reached: stay quiet from 99% up.
        : em.embedded > 0 && em.embedded < em.total * 0.99 ? `Sound matching covers ${em.embedded.toLocaleString()} of ${em.total.toLocaleString()} sounds`
        : s.features.measured > 0 && s.features.measured < s.features.total * 0.99 ? `Measured ${s.features.measured.toLocaleString()} of ${s.features.total.toLocaleString()} sounds` : "";
    }
    if (scanWasRunning && !sc.running) {
      const n = sc.last ?? {}, added = (n.new ?? 0) + (n.updated ?? 0);
      if (!sc.auto) { await refreshFacets(); void runSearch(); toast("Scan finished"); }
      // Found by the app's own look: the list on screen is left as it is.
      else if (added || n.missing || n.moved) { await refreshFacets(); if (added) toast(`${added.toLocaleString()} new ${added === 1 ? "sound" : "sounds"} added from your library folders`); }
    }
    scanWasRunning = sc.running;
    // Collections changed from outside this window (another program, the command line): show them.
    if (s.counted && s.collections !== undefined) {
      if (collectionsSeen !== null && s.collections !== collectionsSeen) void refreshFacets();
      collectionsSeen = s.collections;
    }
    return true;
  } catch {
    els.scanStatus.textContent = ready ? "Backend not running" : "" // while starting, the list area says what is happening;
    return false;
  }
}

// ---------------------------------------------------------------- match a file, suggestions
// ---------------------------------------------------------------- files dropped on the window
// A folder becomes a library, a sound lists the library sounds like it, a video goes to the assistant to spot.
const SOUND_EXTS = new Set(["wav", "bwf", "aif", "aiff", "flac", "mp3", "ogg", "w64", "m4a", "caf"]);
const VIDEO_EXTS = new Set(["mov", "mp4", "m4v", "mkv", "webm", "avi", "mxf"]);
async function dropped(paths: string[]) {
  if (!ready) { toast(NOT_READY); return; }
  const ext = (p: string) => (p.includes(".") ? p.split(".").pop()!.toLowerCase() : "");
  const base = baseName;
  const video = paths.find((p) => VIDEO_EXTS.has(ext(p)));
  const sound = paths.find((p) => SOUND_EXTS.has(ext(p)));
  const others = paths.filter((p) => !VIDEO_EXTS.has(ext(p)) && !SOUND_EXTS.has(ext(p)));
  let added = 0;
  for (const p of others) {
    try { await api.addRoot(p); added++; } catch { /* not a folder */ }
  }
  if (added) {
    await refreshFacets();
    await api.scan();
    scanWasRunning = true;
    toast(added === 1 ? `Added the library “${base(others[0])}”; scanning it now` : `Added ${added} libraries; scanning them now`);
    void pollStatus();
  } else if (video) {
    chat.prefill(`Spot this video: ${video}`);
  } else if (sound) {
    setSimilar({ label: `Like: ${base(sound)}`, run: () => api.similarFile(sound) });
  } else {
    toast("Drop a folder of sounds to add it as a library, a sound to find ones like it, or a video to spot it.");
  }
}
if (inTauri) {
  void getCurrentWebview().onDragDropEvent((ev) => {
    const hint = $("drop-hint");
    if (draggingOut) {
      hint.hidden = true;
      const p = ev.payload;
      if (p.type === "enter" || p.type === "over") markDropTarget(...targetAt(p.position.x, p.position.y));
      else if (p.type === "leave") markDropTarget(null);
      else if (p.type === "drop") {
        const [id, tray] = targetAt(p.position.x, p.position.y);
        markDropTarget(id, tray); // kept until the drag's own end is told, so it is not also counted as used
        if (id !== null && dragged.length) void dropOnCollection(id, dragged);
        else if (tray && dragged.length) layers.add(dragged.map((row) => ({ row, db: 0 })));
      }
      return;
    }
    if (ev.payload.type === "enter" || ev.payload.type === "over") hint.hidden = false;
    else if (ev.payload.type === "leave") hint.hidden = true;
    else if (ev.payload.type === "drop") { hint.hidden = true; void dropped(ev.payload.paths).catch((e) => toast((e as Error).message)); }
  });
}

$("btn-match").addEventListener("click", async () => {
  try {
    const { path } = await api.pickFile("audio");
    if (path) setSimilar({ label: `Like: ${baseName(path)}`, run: () => api.similarFile(path) });
  } catch (e) { toast((e as Error).message); }
});
const suggestions = initSuggest({
  play: (id) => api.files([id]).then((res) => { if (res.results[0]) loadSound(res.results[0], true); }, (e) => toast(e.message)),
  changed: () => { void refreshFacets(); void runSearch(); void pollStatus(); },
  toast,
});

// ---------------------------------------------------------------- layers, SoundCraft
/** Something that opens a session in SoundCraft: when the app is not in the usual places, ask where it is and try again. */
const inSoundcraft = (run: () => Promise<{ problems: string[] }>) => void (async () => {
  toast("Opening the session in SoundCraft…");
  const report = (r: { problems: string[] }) => { if (r.problems.length) toast(`Opened in SoundCraft; ${r.problems.length} ${r.problems.length === 1 ? "step was" : "steps were"} skipped: ${r.problems[0]}`); };
  try {
    report(await run());
  } catch (e) {
    if (!/not found/.test((e as Error).message)) throw e;
    toast("SoundCraft was not found. Choose where it is.");
    const { path } = await api.pickFile("app");
    if (!path) return;
    await api.soundcraftChoose(path);
    report(await run());
  }
})().catch((e) => toast(e.message));

const layers = initLayers($("layers"), {
  toast,
  drag: (paths, rows) => void dragOut(paths, rows),
  path: (r) => dragPathFor(r),
  soundcraft: inSoundcraft,
  solo: (r, start, end) => { loadSound(r, start === undefined); if (start !== undefined) { void playFrom(start); stopAt = end ?? null; } },
});

// ---------------------------------------------------------------- assistant
const chat = initChat({
  selected: () => targets().map((r) => r.id),
  layers: (given) => void api.files(given.map((l) => l.id)).then((res) => {
    const rows = new Map(res.results.map((r) => [r.id, r]));
    layers.replace(given.filter((l) => rows.has(l.id)).map((l) => ({ row: rows.get(l.id)!, db: l.db, start: l.start, end: l.end })));
  }).catch((e) => toast((e as Error).message)),
  show: (ids, title, starts, group) => setSimilar({ label: title, group, run: async () => {
    const res = await api.files(ids);
    // The assistant pointed at one part of some of these files: they play from there.
    if (starts) for (const r of res.results) if (starts[r.id] !== undefined) r.match_start = starts[r.id];
    return res;
  } }),
  soundcraft: (folder) => inSoundcraft(() => api.soundcraftOpen(folder)),
  play: (id, at, end) => {
    // One part of the file (a hit the assistant pointed at): from `at`, and no further than `end`.
    const part = () => { if (at !== undefined) { void playFrom(at); stopAt = end !== undefined && end > at ? end : null; } };
    const i = results.findIndex((r) => r.id === id);
    if (i >= 0) { select(i, at === undefined); part(); return; }
    api.files([id]).then((res) => { if (res.results[0]) { loadSound(res.results[0], at === undefined); part(); } else toast(`Sound #${id} is not in the index`); },
      (e) => toast(e.message));
  },
  drag: (id, at, end) => void (async () => {
    const r = results.find((x) => x.id === id) ?? (current?.id === id ? current : (await api.files([id])).results[0]);
    if (!r) { toast(`Sound #${id} is not in the index`); return; }
    const part = at !== undefined && end !== undefined && end > at;
    await dragOut(async () => [part ? (await api.regionPath(id, at, end)).path : await dragPathFor(r)], [r]);
  })().catch((e) => toast(e.message)),
  refresh: () => void refreshFacets(),
});

// ---------------------------------------------------------------- events
let debounce = 0;
els.q.addEventListener("input", () => {
  clearTimeout(debounce);
  if (similar) { similar = null; els.similarChip.hidden = true; } // typing goes back to text search
  debounce = window.setTimeout(runSearch, 80);
});
els.similarChip.addEventListener("click", () => setSimilar(null));
for (const el of [els.category, els.library, els.duration, els.channels, els.mode, els.sort]) el.addEventListener("change", () => void runSearch());

els.rows.addEventListener("click", (e) => {
  const t = e.target as HTMLElement;
  const row = t.closest<HTMLElement>(".row");
  if (!row) return;
  const i = +row.dataset.i!;
  if (t.hasAttribute("data-star")) void toggleFav(i);
  else select(i, els.auto.checked && !addKey(e) && !e.shiftKey, addKey(e) ? "toggle" : e.shiftKey ? "range" : "one");
});
els.rows.addEventListener("contextmenu", (e) => {
  const row = (e.target as HTMLElement).closest<HTMLElement>(".row");
  if (!row) return;
  e.preventDefault();
  select(+row.dataset.i!, false, picked.has(+row.dataset.i!) ? "keep" : "one");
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
  // A list put up by the assistant or by "More like this" gives way: the collection is what was asked for.
  if (similar) setSimilar(null); else void runSearch();
});
els.collections.addEventListener("contextmenu", (e) => {
  const c = (e.target as HTMLElement).closest<HTMLElement>(".coll");
  const id = c?.dataset.id ? +c.dataset.id : null;
  if (!id || id === FAVORITES) return;
  e.preventDefault();
  // Deleting a collection only removes the list; the sounds and their files are untouched.
  const name = c!.querySelector("span")!.textContent ?? "";
  const fail = (err: unknown) => toast((err as Error).message);
  showMenu(e.clientX, e.clientY, [
    ["Rename…", () => {
      renamingCollection = id;
      els.newCollection.value = name;
      els.newCollection.placeholder = "New name, then Enter";
      els.newCollection.focus();
      els.newCollection.select();
    }],
    ["Mark all its sounds as used in this project", () => {
      api.markCollectionUsed(id).then((r) => { toast(`${r.changed} sounds newly marked as used in ${r.project}`); void runSearch(); }, fail);
    }],
    [`Delete collection “${name}”`, async () => {
      try {
        await api.deleteCollection(id);
        if (collectionId === id) collectionId = null;
        await refreshFacets();
        void runSearch();
      } catch (err) { fail(err); }
    }],
  ]);
});
$<HTMLInputElement>("new-collection").addEventListener("keydown", async (e) => {
  const input = e.target as HTMLInputElement;
  const reset = () => { input.value = ""; input.placeholder = "+ New collection"; renamingCollection = null; input.blur(); };
  if (e.key === "Escape") { reset(); return; }
  if (e.key !== "Enter" || !input.value.trim()) return;
  try {
    if (renamingCollection !== null) await api.renameCollection(renamingCollection, input.value);
    else await api.createCollection(input.value);
    reset();
    await refreshFacets();
  } catch (err) { toast((err as Error).message); }
});
els.newCollection.addEventListener("blur", () => {
  if (renamingCollection !== null) { renamingCollection = null; els.newCollection.value = ""; els.newCollection.placeholder = "+ New collection"; }
});

// ---------------------------------------------------------------- edit details
const EDIT_FIELDS = ["cat_id", "category", "subcategory", "fx_name", "description", "keywords", "creator"] as const;
type EditField = (typeof EDIT_FIELDS)[number];
let editing: Row[] = [];
const editInput = (f: EditField) => els.edit.querySelector<HTMLInputElement | HTMLTextAreaElement>(`[data-f="${f}"]`)!;

function openEdit() {
  editing = targets();
  if (!editing.length) return;
  const one = editing.length === 1 ? editing[0] : null;
  $("edit-title").textContent = one ? "Edit details" : `Edit details of ${editing.length} sounds`;
  $("edit-hint").textContent = one ? one.name : "Only the fields you fill in are changed; the rest keep their own values.";
  for (const f of EDIT_FIELDS) {
    const input = editInput(f);
    input.value = one ? one[f] ?? "" : "";
    input.placeholder = one ? "" : "(unchanged)";
  }
  $("cat-list").innerHTML = facets.categories.map((c) => `<option value="${esc(c.name)}"></option>`).join("");
  els.edit.showModal();
}

async function saveEdit(writeIntoFiles: boolean) {
  const one = editing.length === 1 ? editing[0] : null;
  const fields: Record<string, string> = {};
  for (const f of EDIT_FIELDS) {
    const v = editInput(f).value.trim();
    // One sound: send what changed (emptying a field clears it). Several: send only what was filled in.
    if (one ? v !== (one[f] ?? "") : v !== "") fields[f] = v;
  }
  const ids = editing.map((r) => r.id);
  try {
    if (Object.keys(fields).length) {
      await api.editMetadata(ids, fields);
      for (const r of editing) {
        for (const [k, v] of Object.entries(fields)) r[k as EditField] = (k === "category" ? v.toUpperCase() : v) || null;
        r.user_edited = 1;
      }
    }
    els.edit.close();
    renderRows();
    const cur = current && editing.find((r) => r.id === current!.id);
    if (cur) renderNow(cur);
    if (writeIntoFiles) {
      toast(`Writing into ${ids.length === 1 ? "the file" : `${ids.length} files`}…`);
      const { results: res } = await api.writeBack(ids);
      const count = (s: string) => res.filter((x) => x.status === s).length;
      const problem = res.find((x) => x.status === "skipped" || x.status === "failed");
      toast([`${count("written")} written`, count("already up to date") && `${count("already up to date")} already up to date`,
        problem && `${count("skipped") + count("failed")} not written (${problem.name}: ${problem.detail})`].filter(Boolean).join(", "));
    } else if (Object.keys(fields).length) {
      toast(`Saved ${ids.length === 1 ? "1 sound" : `${ids.length} sounds`}`);
    }
    void refreshFacets();
  } catch (e) { toast((e as Error).message); }
}
$("edit-cancel").addEventListener("click", () => els.edit.close());
$("edit-save").addEventListener("click", () => void saveEdit(false));
$("edit-save-write").addEventListener("click", () => void saveEdit(true));

els.play.addEventListener("click", togglePlay);
els.loop.addEventListener("change", () => (audio.loop = els.loop.checked));
els.mono.addEventListener("change", () => { if (monoNode) monoNode.channelCount = els.mono.checked ? 1 : 2; });
els.vol.addEventListener("input", () => (audio.volume = +els.vol.value));
els.rate.addEventListener("input", applyRate);
els.rate.addEventListener("dblclick", () => { els.rate.value = "1"; applyRate(); });
els.reveal.addEventListener("click", () => { if (current) void revealRow(current).catch((e) => toast(e.message)); });

$("btn-libraries").addEventListener("click", () => {
  void renderLibraries();
  els.libraries.showModal();
});
$("lib-close").addEventListener("click", () => els.libraries.close());
$("lib-add").addEventListener("click", async () => {
  const input = $<HTMLInputElement>("lib-path");
  if (!input.value.trim()) return;
  try { await api.addRoot(input.value.trim()); input.value = ""; await refreshFacets(); toast("Folder added. Scan to index it."); } catch (e) { toast((e as Error).message); }
});
$("lib-choose").addEventListener("click", async () => {
  if (!ready) { toast(NOT_READY); return; }
  try {
    const { path } = await api.pickFile("folder");
    if (!path) return;
    await api.addRoot(path);
    await refreshFacets();
    await api.scan();
    scanWasRunning = true;
    toast("Library added; scanning it now");
    void pollStatus();
  } catch (e) { toast((e as Error).message); }
});
$("lib-scan").addEventListener("click", async () => { await api.scan(); scanWasRunning = true; void pollStatus(); });
$("lib-embed").addEventListener("click", async () => {
  try { await api.embed(embedRunning); toast(embedRunning ? "Stopping after the sounds in hand" : "Building sound matching in the background"); void pollStatus(); } catch (e) { toast((e as Error).message); }
});

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || els.libraries.open || els.edit.open) return;
  const t = e.target as HTMLElement;
  const inSearch = t === els.q;
  const typing = !inSearch && (t.tagName === "INPUT" && (t as HTMLInputElement).type !== "range" && (t as HTMLInputElement).type !== "checkbox" || t.tagName === "SELECT" || t.tagName === "TEXTAREA");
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
  else if (e.key === " ") { e.preventDefault(); if (e.shiftKey) layers.toggle(); else togglePlay(); }
  else if (/^[0-9]$/.test(e.key) && groupList.length) showGroup(e.key === "0" ? null : +e.key - 1);
  else if (k === "g") toggleGrouping();
  else if (k === "t") { if (sel >= 0) layers.add(targets().map((row) => ({ row, db: 0 }))); }
  else if (e.key === "Enter") { if (sel >= 0) { e.preventDefault(); void playFrom(0); } }
  else if (k === "f") void toggleFav(sel);
  else if (k === "x") void toggleNo(sel);
  else if (k === "e") { if (sel >= 0) { e.preventDefault(); openEdit(); } }
  else if (k === "a") { e.preventDefault(); chat.open(); }
  else if (k === "s") { if (results[sel]) moreLikeThis(results[sel]); }
  else if (k === "l") { els.loop.checked = !els.loop.checked; audio.loop = els.loop.checked; }
  else if (k === "m" && !els.mono.parentElement!.hidden) { els.mono.checked = !els.mono.checked; els.mono.dispatchEvent(new Event("change")); }
});

// ---------------------------------------------------------------- start
// The downloadable app offers its own updates: a button appears when the Releases page has a newer version.
const updateBtn = $<HTMLButtonElement>("btn-update");
async function checkForUpdate() {
  if (!inTauri || updateBtn.disabled) return;
  const version = await invoke<string | null>("update_check").catch(() => null); // offline: ask again later
  if (version) updateBtn.textContent = `Update to ${version}`;
  updateBtn.hidden = !version;
}
updateBtn.addEventListener("click", async () => {
  const label = updateBtn.textContent;
  updateBtn.disabled = true;
  updateBtn.textContent = "Updating…";
  try {
    await invoke("update_install"); // the app reopens itself as the new version
  } catch (e) {
    toast(`The update did not install: ${e}`);
    updateBtn.textContent = label;
    updateBtn.disabled = false;
  }
});

async function start() {
  audio.volume = +els.vol.value;
  requestAnimationFrame(tick);
  // The Mac app starts the backend itself; wait for it to answer.
  // Asked for before the backend is up: an update must be within reach even when the start is slow or stuck.
  void checkForUpdate();
  setInterval(checkForUpdate, 6 * 3600 * 1000);
  const began = Date.now();
  for (let i = 0; ; i++) {
    // The downloadable app installs its backend on first launch and says so here. A setup problem comes
    // first: a backend may be answering that is not this user's (the app open in another account).
    const setup = inTauri ? await invoke<string>("setup_state").catch(() => "") : "";
    // A backend that has the port but is not answering yet must not hold up what the window says.
    const answered = await Promise.race([pollStatus(), new Promise<boolean>((r) => setTimeout(() => r(false), 2000))]);
    if (!setup.startsWith("failed: ") && answered) break;
    // Under the message: what the setup is doing right now (its log's latest line), or how long the start has taken.
    const working = setup === "installing" || setup === "updating" || setup === "checking";
    const secs = Math.round((Date.now() - began) / 1000);
    const line = (working || setup === "starting") && inTauri ? await invoke<string>("setup_detail").catch(() => "") : "";
    const detail = setup === "starting" ? [line, secs >= 3 ? `${secs} s` : ""].filter(Boolean).join("  ·  ") : line;
    showEmpty(setup === "installing" ? "Setting up for first use: downloading the search engine (about 1.5 GB). This takes a few minutes and happens once."
      : setup === "updating" ? "Finishing the update: bringing the search engine in line with the new version…"
      : setup === "checking" ? "Checking the search engine…"
      : setup === "starting" ? (i < 80 ? "Starting the search engine…" : "Starting the search engine. The first start after setup can take a minute or two.")
      : setup.startsWith("failed: ") ? `Setup problem: ${setup.slice(8)}`
      : i < 80 ? "Starting the search backend…" : "The search backend is not answering on port 47810. Start it with: uv run sfx serve", detail);
    await new Promise((r) => setTimeout(r, 250));
  }
  ready = true;
  els.q.value = new URLSearchParams(location.search).get("q") ?? ""; // lets a link or script open the app on a query
  // The list and the filter menus are asked for together: neither waits for the other.
  await Promise.all([runSearch(), refreshFacets()]);
  void layers.restore();
  els.q.focus();
  setInterval(pollStatus, 2000);
}
void start();
