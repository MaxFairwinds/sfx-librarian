// The Layers tray: a few sounds played together, each at its own level, while others are auditioned over them. Beds go
// round until stopped; hits come once with each round of the longest bed, or once and done where there is no bed.
import { api, type Row } from "./api";

export interface Layer { row: Row; db: number; start?: number; end?: number }
interface Playing extends Layer { el: HTMLAudioElement; muted: boolean }
interface Kept { id: number; db: number; start?: number; end?: number; muted?: boolean }

export interface LayerHooks {
  toast: (msg: string) => void;
  /** Drag these out of the app; `paths` is asked for when the drag starts. */
  drag: (paths: () => Promise<string[]>, rows: Row[]) => void;
  /** The path a whole sound drags out as. */
  path: (r: Row) => Promise<string>;
  /** Run something that needs SoundCraft, asking where the app is when it is not found. */
  soundcraft: (run: () => Promise<{ problems: string[] }>) => void;
  /** Play one of them by itself in the main player. */
  solo: (r: Row, start?: number, end?: number) => void;
}

const MOST = 8, QUIETEST = -40;
const BED = 10; // seconds from which a layer is a bed; the same as BED in backend/sfx/audio.py
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

export function initLayers(tray: HTMLElement, hooks: LayerHooks) {
  let layers: Playing[] = [];
  let playing = false;
  let mixed: string | null = null; // the mix written last, until something about the layers changes
  let mixing = false;

  const gain = (l: Playing) => (l.muted || l.db <= QUIETEST ? 0 : Math.min(1, 10 ** (l.db / 20)));
  const length = (l: Layer) => (l.end ?? l.row.duration ?? 0) - (l.start ?? 0);
  const bed = (l: Layer) => length(l) >= BED;
  const body = () => layers.filter((l) => !l.muted).map((l) => ({ file_id: l.row.id, db: l.db, start: l.start, end: l.end }));
  const partPath = async (l: Playing) => (l.start !== undefined && l.end !== undefined ? (await api.regionPath(l.row.id, l.start, l.end)).path : hooks.path(l.row));

  function keep() {
    const kept: Kept[] = layers.map((l) => ({ id: l.row.id, db: l.db, start: l.start, end: l.end, muted: l.muted || undefined }));
    localStorage.setItem("layers", kept.length ? JSON.stringify(kept) : "");
  }

  function changed() { mixed = null; keep(); render(); }

  function render() {
    tray.hidden = !layers.length;
    tray.innerHTML = `<div class="lay-head"><button data-do="play" class="${playing ? "on" : ""}" title="Play the layers together (shift + space). The player below still plays over them.">${playing ? "Stop layers" : "Play layers"}</button>` +
      `<span class="spacer"></span><span class="lay-drag" draggable="true" data-drag="all" title="Drag every layer out as its own file">Drag all</span>` +
      (mixed ? `<span class="lay-drag ready" draggable="true" data-drag="mix" title="Drag the mix out as one WAV">Drag the mix</span>`
        : `<button data-do="mix" class="ghost" title="Write the layers, at these levels, as one WAV to drag out"${mixing ? " disabled" : ""}>${mixing ? "Mixing…" : "Mix to one file"}</button>`) +
      `<button data-do="soundcraft" class="ghost" title="A new SoundCraft session with a track per layer, at these levels">Open in SoundCraft</button>` +
      `<button data-do="clear" class="ghost">Clear</button></div><div class="lay-list">` +
      layers.map((l, i) => `<div class="lay${l.muted ? " muted" : ""}" data-i="${i}">
        <span class="lay-name" draggable="true" data-drag="one" title="${esc(l.row.name)}. Click to hear it alone, drag to take it out.">${esc(l.row.name)}</span>
        <em>${l.start !== undefined && l.end !== undefined ? `${clock(l.start)}–${clock(l.end)}` : clock(l.row.duration ?? 0)}</em>
        <input type="range" min="${QUIETEST}" max="0" step="1" value="${l.db}" title="Level" /><span class="lay-db">${l.db} dB</span>
        <button data-do="mute" class="ghost" title="Leave it out for now">${l.muted ? "Unmute" : "Mute"}</button><button data-do="remove" class="ghost" title="Take it out of the tray">✕</button></div>`).join("") + "</div>";
  }

  function make(l: Layer, muted = false): Playing {
    const el = new Audio(api.audioUrl(l.row.id));
    const p: Playing = { ...l, db: Math.max(QUIETEST, Math.min(0, Math.round(l.db))), el, muted };
    el.preload = "auto";
    el.loop = l.start === undefined && bed(l); // a part of a file is taken round by `turn`
    el.volume = gain(p);
    // A part starts at its beginning as soon as the file can be moved about in.
    if (l.start !== undefined) el.addEventListener("loadedmetadata", () => { el.currentTime = l.start!; }, { once: true });
    el.addEventListener("error", () => hooks.toast(`${l.row.name} cannot be played.`));
    return p;
  }
  function drop(p: Playing) { p.el.pause(); p.el.removeAttribute("src"); p.el.load(); }

  const rewind = (l: Playing) => { try { l.el.currentTime = l.start ?? 0; } catch { /* not loaded yet */ } };
  const begin = (l: Playing) => l.el.play().catch((e) => { if ((e as Error).name !== "AbortError") hooks.toast(`Cannot play ${l.row.name}: ${(e as Error).message}`); });

  let turning = 0, clockAt = 0, clockOf: Playing | undefined; // the longest bed, and where it was at the last look
  function turn() {
    for (const l of layers) {
      if (l.end === undefined || !(l.el.currentTime >= l.end || l.el.ended)) continue;
      if (!bed(l)) l.el.pause();
      else { rewind(l); if (l.el.paused) void begin(l); }
    }
    const heard = layers.filter((l) => !l.muted), hits = heard.filter((l) => !bed(l));
    const longest = heard.filter(bed).sort((a, b) => length(b) - length(a))[0];
    if (longest) {
      if (longest === clockOf && longest.el.currentTime < clockAt - 1) for (const l of hits) { rewind(l); void begin(l); }
      clockOf = longest; clockAt = longest.el.currentTime;
    } else if (hits.every((l) => (l.el.paused && l.el.currentTime > (l.start ?? 0)) || l.el.ended || l.el.error)) play(false);
  }
  function play(on: boolean) {
    playing = on;
    clearInterval(turning);
    clockOf = undefined;
    for (const l of layers) { if (on) void begin(l); else { l.el.pause(); rewind(l); } }
    if (on) turning = window.setInterval(turn, 40);
    render();
  }

  function add(what: Layer[]) {
    for (const l of what) {
      if (l.row.error) { hooks.toast(`${l.row.name} could not be read.`); continue; }
      if (layers.some((x) => x.row.id === l.row.id && x.start === l.start && x.end === l.end)) continue;
      if (layers.length >= MOST) { hooks.toast(`The tray holds ${MOST} layers.`); break; }
      const p = make(l);
      layers.push(p);
      if (playing) void begin(p);
    }
    changed();
  }
  function clear() { play(false); layers.forEach(drop); layers = []; changed(); }

  tray.addEventListener("click", (e) => {
    const t = e.target as HTMLElement, i = +(t.closest<HTMLElement>(".lay")?.dataset.i ?? -1), l = layers[i];
    const what = t.closest<HTMLElement>("[data-do]")?.dataset.do;
    if (what === "play") play(!playing);
    else if (what === "clear") clear();
    else if (what === "mute" && l) { l.muted = !l.muted; l.el.volume = gain(l); changed(); }
    else if (what === "remove" && l) { drop(l); layers.splice(i, 1); if (!layers.length) play(false); changed(); }
    else if (what === "soundcraft") hooks.soundcraft(() => api.layersSoundcraft(body()));
    else if (what === "mix") {
      const asked = JSON.stringify(body());
      mixing = true; render();
      api.layersExport(body()).then(({ path }) => {
        if (asked === JSON.stringify(body())) { mixed = path; hooks.toast("Mixed. Drag it out from the tray."); }
      }, (err) => hooks.toast((err as Error).message)).finally(() => { mixing = false; render(); });
    } else if (t.classList.contains("lay-name") && l) hooks.solo(l.row, l.start, l.end);
  });
  tray.addEventListener("input", (e) => {
    const t = e.target as HTMLInputElement, el = t.closest<HTMLElement>(".lay"), l = layers[+(el?.dataset.i ?? -1)];
    if (!l) return;
    l.db = +t.value;
    l.el.volume = gain(l);
    el!.querySelector(".lay-db")!.textContent = `${l.db} dB`;
  });
  tray.addEventListener("change", (e) => { if ((e.target as HTMLInputElement).type === "range") changed(); });
  tray.addEventListener("dragstart", (e) => {
    const t = (e.target as HTMLElement).closest<HTMLElement>("[data-drag]");
    if (!t) return;
    e.preventDefault(); // replace the web drag with a native file drag
    const l = layers[+(t.closest<HTMLElement>(".lay")?.dataset.i ?? -1)], heard = layers.filter((x) => !x.muted);
    if (t.dataset.drag === "one" && l) hooks.drag(async () => [await partPath(l)], [l.row]);
    else if (t.dataset.drag === "all" && heard.length) hooks.drag(() => Promise.all(heard.map(partPath)), heard.map((x) => x.row));
    else if (t.dataset.drag === "mix" && mixed) { const path = mixed; hooks.drag(async () => [path], heard.map((x) => x.row)); }
  });

  return {
    add,
    toggle: () => { if (layers.length) play(!playing); },
    /** Put these in the tray in place of what is there, not playing. */
    replace: (what: Layer[]) => { play(false); layers.forEach(drop); layers = what.slice(0, MOST).map((l) => make(l)); changed(); },
    /** Bring back what was in the tray when the app was last open. */
    restore: async () => {
      try {
        const kept: Kept[] = JSON.parse(localStorage.getItem("layers") || "[]");
        if (!kept.length) return;
        const rows = new Map((await api.files(kept.map((k) => k.id))).results.map((r) => [r.id, r]));
        layers = kept.filter((k) => rows.has(k.id)).map((k) => make({ row: rows.get(k.id)!, db: k.db, start: k.start, end: k.end }, !!k.muted));
        render();
      } catch { /* an old or broken note of them: start empty */ }
    },
  };
}
