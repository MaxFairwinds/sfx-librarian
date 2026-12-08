// The review window for suggested details: categories and descriptions written for files that came without them.
import { api, type Suggestion } from "./api";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string | null | undefined) => (s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

export function initSuggest(hooks: { play: (id: number) => void; changed: () => void; toast: (msg: string) => void }) {
  const dialog = $<HTMLDialogElement>("suggest"), table = $("sg-table"), show = $<HTMLSelectElement>("sg-show");
  const open = $("btn-suggest");
  let likely = 0.25;

  async function load() {
    const [basis, state] = show.value.split(":");
    let data;
    try { data = await api.suggestions(basis, state); } catch (e) { hooks.toast((e as Error).message); return; }
    const s = data.summary;
    likely = s.likely_score;
    const applied = s.name.applied + s.sound.applied;
    $("sg-summary").textContent =
      `Waiting: ${s.name.new.toLocaleString()} from names, ${s.sound.new.toLocaleString()} from sound. ` +
      `Applied: ${applied.toLocaleString()}.` +
      (s.waiting ? ` ${s.waiting.toLocaleString()} more files have no suggestion yet (run “sfx suggest”).` : "");
    const set = (id: string, n: number, text: string) => { const b = $<HTMLButtonElement>(id); b.textContent = text; b.disabled = !n; };
    set("sg-apply-name", s.name.new, `Apply all ${s.name.new.toLocaleString()} from names`);
    set("sg-apply-likely", s.sound.new_likely, `Apply the ${s.sound.new_likely.toLocaleString()} likely ones from sound`);
    set("sg-apply-sound", s.sound.new, `Apply all ${s.sound.new.toLocaleString()} from sound`);
    set("sg-undo", applied, `Take all ${applied.toLocaleString()} applied out again`);
    const head = `<div class="sg head"><span>File</span><span>Library</span><span>Category</span><span>Description</span><span>Keywords</span><span class="num">Fit</span><span></span></div>`;
    table.innerHTML = head + (data.rows.map((r: Suggestion) =>
      `<div class="sg" data-id="${r.file_id}"><span class="sgname" data-play title="${esc(r.name)}">${esc(r.name)}</span>` +
      `<span title="${esc(r.library)}">${esc(r.library)}</span>` +
      `<span>${esc(r.has_category ?? [r.category, r.subcategory].filter(Boolean).join(" · "))}</span>` +
      `<span title="${esc(r.description)}">${esc(r.description)}</span><span title="${esc(r.keywords)}">${esc(r.keywords)}</span>` +
      `<span class="num${r.basis === "sound" && (r.score ?? 0) < likely ? " low" : ""}">${r.score === null ? "" : r.score.toFixed(2)}</span>` +
      (state === "new" ? `<span><button data-do="apply">Apply</button><button data-do="reject" class="ghost" title="Discard this suggestion">✕</button></span>`
        : `<span><button data-do="undo" class="ghost">Take out</button></span>`) + `</div>`).join("")
      || `<div class="hint">Nothing here.</div>`) +
      (data.rows.length >= 300 ? `<div class="hint">Showing the first 300.</div>` : "");
  }

  async function act(what: "apply" | "undo" | "reject", body: { ids?: number[]; basis?: string; min_score?: number }, label: string) {
    try {
      const { changed } = await api.suggestionsDo(what, body);
      hooks.toast(`${label}: ${changed.toLocaleString()} ${changed === 1 ? "file" : "files"}`);
    } catch (e) { hooks.toast((e as Error).message); }
    await load();
    hooks.changed();
  }

  $("sg-apply-name").addEventListener("click", () => void act("apply", { basis: "name" }, "Applied"));
  $("sg-apply-likely").addEventListener("click", () => void act("apply", { basis: "sound", min_score: likely }, "Applied"));
  $("sg-apply-sound").addEventListener("click", () => void act("apply", { basis: "sound" }, "Applied"));
  $("sg-undo").addEventListener("click", () => void act("undo", {}, "Taken out"));
  show.addEventListener("change", () => void load());
  table.addEventListener("click", (e) => {
    const t = e.target as HTMLElement, row = t.closest<HTMLElement>("[data-id]");
    if (!row) return;
    const id = +row.dataset.id!;
    if (t.hasAttribute("data-play")) hooks.play(id);
    else if (t.dataset.do) void act(t.dataset.do as "apply" | "undo" | "reject", { ids: [id] }, { apply: "Applied", undo: "Taken out", reject: "Discarded" }[t.dataset.do]!);
  });
  $("sg-close").addEventListener("click", () => dialog.close());
  open.addEventListener("click", () => { dialog.showModal(); void load(); });

  return {
    /** How many suggestions exist (waiting or applied); the button shows only when there are some. */
    setCount: (n: number) => { open.hidden = n === 0; open.textContent = "Suggestions"; },
  };
}
