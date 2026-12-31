// The Sound filter: what is in a sound and where it was heard from, as the matching model reads it.
export const HAS = ["engine", "voices", "birds", "water", "wind", "insects"] as const;
export type Trait = (typeof HAS)[number];
export const HAS_LABEL: Record<Trait, string> = { engine: "engines", voices: "voices", birds: "birds", water: "water", wind: "wind", insects: "insects" };
const SIDES = [["distance", "Distance", ["close", "distant"]], ["room", "Room", ["dry", "reverberant"]], ["place", "Place", ["indoors", "outdoors"]]] as const;
type Side = (typeof SIDES)[number][0];

export function initTraits(button: HTMLButtonElement, pop: HTMLElement, changed: () => void) {
  const has = new Map<Trait, "with" | "without">();
  const side = new Map<Side, string>();

  const plain = button.title;

  const params = () => ({
    has: [...has].filter(([, v]) => v === "with").map(([k]) => k as string),
    without: [...has].filter(([, v]) => v === "without").map(([k]) => k as string),
    distance: side.get("distance"), room: side.get("room"), place: side.get("place"),
  });
  const active = () => has.size + side.size > 0;

  function render() {
    const said = [...side.values(), ...[...has].map(([k, v]) => `${v === "with" ? "" : "no "}${HAS_LABEL[k]}`)];
    button.textContent = said.length ? said.join(", ") : "Sound";
    button.title = `${plain}${said.length ? `\nNow: ${said.join(", ")}` : ""}`;
    button.classList.toggle("on", said.length > 0);
    pop.innerHTML = `<div class="tr-row"><span>In it</span><div>` + HAS.map((t) => {
      const v = has.get(t);
      return `<button data-has="${t}" class="${v ?? ""}">${v === "with" ? "with " : v === "without" ? "no " : ""}${HAS_LABEL[t]}</button>`;
    }).join("") + `</div></div>` + SIDES.map(([key, label, opts]) => `<div class="tr-row"><span>${label}</span><div>` +
      opts.map((o) => `<button data-side="${key}" data-v="${o}" class="${side.get(key) === o ? "with" : ""}">${o}</button>`).join("") + `</div></div>`).join("") +
      `<p class="hint">Click a thing once for sounds with it, twice for sounds without it. Where the name does not say, it is read from the sound: right about four times in five for distance and place, more often for what is in it. Room works on hits and footsteps, less on ambiences and designed sounds.</p>` +
      `<div class="tr-end"><button data-clear class="ghost"${active() ? "" : " disabled"}>Clear</button></div>`;
  }

  button.addEventListener("click", () => {
    pop.hidden = !pop.hidden;
    const b = button.getBoundingClientRect();
    pop.style.left = `${Math.min(b.left, innerWidth - pop.offsetWidth - 8)}px`;
    pop.style.top = `${b.bottom + 4}px`;
  });
  document.addEventListener("mousedown", (e) => { if (!pop.contains(e.target as Node) && e.target !== button) pop.hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) { pop.hidden = true; e.stopPropagation(); } }, true);
  pop.addEventListener("click", (e) => {
    const t = (e.target as HTMLElement).closest<HTMLButtonElement>("button");
    if (!t) return;
    if (t.dataset.has) {
      const k = t.dataset.has as Trait, v = has.get(k);
      if (!v) has.set(k, "with"); else if (v === "with") has.set(k, "without"); else has.delete(k);
    } else if (t.dataset.side) {
      const k = t.dataset.side as Side;
      if (side.get(k) === t.dataset.v) side.delete(k); else side.set(k, t.dataset.v!);
    } else { has.clear(); side.clear(); }
    render();
    changed();
  });
  render();
  return { params, active };
}
