// The assistant panel: a chat with Claude, which searches the library through the backend and puts its picks in the main list.
import { API } from "./api";

export interface ChatHooks {
  /** Ids of the sounds selected in the main list; sent along so "this one" means something. */
  selected: () => number[];
  /** Open a spotted video's session (the name of its spotting folder) in SoundCraft. */
  soundcraft: (folder: string) => void;
  /** Put these sounds in the main list. `starts` says, per sound id, where in the file the part the assistant means begins. */
  show: (ids: number[], title: string, starts?: Record<string, number>, grouped?: boolean) => void;
  /** Put sounds in the Layers tray, each at its level, in place of what is there. */
  layers: (layers: { id: number; db: number; start?: number; end?: number }[]) => void;
  /** Play a sound the assistant mentioned: from `at` seconds in, and no further than `end`, when it pointed at one part of the file. */
  play: (id: number, at?: number, end?: number) => void;
  /** Drag a sound the assistant mentioned out of the app: its file, or just the part from `at` to `end`. */
  drag: (id: number, at?: number, end?: number) => void;
  /** Collections changed. */
  refresh: () => void;
}

/** A list of sounds the assistant showed; with `soundcraft`, a spotted video (its folder) to open in SoundCraft instead. */
interface Picks { ids: number[]; title: string; soundcraft?: string; starts?: Record<string, number>; grouped?: boolean }
interface Saved { role: "user" | "claude"; text: string; picks: Picks[]; error: string | null }
interface ChatInfo { id: number; title: string; updated: number; hit?: string }

type ChatEvent =
  | { type: "chat"; id: number } | { type: "text"; text: string } | { type: "tool"; label: string }
  | { type: "show"; ids: number[]; title: string; soundcraft?: string; starts?: Record<string, number>; grouped?: boolean }
  | { type: "layers"; layers: { id: number; db: number; start?: number; end?: number }[] }
  | { type: "refresh" } | { type: "done" } | { type: "error"; message: string };

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const post = (path: string, body?: unknown) =>
  fetch(API + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

const clock = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, "0")}`;
/** Text with #123 turned into a link that plays that sound (and drags out as its file).
 *  #123@12.4 is one sound inside the file, starting 12.4 seconds in: its link plays from there. With an end,
 *  #123@12.4-12.9, it plays just that part and drags out as just that part. */
const linked = (text: string) =>
  text.split(/(#\d+(?:@\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)?\b)/).map((part, i) => {
    if (i % 2 === 0) return esc(part);
    const [id, span] = part.slice(1).split("@");
    if (!span) return `<a data-play="${id}" draggable="true" title="Click to play. Drag it into your DAW.">${part}</a>`;
    const [at, end] = span.split("-");
    return end && +end > +at
      ? `<a data-play="${id}" data-at="${at}" data-end="${end}" draggable="true" title="Click to play just this part. Drag it into your DAW as just this part.">#${id} at ${clock(+at)}</a>`
      : `<a data-play="${id}" data-at="${at}" draggable="true" title="Click to play from here. Drag it into your DAW (the whole file).">#${id} at ${clock(+at)}</a>`;
  }).join("");
/** Claude's text: sounds linked, **bold** kept. A sound named in bold is still a link. */
const rich = (text: string) =>
  text.split(/(\*\*[^*\n]+\*\*)/).map((part, i) => (i % 2 === 0 ? linked(part) : `<b>${linked(part.slice(2, -2))}</b>`)).join("");

export function initChat(hooks: ChatHooks) {
  const panel = $("chat"), log = $("chat-log"), input = $<HTMLTextAreaElement>("chat-input"), send = $<HTMLButtonElement>("chat-send");
  const toggle = $("btn-chat"), past = $("chat-history"), pastBtn = $("chat-past");
  const list = $("chat-list"), find = $<HTMLInputElement>("chat-search");
  const lists: Picks[] = [];
  let busy = false;
  // The saved chat on screen; null until a new chat's first message is sent.
  let chatId: number | null = +(localStorage.getItem("chat-id") ?? 0) || null;
  const setChat = (id: number | null) => { chatId = id; localStorage.setItem("chat-id", id ? String(id) : ""); };

  const setOpen = (open: boolean) => {
    panel.hidden = !open;
    toggle.classList.toggle("on", open);
    localStorage.setItem("chat-open", open ? "1" : "");
    if (open) { input.focus(); void checkAccount(); }
  };
  const add = (cls: string, html = "") => {
    const el = document.createElement("div");
    el.className = `msg ${cls}`;
    el.innerHTML = html;
    log.append(el);
    log.scrollTop = log.scrollHeight;
    return el;
  };
  const setBusy = (b: boolean) => { busy = b; send.textContent = b ? "Stop" : "Send"; };
  const chip = (p: Picks) => {
    lists.push(p);
    const el = document.createElement("button");
    el.className = "picks";
    el.dataset.list = String(lists.length - 1);
    el.textContent = p.soundcraft ? `Open in SoundCraft: ${p.title}` : `Show in list: ${p.title} · ${p.ids.length} ${p.ids.length === 1 ? "sound" : "sounds"}`;
    el.title = p.soundcraft ? "Open this video's session in SoundCraft: the video, a marker per cue, the candidates on tracks and the alternates on playlists" : "Show these in the list again";
    return el;
  };
  // A reply that names sounds (#123) gets a button for them too, so they can be listed even when the assistant
  // did not put them in the list itself. Not repeated when the reply already has a button for the same sounds.
  const named = (el: HTMLElement, text: string, picks: Picks[]) => {
    const ids = [...new Set([...text.matchAll(/#(\d+)\b/g)].map((m) => +m[1]))];
    const same = (p: Picks) => !p.soundcraft && p.ids.length === ids.length && ids.every((id) => p.ids.includes(id));
    if (ids.length > 1 && !picks.some(same)) el.append(chip({ ids, title: "Sounds named in this reply" }));
  };
  const errEl = (msg: string) => { const el = document.createElement("div"); el.className = "err"; el.textContent = msg; return el; };
  const clear = () => { log.innerHTML = ""; lists.length = 0; };

  // ---- past chats
  const when = (t: number) => {
    const d = new Date(t * 1000), sameYear = d.getFullYear() === new Date().getFullYear();
    return d.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", ...(sameYear ? {} : { year: "numeric" }) });
  };
  let listing = 0;
  async function listPast() {
    const q = find.value.trim(), mine = ++listing;
    try {
      const chats: ChatInfo[] = await (await fetch(`${API}/chats?q=${encodeURIComponent(q)}`)).json();
      if (mine !== listing) return; // a newer search has gone out
      list.innerHTML = chats.map((c) =>
        `<div class="hrow${c.id === chatId ? " on" : ""}" data-chat="${c.id}" title="${esc(c.title)}"><span class="htitle">${esc(c.title)}</span>` +
        `<span class="hmeta">${when(c.updated)}</span><button class="ghost hbtn" data-rename="${c.id}" title="Rename">✎</button>` +
        `<button class="ghost hbtn" data-del="${c.id}" title="Delete this chat">✕</button>` +
        (c.hit ? `<span class="hhit">${esc(c.hit)}</span>` : "") + `</div>`,
      ).join("") || `<div class="hint">${q ? "No past chat mentions that." : "No saved chats yet."}</div>`;
    } catch (e) {
      list.innerHTML = `<div class="hint">Could not load past chats: ${esc((e as Error).message)}</div>`;
    }
  }
  async function showPast(on: boolean) {
    past.hidden = !on;
    log.hidden = on;
    pastBtn.classList.toggle("on", on);
    if (on) { await listPast(); find.focus(); }
  }
  /** Turn a row's title into a text box; Enter or clicking away saves, Escape leaves it. */
  function rename(row: HTMLElement, id: number) {
    const title = row.querySelector<HTMLElement>(".htitle")!;
    const box = document.createElement("input");
    box.type = "text";
    box.className = "hedit";
    box.value = title.textContent ?? "";
    title.replaceWith(box);
    box.focus();
    box.select();
    let done = false;
    const finish = async (save: boolean) => {
      if (done) return;
      done = true;
      const name = box.value.trim();
      if (save && name && name !== title.textContent)
        await fetch(`${API}/chats/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: name }) }).catch(() => null);
      void listPast();
    };
    box.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") void finish(true); else if (e.key === "Escape") void finish(false); });
    box.addEventListener("blur", () => void finish(true));
  }
  async function openChat(id: number, mark = "") {
    if (busy) void post("/chat/stop");
    const r = await fetch(`${API}/chats/${id}`).catch(() => null);
    if (!r || !r.ok) { if (r?.status === 404 && id === chatId) setChat(null); return; }
    const saved: { messages: Saved[] } = await r.json();
    clear();
    setChat(id);
    for (const m of saved.messages) {
      if (m.role === "user") { add("user", esc(m.text)); continue; }
      const el = add("claude");
      if (m.text) { const body = document.createElement("div"); body.innerHTML = rich(m.text); el.append(body); }
      for (const p of m.picks) el.append(chip(p));
      named(el, m.text ?? "", m.picks);
      if (m.error) el.append(errEl(m.error));
    }
    void showPast(false);
    log.scrollTop = log.scrollHeight;
    // Opened from a search: go to the first message that has the word.
    const hit = mark && [...log.querySelectorAll<HTMLElement>(".msg")].find((el) => el.textContent!.toLowerCase().includes(mark.toLowerCase()));
    if (hit) { hit.classList.add("hit"); hit.scrollIntoView({ block: "center" }); }
  }

  async function ask(message: string) {
    add("user", esc(message));
    setBusy(true);
    const reply = add("claude");
    const body = document.createElement("div"), status = document.createElement("div");
    status.className = "status";
    status.textContent = "Thinking…";
    reply.append(body, status);
    let text = "";
    const shown: Picks[] = [];
    const fail = (msg: string) => reply.append(errEl(msg));
    const handle = (ev: ChatEvent) => {
      const pinned = log.scrollTop + log.clientHeight > log.scrollHeight - 40;
      if (ev.type === "chat") setChat(ev.id);
      else if (ev.type === "text") { text += ev.text; body.innerHTML = rich(text); status.textContent = ""; }
      else if (ev.type === "tool") status.textContent = `${ev.label}…`;
      else if (ev.type === "show") {
        shown.push({ ids: ev.ids, title: ev.title, soundcraft: ev.soundcraft, starts: ev.starts, grouped: ev.grouped });
        reply.insertBefore(chip(shown[shown.length - 1]), status);
        if (!ev.soundcraft) hooks.show(ev.ids, ev.title, ev.starts, ev.grouped);
      } else if (ev.type === "layers") hooks.layers(ev.layers);
      else if (ev.type === "refresh") hooks.refresh();
      else if (ev.type === "error") { fail(ev.message); void checkAccount(); }
      if (pinned) log.scrollTop = log.scrollHeight;
    };
    try {
      let r = await post("/chat", { message, selected: hooks.selected(), chat_id: chatId });
      if (r.status === 404 && chatId !== null) {   // the remembered chat was deleted, or belongs to another index: start a new one
        setChat(null);
        r = await post("/chat", { message, selected: hooks.selected(), chat_id: null });
      }
      if (r.status === 401) { fail((await r.json()).detail); known = false; allow(false); }
      else if (!r.ok || !r.body) throw new Error((await r.json().catch(() => null))?.detail ?? r.statusText);
      else {
        const reader = r.body.getReader(), decoder = new TextDecoder();
        let buf = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          for (let i; (i = buf.indexOf("\n\n")) >= 0; buf = buf.slice(i + 2)) {
            const line = buf.slice(0, i);
            if (line.startsWith("data: ")) handle(JSON.parse(line.slice(6)));
          }
        }
      }
    } catch (e) {
      fail(`Could not reach the assistant: ${(e as Error).message}`);
    }
    status.remove();
    if (text) named(reply, text, shown);
    if (!reply.textContent) reply.remove();
    setBusy(false);
    input.focus();
  }

  // ---- sign-in: shown when Claude has no account or key to use on this computer
  const signin = $("chat-signin"), signinBtn = $<HTMLButtonElement>("chat-signin-btn"), signinText = signin.querySelector("span")!;
  const signedIn = async () => {
    try { return !!(await (await fetch(`${API}/assistant/account`)).json()).signed_in; } catch { return null; } // backend not up yet
  };
  const SIGN_IN = "Sign in with your Claude account to use the assistant. It finds sounds from a description and can spot a video.";
  // Until the sign-in is known to be there, the panel shows only this message: no chat, nothing to type into.
  const allow = (state: boolean | null, note = "Checking whether Claude is signed in…") => {
    panel.classList.toggle("locked", !state);
    signin.hidden = !!state;
    signinText.textContent = state === false ? SIGN_IN : note;
    signinBtn.hidden = state !== false;
    if (state && !panel.hidden) input.focus();
  };
  let waiting = 0, known: boolean | null = null;
  async function checkAccount() {
    if (waiting) return;
    if (!known) allow(known);
    known = await signedIn();
    if (waiting) return;
    allow(known, "The assistant will be here once the app has finished starting up.");
    if (known === null) setTimeout(() => void checkAccount(), 2000);
  }
  signinBtn.addEventListener("click", async () => {
    const r = await post("/assistant/sign-in").catch(() => null);
    if (!r?.ok) { signinText.textContent = "Could not start the sign-in. Quit SFX Librarian, open it again and try once more."; return; }
    signinText.textContent = "A terminal window has opened and your browser will follow. Sign in there; this panel changes by itself when you are done.";
    signinBtn.hidden = true;
    const mine = ++waiting;
    for (let i = 0; i < 200 && mine === waiting; i++) {   // about ten minutes
      await new Promise((res) => setTimeout(res, 3000));
      if (await signedIn()) break;
    }
    if (mine !== waiting) return;
    waiting = 0;
    known = null;
    void checkAccount();
  });

  const submit = () => {
    if (busy) { void post("/chat/stop"); return; }
    const message = input.value.trim();
    if (!message) return;
    input.value = "";
    void showPast(false);
    void ask(message);
  };

  $("chat-form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) submit(); }
    else if (e.key === "Escape") input.blur();
  });
  log.addEventListener("click", (e) => {
    const t = e.target as HTMLElement;
    const num = (v?: string) => (v === undefined ? undefined : +v);
    if (t.dataset.play) hooks.play(+t.dataset.play, num(t.dataset.at), num(t.dataset.end));
    else if (t.dataset.list) { const l = lists[+t.dataset.list]; if (l.soundcraft) hooks.soundcraft(l.soundcraft); else hooks.show(l.ids, l.title, l.starts, l.grouped); }
  });
  // A sound named in the chat drags out like a row of the list, whatever the list shows by now.
  log.addEventListener("dragstart", (e) => {
    const t = e.target as HTMLElement;
    if (!t.dataset?.play) return;
    e.preventDefault(); // replace the web drag with a native file drag
    hooks.drag(+t.dataset.play, t.dataset.at === undefined ? undefined : +t.dataset.at, t.dataset.end === undefined ? undefined : +t.dataset.end);
  });
  $("chat-new").addEventListener("click", async () => {
    await post("/chat/reset").catch(() => null);
    clear();
    setChat(null);
    void showPast(false);
    input.focus();
  });
  pastBtn.addEventListener("click", () => void showPast(past.hidden === true));
  let typing = 0;
  find.addEventListener("input", () => { clearTimeout(typing); typing = window.setTimeout(() => void listPast(), 120); });
  find.addEventListener("keydown", (e) => { if (e.key === "Escape") { if (find.value) { find.value = ""; void listPast(); } else find.blur(); } });
  list.addEventListener("click", async (e) => {
    const t = e.target as HTMLElement;
    if (t.classList.contains("hedit")) return;
    if (t.dataset.rename) { rename(t.closest<HTMLElement>(".hrow")!, +t.dataset.rename); return; }
    if (t.dataset.del) {
      // Two clicks to delete: the first asks.
      if (!t.classList.contains("sure")) { t.classList.add("sure"); t.textContent = "Delete?"; return; }
      const id = +t.dataset.del;
      await fetch(`${API}/chats/${id}`, { method: "DELETE" }).catch(() => null);
      if (id === chatId) { clear(); setChat(null); }
      void listPast();
      return;
    }
    const row = t.closest<HTMLElement>("[data-chat]");
    if (row) void openChat(+row.dataset.chat!, find.value.trim().split(/\s+/)[0]);
  });
  $("chat-close").addEventListener("click", () => setOpen(false));
  toggle.addEventListener("click", () => setOpen(panel.hidden === true));
  setOpen(localStorage.getItem("chat-open") === "1");
  if (chatId) void openChat(chatId); // pick up where the last session left off

  return {
    open: () => setOpen(true),
    /** Open the panel with this text in the message box, ready to send. */
    prefill: (text: string) => { setOpen(true); void showPast(false); input.value = text; input.focus(); },
  };
}
