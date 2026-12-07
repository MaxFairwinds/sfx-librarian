// The assistant panel: a chat with Claude, which searches the library through the backend and puts its picks in the main list.
import { API } from "./api";

export interface ChatHooks {
  /** Ids of the sounds selected in the main list; sent along so "this one" means something. */
  selected: () => number[];
  /** Put these sounds in the main list. */
  show: (ids: number[], title: string) => void;
  /** Play a sound the assistant mentioned. */
  play: (id: number) => void;
  /** Collections changed. */
  refresh: () => void;
}

type ChatEvent =
  | { type: "text"; text: string } | { type: "tool"; label: string } | { type: "show"; ids: number[]; title: string }
  | { type: "refresh" } | { type: "done" } | { type: "error"; message: string };

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const post = (path: string, body?: unknown) =>
  fetch(API + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

/** Claude's text, with #123 turned into a link that plays that sound and **bold** kept. */
const rich = (text: string) =>
  text.split(/(#\d+\b|\*\*[^*\n]+\*\*)/).map((part, i) =>
    i % 2 === 0 ? esc(part) : part[0] === "#" ? `<a data-play="${part.slice(1)}">${part}</a>` : `<b>${esc(part.slice(2, -2))}</b>`).join("");

export function initChat(hooks: ChatHooks) {
  const panel = $("chat"), log = $("chat-log"), input = $<HTMLTextAreaElement>("chat-input"), send = $<HTMLButtonElement>("chat-send");
  const toggle = $("btn-chat");
  const lists: { ids: number[]; title: string }[] = [];
  let busy = false;

  const setOpen = (open: boolean) => {
    panel.hidden = !open;
    toggle.classList.toggle("on", open);
    localStorage.setItem("chat-open", open ? "1" : "");
    if (open) input.focus();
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

  async function ask(message: string) {
    add("user", esc(message));
    setBusy(true);
    const reply = add("claude");
    const body = document.createElement("div"), status = document.createElement("div");
    status.className = "status";
    status.textContent = "Thinking…";
    reply.append(body, status);
    let text = "";
    const fail = (msg: string) => { const el = document.createElement("div"); el.className = "err"; el.textContent = msg; reply.append(el); };
    const handle = (ev: ChatEvent) => {
      const pinned = log.scrollTop + log.clientHeight > log.scrollHeight - 40;
      if (ev.type === "text") { text += ev.text; body.innerHTML = rich(text); status.textContent = ""; }
      else if (ev.type === "tool") status.textContent = `${ev.label}…`;
      else if (ev.type === "show") {
        lists.push(ev);
        const chip = document.createElement("button");
        chip.className = "picks";
        chip.dataset.list = String(lists.length - 1);
        chip.textContent = `${ev.title} · ${ev.ids.length} ${ev.ids.length === 1 ? "sound" : "sounds"}`;
        chip.title = "Show these in the list again";
        reply.insertBefore(chip, status);
        hooks.show(ev.ids, ev.title);
      } else if (ev.type === "refresh") hooks.refresh();
      else if (ev.type === "error") fail(ev.message);
      if (pinned) log.scrollTop = log.scrollHeight;
    };
    try {
      const r = await post("/chat", { message, selected: hooks.selected() });
      if (!r.ok || !r.body) throw new Error((await r.json().catch(() => null))?.detail ?? r.statusText);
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
    } catch (e) {
      fail(`Could not reach the assistant: ${(e as Error).message}`);
    }
    status.remove();
    if (!reply.textContent) reply.remove();
    setBusy(false);
    input.focus();
  }

  const submit = () => {
    if (busy) { void post("/chat/stop"); return; }
    const message = input.value.trim();
    if (!message) return;
    input.value = "";
    void ask(message);
  };

  $("chat-form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) submit(); }
    else if (e.key === "Escape") input.blur();
  });
  log.addEventListener("click", (e) => {
    const t = e.target as HTMLElement;
    if (t.dataset.play) hooks.play(+t.dataset.play);
    else if (t.dataset.list) { const l = lists[+t.dataset.list]; hooks.show(l.ids, l.title); }
  });
  $("chat-new").addEventListener("click", async () => {
    await post("/chat/reset").catch(() => null);
    log.innerHTML = "";
    lists.length = 0;
    input.focus();
  });
  $("chat-close").addEventListener("click", () => setOpen(false));
  toggle.addEventListener("click", () => setOpen(panel.hidden === true));
  setOpen(localStorage.getItem("chat-open") === "1");

  return { open: () => setOpen(true) };
}
