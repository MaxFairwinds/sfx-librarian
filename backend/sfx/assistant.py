"""Chat assistant for the app: Claude, run through the Claude Agent SDK, with this library's search as its tools.

The SDK runs the Claude Code program that ships inside the `claude-agent-sdk` package, and that program signs in
the way Claude Code does on this Mac (the claude.ai subscription login), so no API key is involved. Claude gets no
file, shell or web tools here: only the functions in `_tools` below.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from contextlib import closing

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import config

MODEL = os.environ.get("SFX_ASSISTANT_MODEL", "claude-haiku-5-5")
MAX_SHOWN = 200
# Chats are kept apart from index.db, so replacing the index (say with one embedded on another Mac) keeps them.
CHATS_DB = config.HOME / "chats.db"

SYSTEM = """You are the assistant inside SFX Library, a Mac app a sound designer uses to find sound effects in \
their own libraries and drag them into Logic. You help them find the right clips.

How to work:
- Search with search_sounds. `query` is keywords matched against names, descriptions, categories and folder names: \
every word must match, so keep it to one to three words and try synonyms in separate searches. `meaning` is a short \
plain description of how the sound itself sounds ("heavy wooden door slamming in a large hall"); it is matched \
against the audio by a sound-matching model, so describe the sound, not the scene or the story. Using both in one \
call usually works best. Run several different searches before you answer when the first is thin or off target.
- similar_sounds finds sounds that sound like one you already have.
- When you have picks, call show_sounds with their ids, best first. That puts them in the app's main list, where the \
user can audition them and drag them into Logic. Do this whenever you recommend sounds; the user cannot act on ids alone.
- Only add sounds to a collection when the user asks you to.

How to answer:
- Refer to a sound by its id written as #123 followed by its name; the app turns #123 into a link that plays it.
- Be brief: a sentence or two, then at most a handful of picks with a few words each on why. No tables or headings.
- You only know what the tools return (names, descriptions, lengths, libraries). You cannot hear the audio, so say \
"described as" instead of claiming how something sounds, and never invent a sound or an id.
- If nothing fits, say so and say what you searched for.
- A note in square brackets at the start of a message tells you what the user has selected in the app; "this one" \
or "these" refers to it."""


# ---------------------------------------------------------------- what Claude sees of a sound

def _length(seconds) -> str:
    if seconds is None:
        return "?"
    m, s = divmod(float(seconds), 60)
    return f"{int(m)}:{s:04.1f}"


def _line(r: dict, full: bool = False) -> str:
    ch = {1: "mono", 2: "stereo"}.get(r["channels"], f"{r['channels']}ch" if r["channels"] else "")
    desc = (r["description"] or r["keywords"] or "").strip()
    if not full and len(desc) > 160:
        desc = desc[:157] + "..."
    parts = [f"#{r['id']}", r["name"], _length(r["duration"]), ch,
             " / ".join(x for x in (r["category"], r["subcategory"]) if x), r["library"] or "", desc]
    if r.get("match_start"):
        parts.append(f"match starts at {_length(r['match_start'])}")
    if r["commercial_use"] != 1:
        parts.append("NOT cleared for commercial use" if r["commercial_use"] == 0 else "license not confirmed")
    if full:
        parts += [f"keywords: {r['keywords']}" if r["keywords"] and r["description"] else "",
                  f"used in: {r['used_in']}" if r["used_in"] else "", "favorite" if r["fav"] else "", r["path"]]
    return " | ".join(p for p in parts if p)


def _text(text: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], **({"is_error": True} if error else {})}


# ---------------------------------------------------------------- the tools (plain functions, run in a thread)

def _named(c, table: str, name: str, what: str) -> int:
    row = c.execute(f"SELECT id FROM {table} WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
    if not row:
        names = ", ".join(r[0] for r in c.execute(f"SELECT name FROM {table} ORDER BY name"))
        raise ValueError(f"No {what} is called {name!r}. The {what}s are: {names or '(none)'}")
    return row[0]


def _search(a: dict) -> str:
    from . import api
    query, meaning = (a.get("query") or "").strip(), (a.get("meaning") or "").strip()
    if not query and not meaning:
        raise ValueError("Give a query, a meaning, or both.")
    with api.conn() as c:
        source = _named(c, "sources", a["library"], "library") if a.get("library") else None
        collection = _named(c, "collections", a["collection"], "collection") if a.get("collection") else None
    channels = {"mono": 1, "stereo": 2, "multichannel": 3}.get(a.get("channels") or "")
    res = api.search(q=query, mode="auto" if query else "semantic", category=a.get("category") or None,
                     source_id=source, commercial_only=bool(a.get("cleared_only")),
                     min_duration=a.get("min_seconds"), max_duration=a.get("max_seconds"), channels=channels,
                     sample_rate=None, collection_id=collection, include_duplicates=False,
                     limit=max(1, min(int(a.get("limit") or 15), 40)), offset=max(0, int(a.get("offset") or 0)),
                     meaning=meaning or None)
    if res["mode"] == "browse":  # no keywords, and matching by meaning is not available
        raise ValueError("Matching by meaning is not available right now (no sounds are embedded yet, or the "
                         "model is still loading). Search with `query` keywords instead.")
    if not res["results"]:
        return "No sounds match."
    head = {"any": "No sound matches every word; these match some of them.",
            "all": "Matched by keywords only.", "error": "The query could not be read."}.get(res["mode"], "")
    lines = [_line(r) for r in res["results"]]
    return "\n".join(filter(None, [head, f"{res['total']} found, showing {len(lines)}:", *lines]))


def _similar(a: dict) -> str:
    from . import api
    try:
        res = api.similar(file_id=int(a["sound_id"]), limit=max(1, min(int(a.get("limit") or 15), 40)))
    except HTTPException as e:
        raise ValueError(str(e.detail)) from e
    return "\n".join(_line(r) for r in res["results"]) or "Nothing in the library sounds close to it."


def _rows(ids: list) -> list[dict]:
    from . import api, search
    ids = [int(i) for i in ids]
    with api.conn() as c:
        found = search.rows_by_id(c, ids)
    return [found[i] for i in dict.fromkeys(ids) if i in found]


def _overview(_a: dict) -> str:
    from . import api
    f = api.facets()
    libs = [f"{x['name']} ({x['n']}{'' if x['commercial_use'] == 1 and not x['expired'] else ', not cleared'})"
            for x in f["libraries"] if x["n"]]
    return "\n".join([
        "Libraries: " + ("; ".join(libs) or "(none)"),
        "Categories: " + ("; ".join(f"{x['name']} ({x['n']})" for x in f["categories"]) or "(none)"),
        "Collections: " + ("; ".join(f"{x['name']} ({x['n']})" for x in f["collections"]) or "(none)"),
    ])


def _collect(a: dict) -> str:
    from . import api
    name, rows = (a.get("collection") or "").strip(), _rows(a.get("sound_ids") or [])
    if not name or not rows:
        raise ValueError("Give a collection name and at least one existing sound id.")
    with api.conn() as c:
        c.execute("INSERT OR IGNORE INTO collections (name) VALUES (?)", (name,))
        cid = _named(c, "collections", name, "collection")
        c.executemany("INSERT OR IGNORE INTO collection_items (collection_id, file_id) VALUES (?,?)",
                      [(cid, r["id"]) for r in rows])
        c.commit()
    return f"Added {len(rows)} sounds to the collection {name!r}."


_NUM, _STR, _IDS = {"type": "number"}, {"type": "string"}, {"type": "array", "items": {"type": "integer"}}


def _tools(emit):
    """The tool set for one conversation. `emit` sends an event to the chat window."""
    from claude_agent_sdk import tool

    def wrap(fn):
        async def handler(args):
            try:
                return _text(await asyncio.to_thread(fn, args))
            except (ValueError, KeyError, TypeError) as e:
                return _text(str(e), error=True)
        return handler

    async def show(args):
        rows = await asyncio.to_thread(_rows, (args.get("sound_ids") or [])[:MAX_SHOWN])
        if not rows:
            return _text("None of those ids exist.", error=True)
        emit({"type": "show", "ids": [r["id"] for r in rows], "title": (args.get("title") or "Assistant picks")[:80]})
        return _text(f"The app's list now shows these {len(rows)} sounds.")

    async def collect(args):
        out = await wrap(_collect)(args)
        emit({"type": "refresh"})
        return out

    return [
        tool("search_sounds", "Search the user's sound libraries by keywords, by a description of the sound, or both.",
             {"type": "object", "properties": {
                 "query": {**_STR, "description": "Keywords; every word must match. \"quoted phrase\", -exclude."},
                 "meaning": {**_STR, "description": "What the sound itself sounds like, in a short sentence."},
                 "category": {**_STR, "description": "Exact category name, from library_overview."},
                 "library": {**_STR, "description": "Exact library name, from library_overview."},
                 "collection": {**_STR, "description": "Only search inside this collection."},
                 "min_seconds": _NUM, "max_seconds": _NUM,
                 "channels": {"type": "string", "enum": ["mono", "stereo", "multichannel"]},
                 "cleared_only": {"type": "boolean", "description": "Only libraries cleared for commercial use."},
                 "limit": {"type": "integer", "description": "How many to return (default 15, at most 40)."},
                 "offset": {"type": "integer", "description": "Skip this many, to see further results."}}})(wrap(_search)),
        tool("similar_sounds", "Find sounds that sound like a given sound (compares the audio).",
             {"type": "object", "properties": {"sound_id": {"type": "integer"}, "limit": {"type": "integer"}},
              "required": ["sound_id"]})(wrap(_similar)),
        tool("sound_details", "Full description, keywords, file path and use history of sounds.",
             {"type": "object", "properties": {"sound_ids": _IDS}, "required": ["sound_ids"]})(
            wrap(lambda a: "\n".join(_line(r, full=True) for r in _rows(a["sound_ids"][:40])) or "No such sounds.")),
        tool("library_overview", "List the libraries, categories and collections, with how many sounds each has.",
             {"type": "object", "properties": {}})(wrap(_overview)),
        tool("show_sounds", "Put sounds in the app's main list, in the order given, so the user can audition and "
             "drag them.", {"type": "object", "properties": {
                 "sound_ids": _IDS, "title": {**_STR, "description": "A few words naming the list."}},
                 "required": ["sound_ids", "title"]})(show),
        tool("add_to_collection", "Add sounds to a collection, creating the collection if it does not exist. "
             "Only when the user asks.", {"type": "object", "properties": {"collection": _STR, "sound_ids": _IDS},
                                          "required": ["collection", "sound_ids"]})(collect),
    ]


def _activity(name: str, a: dict) -> str:
    """One line telling the user what Claude is doing."""
    what = name.rsplit("__", 1)[-1]
    if what == "search_sounds":
        return "Searching: " + " · ".join(str(a[k]) for k in ("query", "meaning") if a.get(k))
    return {"similar_sounds": f"Finding sounds like #{a.get('sound_id')}", "sound_details": "Reading details",
            "library_overview": "Looking over the libraries", "show_sounds": "Putting picks in the list",
            "add_to_collection": f"Adding to {a.get('collection')}"}.get(what, what)


# ---------------------------------------------------------------- saved chats

def _chats() -> sqlite3.Connection:
    config.HOME.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(CHATS_DB, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript("""
        CREATE TABLE IF NOT EXISTS chats (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, created REAL NOT NULL,
                                          updated REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY,
            chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            role TEXT NOT NULL, text TEXT NOT NULL, picks TEXT NOT NULL DEFAULT '[]', error TEXT, created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS messages_chat ON messages (chat_id, id);
    """)
    return c


def _new_chat(first_message: str) -> int:
    title = (first_message.splitlines() or [""])[0][:80] or "Chat"
    now = time.time()
    with closing(_chats()) as c, c:
        return c.execute("INSERT INTO chats (title, created, updated) VALUES (?,?,?)", (title, now, now)).lastrowid


def _save(chat_id: int, role: str, text: str, picks: list | None = None, error: str | None = None):
    now = time.time()
    with closing(_chats()) as c, c:
        c.execute("INSERT INTO messages (chat_id, role, text, picks, error, created) VALUES (?,?,?,?,?,?)",
                  (chat_id, role, text, json.dumps(picks or []), error, now))
        c.execute("UPDATE chats SET updated = ? WHERE id = ?", (now, chat_id))


def _messages(chat_id: int) -> list[dict]:
    with closing(_chats()) as c:
        return [{"role": r["role"], "text": r["text"], "picks": json.loads(r["picks"]), "error": r["error"]}
                for r in c.execute("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))]


def _history(chat_id: int) -> str:
    """What was said so far in a saved chat, for Claude to read when the chat is picked up again."""
    lines = []
    for m in _messages(chat_id)[-40:]:
        text = m["text"] if len(m["text"]) <= 3000 else m["text"][:3000] + "..."
        shown = "".join(f"\n(You put a list in the app, {p['title']!r}: {', '.join(f'#{i}' for i in p['ids'][:40])})"
                        for p in m["picks"])
        lines.append(f"{'User' if m['role'] == 'user' else 'You'}: {text}{shown}")
    if not lines:
        return ""
    return "[This chat is being picked up again. What was said before:\n\n" + "\n\n".join(lines) + "]\n\n"


# ---------------------------------------------------------------- one conversation

class Conversation:
    """One Claude session. A single task owns the SDK client from connect to disconnect (the SDK requires that);
    requests hand it a message and read the events it sends back."""

    def __init__(self, chat_id: int, history: str = ""):
        self.chat_id = chat_id
        self.history = history                        # earlier turns of a saved chat; goes in front of the first message
        self.reply: dict | None = None                # Claude's answer in the turn in progress, saved when it ends
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.out: asyncio.Queue[dict] | None = None   # events of the turn in progress; None between turns
        self.client = None
        self.stopped = False
        self.task = asyncio.create_task(self._run())

    @property
    def alive(self) -> bool:
        return not self.task.done()

    def ask(self, prompt: str) -> asyncio.Queue:
        self.out, self.stopped = asyncio.Queue(), False
        self.reply = {"text": "", "picks": [], "error": None}
        self.inbox.put_nowait(self.history + prompt)
        self.history = ""
        return self.out

    def _emit(self, event: dict):
        if self.out is None:
            return
        self.out.put_nowait(event)
        if event["type"] == "text":
            self.reply["text"] += event["text"]
        elif event["type"] == "show":
            self.reply["picks"].append({"ids": event["ids"], "title": event["title"]})
        elif event["type"] == "error":
            self.reply["error"] = event["message"]

    def _end(self, event: dict):
        """Finish the turn. The answer is saved here, not by the request, so it is kept if the window goes away."""
        self._emit(event)
        reply, self.reply, self.out = self.reply, None, None
        if reply and (reply["text"] or reply["picks"] or reply["error"]):
            try:
                _save(self.chat_id, "claude", reply["text"], reply["picks"], reply["error"])
            except sqlite3.Error:
                pass

    def _options(self):
        from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server
        tools = _tools(self._emit)
        config.HOME.mkdir(parents=True, exist_ok=True)
        return ClaudeAgentOptions(
            model=MODEL, system_prompt=SYSTEM, cwd=str(config.HOME), include_partial_messages=True,
            tools=[],                                   # none of Claude Code's own tools (files, shell, web)
            mcp_servers={"sfx": create_sdk_mcp_server("sfx", tools=tools)},
            allowed_tools=[f"mcp__sfx__{t.name}" for t in tools],
            permission_mode="dontAsk",                  # anything not listed above is refused, not asked about
            setting_sources=[],                         # ignore the user's Claude Code settings, memory and plugins
            strict_mcp_config=True,                     # and any MCP servers or connectors configured elsewhere
            extra_args={"no-session-persistence": None},
        )

    async def _run(self):
        from claude_agent_sdk import ClaudeSDKClient
        try:
            async with ClaudeSDKClient(self._options()) as client:
                self.client = client
                while True:
                    await self._turn(client, await self.inbox.get())
        except asyncio.CancelledError:
            self._end({"type": "done"})
            raise
        except Exception as e:  # the SDK raises its own errors for a missing program, a dead process, bad output
            self._end({"type": "error", "message": _explain(str(e) or type(e).__name__)})
        finally:
            self.client = None

    async def _turn(self, client, prompt: str):
        from claude_agent_sdk import AssistantMessage, ResultMessage, StreamEvent, TextBlock, ToolUseBlock
        await client.query(prompt)
        streamed = wrote = False
        async for msg in client.receive_response():
            if isinstance(msg, StreamEvent):
                ev = msg.event
                if ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "text" and wrote:
                    self._emit({"type": "text", "text": "\n\n"})
                elif ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                    self._emit({"type": "text", "text": ev["delta"]["text"]})
                    streamed = wrote = True
            elif isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock) and not streamed and block.text:
                        self._emit({"type": "text", "text": ("\n\n" if wrote else "") + block.text})
                        wrote = True
                    elif isinstance(block, ToolUseBlock):
                        self._emit({"type": "tool", "label": _activity(block.name, block.input)})
                streamed = False
            elif isinstance(msg, ResultMessage):
                if msg.is_error and not self.stopped:
                    said = msg.result or msg.subtype
                    self._end({"type": "error", "message": _explain("" if wrote else said)})
                else:
                    self._end({"type": "done"})

    async def stop(self):
        if self.out is not None and self.client is not None:
            self.stopped = True
            await self.client.interrupt()

    def close(self):
        self.task.cancel()


def _explain(message: str) -> str:
    low = message.lower()
    if "log in" in low or "login" in low or "authenticat" in low or "api key" in low:
        return (f"{message} Claude is not signed in on this Mac. In Terminal, in the backend folder, run "
                "`uv run sfx assistant-login` and sign in with your Claude account, then ask again.").strip()
    return message


def cli_path() -> str:
    """The Claude Code program that came with the SDK package (used by `sfx assistant-login`)."""
    import claude_agent_sdk
    from pathlib import Path
    found = sorted(Path(claude_agent_sdk.__file__).parent.glob("_bundled/claude*"))
    if not found:
        raise FileNotFoundError("claude-agent-sdk has no bundled Claude Code program on this Mac; "
                                "install Claude Code and run `claude auth login` instead")
    return str(found[0])


# ---------------------------------------------------------------- routes

router = APIRouter()
_current: Conversation | None = None


class ChatMessage(BaseModel):
    message: str
    selected: list[int] = []
    chat_id: int | None = None   # a saved chat to continue; none starts a new one


@router.post("/chat")
async def chat(body: ChatMessage):
    """Send a message; the reply streams back as server-sent events:
    chat (the id of the chat this is saved under), text (a piece of the answer), tool (what Claude is doing), show (ids for the main list), refresh, done, error."""
    global _current
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "message is empty")
    if _current is not None and _current.out is not None:
        raise HTTPException(409, "The assistant is still answering.")
    if body.selected:
        rows = await asyncio.to_thread(_rows, body.selected[:10])
        if rows:
            names = "; ".join(f"#{r['id']} {r['name']}" for r in rows)
            text = f"[Selected in the app: {names}]\n\n{text}"
    chat_id = body.chat_id
    if chat_id is None:
        chat_id = _new_chat(body.message.strip())
    elif not any(c["id"] == chat_id for c in chats()):
        raise HTTPException(404, "That chat no longer exists.")
    if _current is None or not _current.alive or _current.chat_id != chat_id:
        if _current is not None:
            _current.close()
        _current = Conversation(chat_id, _history(chat_id))
    _save(chat_id, "user", body.message.strip())
    out = _current.ask(text)

    async def events():
        yield f"data: {json.dumps({'type': 'chat', 'id': chat_id})}\n\n"
        while True:
            event = await out.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] in ("done", "error"):
                return

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/chat/stop")
async def chat_stop():
    if _current is not None:
        await _current.stop()
    return {"ok": True}


@router.post("/chat/reset")
async def chat_reset():
    """End the conversation in progress. What was said stays saved."""
    global _current
    if _current is not None:
        _current.close()
        _current = None
    return {"ok": True}


@router.get("/chats")
def chats():
    """Saved chats, most recent first."""
    with closing(_chats()) as c:
        return [dict(r) for r in c.execute(
            "SELECT c.id, c.title, c.updated, COUNT(m.id) AS messages FROM chats c "
            "LEFT JOIN messages m ON m.chat_id = c.id GROUP BY c.id ORDER BY c.updated DESC")]


@router.get("/chats/{chat_id}")
def chat_get(chat_id: int):
    with closing(_chats()) as c:
        row = c.execute("SELECT id, title, updated FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if not row:
        raise HTTPException(404, "That chat no longer exists.")
    return {**dict(row), "messages": _messages(chat_id)}


@router.delete("/chats/{chat_id}")
def chat_delete(chat_id: int):
    global _current
    if _current is not None and _current.chat_id == chat_id:
        _current.close()
        _current = None
    with closing(_chats()) as c, c:
        c.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    return {"ok": True}
