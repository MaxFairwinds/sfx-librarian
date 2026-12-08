"""Suggested category, description and keywords for files that came without them.

Two sources. Where the file and folder names say what the sound is (most cases), Claude reads the names and
writes the details out. Where the name says nothing ("Track 33"), Claude is given the descriptions of the
library sounds that sound most like it and writes a cautious guess. Sound-alikes are not used for the first
kind: across libraries they share a category only about a quarter of the time.

Suggestions are stored on their own (table `suggestions`) and do nothing until applied. Applying fills only
empty fields and marks the file (metadata.auto_description), so the app can show them as suggested, they can
all be taken out again, and they are never written into the audio files until edited by hand.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from . import db, describe, ingest, ucs, vectors

MODEL = os.environ.get("SFX_SUGGEST_MODEL", "claude-haiku-5-5")
CATEGORIES = sorted(set(ucs.CATEGORY_CODES.values()))
FIELDS = ("category", "subcategory", "description", "keywords")
# Words that carry no information about the sound; a name made only of these and numbers is "nameless".
EMPTY_WORDS = {"track", "audio", "file", "untitled", "part", "disc", "disk", "side", "index", "take", "wav", "new"}

SYSTEM = """You fill in missing catalogue details for sound effect files in a sound designer's library. Each \
item is one file, or a group of files that differ only in their numbers (takes, round robins, velocity layers), \
given with its library, folder and an example file name.

There are two kinds of item.

basis "name": the names carry the information. Read the library, folder and file name together and write out what \
the sound is. Expand abbreviations and codes when the folder makes them clear: folder "High Heels 01 Gravel Light \
01 Dry/Right" with name "HH01 GL01DR - 110-127 - Heel 02" is "High heel footstep on light gravel, dry, right foot, \
heel strike". In sampled instrument libraries a range such as "01-59" or "110-127" is a velocity layer; the item \
stands for all layers, so leave it out. Do not add details that are not in the names.

basis "sound": the name says nothing (for example "Track 33"). You get the folder, and under "sounds_like" the \
descriptions of the library sounds that sound most like it, most similar first, each with a similarity from 0 to \
1. Say what the sound most likely is, in general terms that several of them support. If they disagree, stay \
general ("Mechanical whirring, possibly a small motor"). Never carry over specifics (makes, models, places, \
species) from a single sound-alike. The library and folder names are strong hints for what kind of sound it is (a nameless file in a footsteps \
library is a footstep).

For each item give:
- category: the Universal Category System category that fits best.
- subcategory: one or two words in the style of UCS subcategories ("Gravel", "Jet", "Slam"), or empty.
- description: one line of at most 120 characters, as a library would caption the recording. No file numbers, \
no library name.
- keywords: three to eight lowercase words, separated by spaces, that someone might type to find this sound and \
that are not already in the description (synonyms, material, action, setting). Empty if there are none.
An item that already has a category keeps it: repeat it."""

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "category": {"type": "string", "enum": CATEGORIES},
                       "subcategory": {"type": "string"}, "description": {"type": "string"},
                       "keywords": {"type": "string"}},
        "required": ["n", "category", "subcategory", "description", "keywords"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z]{3,}", text.lower()) if w not in EMPTY_WORDS]


def _pattern(stem: str) -> str:
    return re.sub(r"\d+", "#", stem).strip()


def pending(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Files with no category, or with neither description nor keywords, that have no suggestion yet."""
    return conn.execute(
        """SELECT f.id, f.name, f.path, r.path AS root, s.name AS library, m.category, m.description
           FROM files f LEFT JOIN metadata m ON m.file_id = f.id
           LEFT JOIN roots r ON r.id = f.root_id LEFT JOIN sources s ON s.id = f.source_id
           WHERE f.missing = 0 AND f.dup_of IS NULL AND coalesce(m.user_edited, 0) = 0
             AND (coalesce(m.category, '') = '' OR (coalesce(m.description, '') = '' AND coalesce(m.keywords, '') = ''))
             AND NOT EXISTS (SELECT 1 FROM suggestions g WHERE g.file_id = f.id)
           ORDER BY f.root_id, f.path""").fetchall()


def units(rows: list[sqlite3.Row]) -> list[dict]:
    """Group the files into the items sent to Claude: same folder and same name apart from numbers."""
    out: dict[tuple, dict] = {}
    for r in rows:
        folder = os.path.dirname(r["path"])
        rel = os.path.relpath(folder, r["root"]) if r["root"] else ""
        rel = "" if rel == "." else rel
        stem = os.path.splitext(r["name"])[0]
        named = bool(_words(stem))
        key = (folder, _pattern(stem)) if named else (r["id"],)   # a nameless file is always its own item
        u = out.setdefault(key, {"ids": [], "library": r["library"] or "", "folder": rel, "name": r["name"],
                                 "category": r["category"] or None, "basis": "name" if named else "sound"})
        u["ids"].append(r["id"])
    return list(out.values())


class Neighbours:
    """Sound-alike lookup among the files whose description came with the library."""

    def __init__(self, conn: sqlite3.Connection):
        model = vectors.active_model(conn)
        rows = conn.execute(
            """SELECT e.file_id, e.vec, m.description, m.category, (coalesce(m.description, '') != ''
                      AND m.auto_description = 0) AS described
               FROM embeddings e JOIN files f ON f.id = e.file_id LEFT JOIN metadata m ON m.file_id = f.id
               WHERE e.model = ? AND e.seg_start = ? AND f.missing = 0""", (model, vectors.FILE_VEC)).fetchall()
        self.model = model
        self.row = {r["file_id"]: i for i, r in enumerate(rows)}
        self.vecs = np.stack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1))
        self.known = np.array([i for i, r in enumerate(rows) if r["described"]], dtype=np.int64)
        self.text = [f"{r['description']}" + (f" [{r['category']}]" if r["category"] else "") for r in rows]

    def vec(self, file_id: int):
        i = self.row.get(file_id)
        return None if i is None else self.vecs[i]

    def like(self, file_id: int, k: int = 6) -> list[dict]:
        v = self.vec(file_id)
        if v is None or not len(self.known):
            return []
        s = self.vecs[self.known] @ v
        top = np.argsort(-s)[:k]
        return [{"description": self.text[self.known[j]][:160], "similarity": round(float(s[j]), 2)} for j in top]


def _ask(batch: list[dict], model: str) -> list[dict]:
    items = [{"n": n, "basis": u["basis"], "library": u["library"], "folder": u["folder"], "name": u["name"],
              "files": len(u["ids"]), **({"category": u["category"]} if u["category"] else {}),
              **({"sounds_like": u["like"]} if u.get("like") else {})} for n, u in enumerate(batch, 1)]
    got, _usage = describe.ask_subscription(
        SYSTEM, "Fill in the details for these items:\n" + "\n".join(json.dumps(i, ensure_ascii=False) for i in items),
        model, SCHEMA)
    by_n = {i.get("n"): i for i in got.get("items") or [] if isinstance(i, dict)}
    return [by_n.get(n) for n in range(1, len(batch) + 1)]


def run(limit: int | None = None, model: str = MODEL, progress: Callable[[dict], None] | None = None,
        batch: int = 50, workers: int = 3) -> dict:
    """Write suggestions for every file that needs them. `limit` caps the items (not files) in this run.
    Safe to interrupt and run again: files that already have a suggestion are skipped."""
    from . import clap

    db.init()
    conn = db.connect()
    report = progress or (lambda _: None)
    try:
        todo = units(pending(conn))
        totals = {"items": len(todo), "files": sum(len(u["ids"]) for u in todo), "suggested": 0, "failed": 0}
        if limit:
            # A mix of both kinds when trying it out on a few.
            by_sound = [u for u in todo if u["basis"] == "sound"][:limit // 3]
            todo = ([u for u in todo if u["basis"] == "name"][:limit - len(by_sound)] + by_sound)
        if not todo:
            return totals
        near = Neighbours(conn)
        for u in todo:
            if u["basis"] == "sound":
                u["like"] = near.like(u["ids"][0])
        text_model = clap.Clap(near.model) if near.model else None
        groups = [todo[i:i + batch] for i in range(0, len(todo), batch)]
        t0, done = time.time(), 0

        def one(group):
            err = None
            for _attempt in (1, 2):   # one more try: a request can fail for a passing reason
                try:
                    return group, _ask(group, model), None
                except describe.DescribeError as e:
                    err = str(e)
            return group, [None] * len(group), err

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for group, answers, err in pool.map(one, groups):
                if err:
                    totals["error"] = err[:300]
                good = [(u, a) for u, a in zip(group, answers) if a and a.get("description")]
                totals["failed"] += sum(len(u["ids"]) for u, a in zip(group, answers) if not (a and a.get("description")))
                texts = (text_model.embed_text([a["description"] for _, a in good])
                         if text_model is not None and good else [None] * len(good))
                for (u, a), tvec in zip(good, texts):
                    category = u["category"] or (a["category"] if a["category"] in CATEGORIES else None)
                    for file_id in u["ids"]:
                        v = near.vec(file_id)
                        score = round(float(v @ tvec), 3) if v is not None and tvec is not None else None
                        conn.execute(
                            "INSERT OR REPLACE INTO suggestions (file_id, category, subcategory, description, keywords, "
                            "basis, score) VALUES (?,?,?,?,?,?,?)",
                            (file_id, category, a["subcategory"].strip() or None, a["description"].strip()[:200],
                             " ".join(a["keywords"].lower().split())[:200] or None, u["basis"], score))
                        totals["suggested"] += 1
                conn.commit()
                done += len(group)
                report({"done": done, "total": len(todo), "seconds": round(time.time() - t0, 1)})
                if err and ("log in" in err.lower() or "limit" in err.lower() or "authenticat" in err.lower()):
                    break   # not signed in, or out of quota: more requests would only fail the same way
        return totals
    finally:
        conn.close()


# --- review ---------------------------------------------------------------------

def _where(basis: str | None, min_score: float | None, ids: list[int] | None, state: str) -> tuple[str, list]:
    where, args = ["g.state = ?"], [state]
    if basis:
        where.append("g.basis = ?"); args.append(basis)
    if min_score is not None:
        where.append("g.score >= ?"); args.append(min_score)
    if ids:
        where.append(f"g.file_id IN ({','.join('?' * len(ids))})"); args += ids
    return " AND ".join(where), args


def summary(conn: sqlite3.Connection) -> dict:
    out = {"name": {"new": 0, "applied": 0, "rejected": 0}, "sound": {"new": 0, "applied": 0, "rejected": 0}}
    for r in conn.execute("SELECT basis, state, count(*) AS n FROM suggestions GROUP BY basis, state"):
        out.setdefault(r["basis"], {})[r["state"]] = r["n"]
    out["sound"]["new_likely"] = conn.execute(
        "SELECT count(*) FROM suggestions WHERE basis = 'sound' AND state = 'new' AND score >= ?", (LIKELY,)).fetchone()[0]
    out["waiting"] = len(pending(conn))
    out["likely_score"] = LIKELY
    return out


LIKELY = 0.25   # a sound-based description scoring at least this against the audio is probably right


def listing(conn: sqlite3.Connection, basis: str | None = None, state: str = "new", limit: int = 200,
            offset: int = 0) -> list[dict]:
    where, args = _where(basis, None, None, state)
    return [dict(r) for r in conn.execute(
        f"""SELECT g.*, f.name, f.duration, s.name AS library, m.category AS has_category,
                   m.description AS has_description
            FROM suggestions g JOIN files f ON f.id = g.file_id LEFT JOIN metadata m ON m.file_id = f.id
            LEFT JOIN sources s ON s.id = f.source_id
            WHERE {where} AND f.missing = 0 ORDER BY g.basis DESC, g.score IS NULL, g.score, f.path LIMIT ? OFFSET ?""",
        args + [limit, offset])]


def apply(conn: sqlite3.Connection, basis: str | None = None, min_score: float | None = None,
          ids: list[int] | None = None) -> int:
    """Put suggestions into the index. Only empty fields are filled; files edited by hand are left alone."""
    where, args = _where(basis, min_score, ids, "new")
    rows = conn.execute(
        f"""SELECT g.*, m.category AS m_category, m.subcategory AS m_subcategory, m.description AS m_description,
                   m.keywords AS m_keywords, coalesce(m.user_edited, 0) AS edited
            FROM suggestions g LEFT JOIN metadata m ON m.file_id = g.file_id WHERE {where}""", args).fetchall()
    n = 0
    for r in rows:
        if r["edited"]:
            continue
        fill = {k: r[k] for k in FIELDS if r[k] and not r[f"m_{k}"]}
        if r["m_category"]:
            fill.pop("subcategory", None)          # a subcategory belongs to the category it was suggested with
        if not fill:
            conn.execute("UPDATE suggestions SET state = 'rejected' WHERE file_id = ?", (r["file_id"],))
            continue
        conn.execute("INSERT OR IGNORE INTO metadata (file_id) VALUES (?)", (r["file_id"],))
        conn.execute(f"UPDATE metadata SET {', '.join(f'{k} = ?' for k in fill)}, auto_description = 1 WHERE file_id = ?",
                     list(fill.values()) + [r["file_id"]])
        conn.execute("UPDATE suggestions SET state = 'applied', applied = ? WHERE file_id = ?",
                     (",".join(fill), r["file_id"]))
        ingest.write_fts(conn, r["file_id"])
        n += 1
    conn.commit()
    return n


def undo(conn: sqlite3.Connection, ids: list[int] | None = None) -> int:
    """Take applied suggestions out again, except on files that were edited by hand since."""
    where, args = _where(None, None, ids, "applied")
    rows = conn.execute(
        f"""SELECT g.file_id, g.applied FROM suggestions g JOIN metadata m ON m.file_id = g.file_id
            WHERE {where} AND m.user_edited = 0 AND m.auto_description = 1""", args).fetchall()
    for r in rows:
        fields = [k for k in (r["applied"] or "").split(",") if k in FIELDS]
        if fields:
            conn.execute(f"UPDATE metadata SET {', '.join(f'{k} = NULL' for k in fields)}, auto_description = 0 "
                         "WHERE file_id = ?", (r["file_id"],))
        conn.execute("UPDATE suggestions SET state = 'new', applied = NULL WHERE file_id = ?", (r["file_id"],))
        ingest.write_fts(conn, r["file_id"])
    conn.commit()
    return len(rows)


def reject(conn: sqlite3.Connection, ids: list[int]) -> int:
    where, args = _where(None, None, ids, "new")
    n = conn.execute(f"UPDATE suggestions SET state = 'rejected' WHERE file_id IN "
                     f"(SELECT g.file_id FROM suggestions g WHERE {where})", args).rowcount
    conn.commit()
    return n
