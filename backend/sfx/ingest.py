"""Scan library folders into the index. Safe to interrupt and re-run:
work is committed in batches and unchanged files are skipped."""
from __future__ import annotations

import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from . import config, db, meta

BATCH = 400
Progress = Callable[[dict], None]


def add_root(conn: sqlite3.Connection, path: str, name: str | None = None, vendor: str | None = None) -> int:
    path = os.path.realpath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise ValueError(f"not a folder: {path}")
    row = conn.execute("SELECT id FROM roots WHERE path = ?", (path,)).fetchone()
    if row:
        return row["id"]
    name = name or os.path.basename(path)
    if vendor is None:
        from .curate import guess_vendor

        vendor = guess_vendor(name)
    conn.execute("INSERT OR IGNORE INTO sources (name, vendor, commercial_use) VALUES (?, ?, 1)", (name, vendor))
    source_id = conn.execute("SELECT id FROM sources WHERE name = ?", (name,)).fetchone()["id"]
    cur = conn.execute("INSERT INTO roots (path, source_id) VALUES (?, ?)", (path, source_id))
    conn.commit()
    return cur.lastrowid


def relocate_root(conn: sqlite3.Connection, root_id: int, new_path: str) -> int:
    """Point a library folder at a new location (another Mac, another drive).
    Rewrites the stored paths only; file ids, favorites, collections and
    everything else keyed to them stay as they are. Returns the file count."""
    new_path = os.path.realpath(os.path.expanduser(new_path))
    if not os.path.isdir(new_path):
        raise ValueError(f"not a folder: {new_path}")
    root = conn.execute("SELECT path FROM roots WHERE id = ?", (root_id,)).fetchone()
    if not root:
        raise ValueError(f"no library folder with id {root_id}")
    old = root["path"]
    if old == new_path:
        return 0
    if conn.execute("SELECT 1 FROM roots WHERE path = ? AND id != ?", (new_path, root_id)).fetchone():
        raise ValueError(f"already a library folder: {new_path}")
    n = conn.execute("UPDATE files SET path = ? || substr(path, ?) WHERE root_id = ?",
                     (new_path, len(old) + 1, root_id)).rowcount
    conn.execute("UPDATE roots SET path = ? WHERE id = ?", (new_path, root_id))
    conn.commit()
    return n


def _walk(root: str):
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif os.path.splitext(e.name)[1].lower() in config.AUDIO_EXTS:
                        try:
                            st = e.stat()
                        except OSError:
                            continue
                        yield e.path, st.st_size, st.st_mtime
        except OSError:
            continue


def _folders_text(path: str, root: str) -> str:
    rel = os.path.relpath(os.path.dirname(path), os.path.dirname(root))
    return meta.camel_split(rel.replace(os.sep, " "))


def write_fts(conn: sqlite3.Connection, file_id: int) -> None:
    r = conn.execute(
        """SELECT f.path, f.name, r.path AS root, s.name AS source, m.*
           FROM files f LEFT JOIN metadata m ON m.file_id = f.id
           LEFT JOIN roots r ON r.id = f.root_id LEFT JOIN sources s ON s.id = f.source_id
           WHERE f.id = ?""", (file_id,)).fetchone()
    stem = os.path.splitext(r["name"])[0]
    split = meta.camel_split(stem)
    name_text = stem if split == stem else f"{stem} {split}"
    library = " ".join(x for x in (r["library"], r["source"]) if x)
    conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
    conn.execute(
        "INSERT INTO files_fts (rowid, name, fx_name, description, keywords, category, library, folders) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (file_id, name_text, r["fx_name"], r["description"], r["keywords"],
         " ".join(x for x in (r["category"], r["subcategory"], r["cat_id"]) if x), library,
         _folders_text(r["path"], r["root"]) if r["root"] else ""))


def _store(conn: sqlite3.Connection, rec: dict, mtime: float, root: sqlite3.Row, existing_id: int | None) -> str:
    """Insert or update one probed file. Returns 'new', 'updated', 'moved' or 'duplicate'."""
    outcome = "updated" if existing_id else "new"
    dup_of = None
    file_id = existing_id
    if rec["hash"]:
        twin = conn.execute(
            "SELECT id, path, dup_of FROM files WHERE hash = ? AND id IS NOT ? ORDER BY dup_of IS NOT NULL, id LIMIT 1",
            (rec["hash"], existing_id)).fetchone()
        if twin and not existing_id and not os.path.exists(twin["path"]):
            # Same content, old path gone: the file was moved. Keep its row (and its
            # favorites, usage and edits) and just point it at the new location.
            file_id, outcome = twin["id"], "moved"
        elif twin:
            dup_of = twin["dup_of"] or twin["id"]
            if not existing_id:
                outcome = "duplicate"
    cols = (rec["path"], rec["name"], rec["ext"], root["id"], root["source_id"], rec["hash"], rec["size"], mtime,
            rec["duration"], rec["sample_rate"], rec["bit_depth"], rec["channels"], dup_of, rec["error"])
    if file_id:
        conn.execute(
            """UPDATE files SET path=?, name=?, ext=?, root_id=?, source_id=?, hash=?, size=?, mtime=?, duration=?,
               sample_rate=?, bit_depth=?, channels=?, dup_of=?, error=?, missing=0 WHERE id=?""", cols + (file_id,))
        conn.execute("DELETE FROM peaks WHERE file_id = ?", (file_id,))
    else:
        file_id = conn.execute(
            """INSERT INTO files (path, name, ext, root_id, source_id, hash, size, mtime, duration, sample_rate,
               bit_depth, channels, dup_of, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", cols).lastrowid
    m = rec["meta"]
    edited = conn.execute("SELECT user_edited FROM metadata WHERE file_id = ?", (file_id,)).fetchone()
    if not (edited and edited["user_edited"]):  # never overwrite hand edits on a re-scan
        conn.execute(
            """INSERT OR REPLACE INTO metadata (file_id, cat_id, category, subcategory, fx_name, description,
               keywords, creator, library) VALUES (?,?,?,?,?,?,?,?,?)""",
            (file_id, m["cat_id"], m["category"], m["subcategory"], m["fx_name"], m["description"], m["keywords"],
             m["creator"], m["library"]))
    write_fts(conn, file_id)
    return outcome


def scan(root_ids: list[int] | None = None, progress: Progress | None = None,
         stop: threading.Event | None = None) -> dict:
    db.init()
    conn = db.connect()
    totals = {"seen": 0, "new": 0, "updated": 0, "moved": 0, "duplicate": 0, "unchanged": 0, "missing": 0,
              "errors": 0, "skipped_roots": []}
    report = progress or (lambda _: None)
    try:
        roots = conn.execute("SELECT * FROM roots ORDER BY id").fetchall()
        if root_ids:
            roots = [r for r in roots if r["id"] in root_ids]
        for root in roots:
            if stop and stop.is_set():
                break
            if not os.path.isdir(root["path"]):
                # Folder or drive not available: leave its files alone rather than marking them missing.
                totals["skipped_roots"].append(root["path"])
                continue
            report({"phase": "listing", "root": root["path"], "done": 0, "total": 0})
            known = {r["path"]: r for r in conn.execute(
                "SELECT id, path, size, mtime, missing FROM files WHERE root_id = ?", (root["id"],))}
            seen: set[str] = set()
            todo: list[tuple[str, int, float]] = []
            back: list[int] = []
            for path, size, mtime in _walk(root["path"]):
                seen.add(path)
                k = known.get(path)
                if k and k["size"] == size and abs((k["mtime"] or 0) - mtime) < 1e-3:
                    totals["unchanged"] += 1
                    if k["missing"]:
                        back.append(k["id"])
                else:
                    todo.append((path, size, mtime))
            totals["seen"] += len(seen)
            conn.executemany("UPDATE files SET missing = 0 WHERE id = ?", [(i,) for i in back])

            done = 0
            with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as pool:
                for i in range(0, len(todo), BATCH):
                    if stop and stop.is_set():
                        break
                    chunk = todo[i:i + BATCH]
                    recs = list(pool.map(lambda t: meta.probe(t[0], t[1]), chunk))
                    for rec, (path, _size, mtime) in zip(recs, chunk):
                        k = known.get(path)
                        totals[_store(conn, rec, mtime, root, k["id"] if k else None)] += 1
                        if rec["error"]:
                            totals["errors"] += 1
                    conn.commit()
                    done += len(chunk)
                    report({"phase": "indexing", "root": root["path"], "done": done, "total": len(todo)})

            if not (stop and stop.is_set()):
                # A moved file's row now has its new path, so re-read before flagging what is gone.
                current = conn.execute("SELECT id, path FROM files WHERE root_id = ? AND missing = 0",
                                       (root["id"],)).fetchall()
                gone = [(r["id"],) for r in current if r["path"] not in seen]
                conn.executemany("UPDATE files SET missing = 1 WHERE id = ?", gone)
                totals["missing"] += len(gone)
            conn.commit()
        conn.execute("PRAGMA optimize")
    finally:
        conn.close()
    return totals
