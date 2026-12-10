"""Metadata editing, write-back into files, and the record of which sounds were used in which project."""
from __future__ import annotations

import os
import sqlite3

from . import ingest, meta, tagwrite

EDITABLE = ("cat_id", "category", "subcategory", "fx_name", "description", "keywords", "creator")


def edit_metadata(conn: sqlite3.Connection, ids: list[int], fields: dict) -> int:
    """Set the given fields on every listed file. An empty string clears a field.
    Edited files are marked so a later re-scan never overwrites them."""
    fields = {k: (str(v).strip() or None) if v is not None else None for k, v in fields.items() if k in EDITABLE}
    if not fields or not ids:
        return 0
    if fields.get("category"):
        fields["category"] = fields["category"].upper()
    sets = ", ".join(f"{k} = ?" for k in fields)
    n = 0
    for file_id in ids:
        conn.execute("INSERT OR IGNORE INTO metadata (file_id) VALUES (?)", (file_id,))
        n += conn.execute(f"UPDATE metadata SET {sets}, user_edited = 1, auto_description = 0 WHERE file_id = ?",
                          list(fields.values()) + [file_id]).rowcount
        ingest.write_fts(conn, file_id)
    conn.commit()
    return n


def write_back(conn: sqlite3.Connection, ids: list[int], dry_run: bool = False) -> list[dict]:
    """Write each file's indexed metadata into the file itself. One result row per file."""
    out = []
    for file_id in ids:
        row = conn.execute(
            """SELECT f.id, f.path, f.name, m.cat_id, m.category, m.subcategory, m.fx_name, m.description, m.keywords,
                      m.auto_description, coalesce(m.library, s.name) AS library
               FROM files f LEFT JOIN metadata m ON m.file_id = f.id LEFT JOIN sources s ON s.id = f.source_id
               WHERE f.id = ?""", (file_id,)).fetchone()
        if not row:
            continue
        res = {"id": file_id, "name": row["name"]}
        try:
            if not os.path.exists(row["path"]):
                raise tagwrite.Skip("file is not on disk")
            if row["auto_description"]:
                # Guesses stay in the index; they go into the file only once someone has edited or confirmed them.
                raise tagwrite.Skip("its details are suggestions; edit them to confirm first")
            changed = tagwrite.write(row["path"], {k: row[k] for k in tagwrite.FIELDS}, dry_run)
            res["status"] = ("would write" if dry_run else "written") if changed else "already up to date"
            if changed and not dry_run:
                # Keep the index in step with the rewritten file so the next scan sees it as unchanged.
                st = os.stat(row["path"])
                conn.execute("UPDATE files SET size = ?, mtime = ?, hash = ? WHERE id = ?",
                             (st.st_size, st.st_mtime, meta.content_hash(row["path"], st.st_size), file_id))
                conn.execute("DELETE FROM peaks WHERE file_id = ?", (file_id,))
                conn.commit()
        except tagwrite.Skip as e:
            res.update(status="skipped", detail=str(e))
        except Exception as e:
            res.update(status="failed", detail=str(e)[:200])
        out.append(res)
    return out


def mark_used(conn: sqlite3.Connection, ids: list[int], project: str, used: bool = True) -> int:
    project = project.strip()
    if not project:
        raise ValueError("project name is empty")
    if used:
        cur = conn.executemany("INSERT OR IGNORE INTO usage (file_id, project) VALUES (?, ?)",
                               [(i, project) for i in ids])
    else:
        cur = conn.executemany("DELETE FROM usage WHERE file_id = ? AND project = ?", [(i, project) for i in ids])
    conn.commit()
    return cur.rowcount

