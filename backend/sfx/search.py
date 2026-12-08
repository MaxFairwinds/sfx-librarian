"""Keyword search over the index. The vector half (CLAP) plugs in here in
Milestone 2 and is fused with this list by reciprocal rank."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .db import FAVORITES_ID

# A license counts as cleared only if it is marked Yes and has not run out (same rule as curate.LICENSE_SQL).
LICENSE_SQL = """CASE WHEN s.commercial_use = 1 AND s.access_ends IS NOT NULL AND s.access_ends != ''
                           AND s.access_ends < date('now') THEN 0 ELSE s.commercial_use END"""

# bm25 column weights: name, fx_name, description, keywords, category, library, folders
_WEIGHTS = "10.0, 8.0, 4.0, 4.0, 3.0, 1.0, 2.0"

_SELECT = f"""
SELECT f.id, f.path, f.name, f.ext, f.duration, f.sample_rate, f.bit_depth, f.channels, f.missing, f.error,
       m.cat_id, m.category, m.subcategory, m.fx_name, m.description, m.keywords, m.creator,
       s.id AS source_id, s.name AS library, {LICENSE_SQL} AS commercial_use, m.user_edited,
       (SELECT group_concat(u.project, ', ') FROM usage u WHERE u.file_id = f.id) AS used_in,
       EXISTS (SELECT 1 FROM collection_items ci WHERE ci.file_id = f.id AND ci.collection_id = {FAVORITES_ID}) AS fav,
       EXISTS (SELECT 1 FROM usage u WHERE u.file_id = f.id) AS used,
       -- which of its fields were filled in from a suggestion and not yet confirmed, e.g. "category,keywords"
       CASE WHEN m.auto_description = 1 THEN (SELECT g.applied FROM suggestions g
            WHERE g.file_id = f.id AND g.state = 'applied') END AS suggested,
       x.loudness, x.peak, x.brightness, x.pitch, x.tonal, x.attack
"""
_JOINS = (" LEFT JOIN metadata m ON m.file_id = f.id LEFT JOIN sources s ON s.id = f.source_id "
          "LEFT JOIN features x ON x.file_id = f.id ")

# Orderings by a measured property (features.py): name -> (row key, SQL column, descending).
# Sounds that have not been measured, or have no pitch, go last.
SORTS = {
    "loudest": ("loudness", "x.loudness", True), "quietest": ("loudness", "x.loudness", False),
    "brightest": ("brightness", "x.brightness", True), "darkest": ("brightness", "x.brightness", False),
    "highest": ("pitch", "x.pitch", True), "lowest": ("pitch", "x.pitch", False),
    "sharpest": ("attack", "x.attack", False), "softest": ("attack", "x.attack", True),
    "longest": ("duration", "f.duration", True), "shortest": ("duration", "f.duration", False),
}
TONAL = 0.6   # features.TONAL: from here up a sound counts as pitched


def sort_rows(rows: list[dict], sort: str) -> list[dict]:
    key, _col, desc = SORTS[sort]
    have = sorted((r for r in rows if r.get(key) is not None), key=lambda r: r[key], reverse=desc)
    return have + [r for r in rows if r.get(key) is None]


@dataclass
class Filters:
    category: str | None = None
    source_id: int | None = None
    commercial_only: bool = False
    min_duration: float | None = None
    max_duration: float | None = None
    channels: int | None = None
    sample_rate: int | None = None
    collection_id: int | None = None
    include_duplicates: bool = False
    sort: str | None = None          # a key of SORTS; None ranks by relevance
    pitched: bool | None = None      # True: only sounds with one clear pitch; False: only unpitched ones
    min_pitch: float | None = None   # Hz
    max_pitch: float | None = None

    @property
    def order(self) -> str | None:
        if self.sort not in SORTS:
            return None
        _key, col, desc = SORTS[self.sort]
        return f"{col} IS NULL, {col} {'DESC' if desc else 'ASC'}"

    def sql(self) -> tuple[str, list]:
        where, args = ["f.missing = 0"], []
        if not self.include_duplicates:
            where.append("f.dup_of IS NULL")
        if self.category:
            where.append("m.category = ?"); args.append(self.category)
        if self.source_id is not None:
            where.append("f.source_id = ?"); args.append(self.source_id)
        if self.commercial_only:
            where.append(f"{LICENSE_SQL} = 1")
        if self.min_duration is not None:
            where.append("f.duration >= ?"); args.append(self.min_duration)
        if self.max_duration is not None:
            where.append("f.duration <= ?"); args.append(self.max_duration)
        if self.channels is not None:
            where.append("f.channels >= 3" if self.channels >= 3 else "f.channels = ?")
            if self.channels < 3:
                args.append(self.channels)
        if self.sample_rate is not None:
            where.append("f.sample_rate = ?"); args.append(self.sample_rate)
        pitched = True if self.sort in ("highest", "lowest") or self.min_pitch or self.max_pitch else self.pitched
        if pitched is True:
            where.append(f"x.pitch IS NOT NULL AND x.tonal >= {TONAL}")
        elif pitched is False:
            where.append("x.file_id IS NOT NULL AND x.pitch IS NULL AND x.tonal < 0.4")
        if self.min_pitch:
            where.append("x.pitch >= ?"); args.append(self.min_pitch)
        if self.max_pitch:
            where.append("x.pitch <= ?"); args.append(self.max_pitch)
        if self.collection_id is not None:
            where.append("EXISTS (SELECT 1 FROM collection_items c WHERE c.file_id = f.id AND c.collection_id = ?)")
            args.append(self.collection_id)
        return " AND ".join(where), args


def build_match(q: str, joiner: str = " AND ") -> str | None:
    """Turn what the user typed into an FTS5 query. Quoted phrases stay phrases,
    -word excludes, and the last word matches as a prefix so results update while typing."""
    terms: list[str] = []
    excluded: list[str] = []
    tokens = re.findall(r'(-?)"([^"]+)"|(-?)([^\s"]+)', q)
    for i, (neg1, phrase, neg2, word) in enumerate(tokens):
        raw = phrase or word
        words = re.findall(r"\w+", raw, re.UNICODE)
        if not words:
            continue
        term = '"' + " ".join(words) + '"'
        if neg1 or neg2:
            excluded.append(term)
            continue
        if not phrase and i == len(tokens) - 1 and not q.endswith(" "):
            term += "*"
        terms.append(term)
    if not terms:
        return None
    expr = joiner.join(terms)
    if excluded:
        expr = f"({expr}) NOT ({' OR '.join(excluded)})"
    return expr


def search(conn: sqlite3.Connection, q: str, filters: Filters | None = None, limit: int = 100,
           offset: int = 0) -> dict:
    filters = filters or Filters()
    where, args = filters.sql()
    match = build_match(q or "")
    if not match:
        total = conn.execute(f"SELECT count(*) FROM files f {_JOINS} WHERE {where}", args).fetchone()[0]
        order = "fav DESC, f.name COLLATE NOCASE" if filters.collection_id is None else "f.name COLLATE NOCASE"
        order = f"{filters.order}, {order}" if filters.order else order
        rows = conn.execute(f"{_SELECT} FROM files f {_JOINS} WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                            args + [limit, offset]).fetchall()
        return {"total": total, "mode": "browse", "results": [dict(r) for r in rows]}

    def run(expr: str):
        base = f"FROM files_fts JOIN files f ON f.id = files_fts.rowid {_JOINS} WHERE files_fts MATCH ? AND {where}"
        total = conn.execute(f"SELECT count(*) {base}", [expr] + args).fetchone()[0]
        # bm25 is negative (lower is better); favorites and previously used sounds get a small boost.
        rows = conn.execute(
            f"""{_SELECT}, bm25(files_fts, {_WEIGHTS}) AS score {base}
                ORDER BY {filters.order + ',' if filters.order else ''} score * (1.0 + 0.2 * fav + 0.1 * used)
                LIMIT ? OFFSET ?""",
            [expr] + args + [limit, offset]).fetchall()
        return total, rows

    try:
        total, rows = run(match)
        mode = "all"
        if total == 0 and " AND " in match:
            total, rows = run(build_match(q, " OR "))
            mode = "any"
    except sqlite3.OperationalError:
        return {"total": 0, "mode": "error", "results": []}
    return {"total": total, "mode": mode, "results": [dict(r) for r in rows]}


def allowed_ids(conn: sqlite3.Connection, filters: Filters):
    """File ids passing the filters, as an array (None when nothing is filtered out beyond the defaults)."""
    import numpy as np

    where, args = filters.sql()
    return np.fromiter((r[0] for r in conn.execute(f"SELECT f.id FROM files f {_JOINS} WHERE {where}", args)),
                       dtype=np.int64)


def rows_by_id(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        marks = ",".join("?" * len(part))
        for r in conn.execute(f"{_SELECT} FROM files f {_JOINS} WHERE f.id IN ({marks})", part):
            out[r["id"]] = dict(r)
    return out


RRF_K = 60
POOL = 200  # how deep each ranked list goes into the fusion

# CLAP always returns its "closest" sounds, even when nothing in the library is close.
# Measured on this library: a description scores about 0.35 against its own sound
# (middle 50%: 0.26-0.42) and about 0.04 against an unrelated one (95% below 0.33).
# A match must clear the floor and also stay within a margin of the best match.
TEXT_FLOOR, TEXT_MARGIN = 0.20, 0.15        # meaning-only search
HYBRID_FLOOR, HYBRID_MARGIN = 0.25, 0.12    # stricter when keyword hits are mixed in
AUDIO_FLOOR, AUDIO_MARGIN = 0.45, 0.35      # sound-to-sound similarity runs higher
# Sounds that contain the typed words lead; sound-alikes found only by meaning start
# about twenty places down unless they match the words too (then they rise to the top).
VECTOR_WEIGHT = 0.75


def relevant(hits: list, floor: float, margin: float) -> list:
    if not hits:
        return hits
    cut = max(floor, hits[0][1] - margin)
    return [h for h in hits if h[1] >= cut]


def hybrid(conn: sqlite3.Connection, q: str, filters: Filters, limit: int, offset: int, index, qvec) -> dict:
    """Keyword and CLAP results merged by reciprocal-rank fusion: a sound scores 1/(60+rank)
    in each list it appears in, so exact names and good-sounding matches both rise."""
    kw = search(conn, q, filters, POOL, 0)
    vec = relevant(index.search(qvec, allowed_ids(conn, filters), POOL), HYBRID_FLOOR, HYBRID_MARGIN)
    if not vec or filters.sort in SORTS:
        # Sorted by a property: every sound that has the words, in that order (sound-alikes without the words
        # would have no place in such a list).
        return search(conn, q, filters, limit, offset)
    score: dict[int, float] = {}
    for rank, r in enumerate(kw["results"] if kw["mode"] == "all" else []):
        score[r["id"]] = score.get(r["id"], 0.0) + 1.0 / (RRF_K + rank + 1)
    seg: dict[int, float | None] = {}
    for rank, (fid, _s, start) in enumerate(vec):
        score[fid] = score.get(fid, 0.0) + VECTOR_WEIGHT / (RRF_K + rank + 1)
        seg[fid] = start
    rows = rows_by_id(conn, list(score))
    ranked = sorted(rows.values(), key=lambda r: -score[r["id"]] * (1.0 + 0.05 * r["fav"] + 0.03 * r["used"]))
    for r in ranked:
        r["match_start"] = seg.get(r["id"])
    return {"total": len(ranked), "mode": "hybrid", "keyword_total": kw["total"] if kw["mode"] == "all" else 0,
            "results": ranked[offset:offset + limit]}


def by_vector(conn: sqlite3.Connection, qvec, filters: Filters, limit: int, index, exclude: int | None = None,
              audio_query: bool = False) -> dict:
    hits = index.search(qvec, allowed_ids(conn, filters), limit, exclude)
    hits = relevant(hits, *((AUDIO_FLOOR, AUDIO_MARGIN) if audio_query else (TEXT_FLOOR, TEXT_MARGIN)))
    rows = rows_by_id(conn, [h[0] for h in hits])
    out = []
    for fid, s, start in hits:
        if fid in rows:
            rows[fid].update(similarity=round(s, 4), match_start=start)
            out.append(rows[fid])
    if filters.sort in SORTS:
        out = sort_rows(out, filters.sort)
    return {"total": len(out), "mode": "similar", "results": out}


def facets(conn: sqlite3.Connection) -> dict:
    live = "f.missing = 0 AND f.dup_of IS NULL"
    cats = conn.execute(
        f"""SELECT m.category AS name, count(*) AS n FROM files f JOIN metadata m ON m.file_id = f.id
            WHERE {live} AND m.category IS NOT NULL GROUP BY m.category ORDER BY m.category""").fetchall()
    libs = conn.execute(
        f"""SELECT s.id, s.name, s.vendor, s.license_type, s.commercial_use, s.access_ends, s.notes,
                   (s.commercial_use = 1 AND {LICENSE_SQL} = 0) AS expired,
                   (SELECT count(*) FROM files f WHERE f.source_id = s.id AND {live}) AS n
            FROM sources s ORDER BY s.name COLLATE NOCASE""").fetchall()
    rates = conn.execute(
        f"SELECT sample_rate AS v, count(*) AS n FROM files f WHERE {live} AND sample_rate IS NOT NULL "
        "GROUP BY sample_rate ORDER BY sample_rate").fetchall()
    cols = conn.execute(
        """SELECT c.id, c.name, (SELECT count(*) FROM collection_items i WHERE i.collection_id = c.id) AS n
           FROM collections c ORDER BY c.id""").fetchall()
    return {"categories": [dict(r) for r in cats], "libraries": [dict(r) for r in libs],
            "sample_rates": [dict(r) for r in rates], "collections": [dict(r) for r in cols]}
