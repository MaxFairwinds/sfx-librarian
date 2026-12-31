"""Keyword search over the index. The vector half (CLAP) plugs in here in
Milestone 2 and is fused with this list by reciprocal rank."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .db import FAVORITES_ID

# bm25 column weights: name, fx_name, description, keywords, category, library, folders
_WEIGHTS = "10.0, 8.0, 4.0, 4.0, 3.0, 1.0, 2.0"

_SELECT = f"""
SELECT f.id, f.path, f.name, f.ext, f.duration, f.sample_rate, f.bit_depth, f.channels, f.missing, f.error,
       m.cat_id, m.category, m.subcategory, m.fx_name, m.description, m.keywords, m.creator,
       s.id AS source_id, s.name AS library, m.user_edited,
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
    keep: set[int] | None = None     # only these sounds: what is left after asking for traits (traits.py)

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
        if self.keep is not None:
            where.append("sfx_keeps(f.id)")   # `keeps` has to have been called on the connection
        return " AND ".join(where), args

    def keeps(self, conn: sqlite3.Connection, ids: set[int]) -> None:
        """Narrow this connection's searches to these sounds."""
        self.keep = ids
        conn.create_function("sfx_keeps", 1, ids.__contains__, deterministic=True)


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


class Last:
    """Sounds to list after all the others in a search: the ones named as, or sounding like, something the
    search was told to avoid. They are moved down and marked, not removed (see vectors.VectorIndex.unlike for
    how sure the sounding-like part is). Belongs to one connection: the ids are put in a temporary table there,
    so that keyword searches can order by them."""

    sql = "EXISTS (SELECT 1 FROM put_last p WHERE p.id = f.id)"

    def __init__(self, conn: sqlite3.Connection, ids):
        self.ids = {int(i) for i in ids}
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS put_last (id INTEGER PRIMARY KEY)")
        conn.execute("DELETE FROM put_last")
        conn.executemany("INSERT INTO put_last VALUES (?)", [(i,) for i in self.ids])
        conn.commit()

    def mark(self, rows: list[dict]) -> list[dict]:
        """The rows with the marked ones moved to the end, each part keeping its order."""
        for r in rows:
            if r["id"] in self.ids:
                r["avoid"] = True
        return [r for r in rows if not r.get("avoid")] + [r for r in rows if r.get("avoid")]

    def split(self, hits: list) -> list:
        """The same for (file_id, ...) tuples."""
        return [h for h in hits if h[0] not in self.ids] + [h for h in hits if h[0] in self.ids]


# Words that say nothing about which sound is meant.
_FILLER = {"a", "an", "the", "of", "and", "or", "in", "on", "with", "to", "like", "sound", "sounds", "sounding",
           "noise", "noises", "something", "some", "any", "very", "too", "no", "not", "it", "is", "that"}


def named(conn: sqlite3.Connection, phrase: str) -> list[int]:
    """Ids of the sounds whose name, description, keywords or category say `phrase` ("whoosh" also finds
    "whooshes"). Only for a phrase of one or two telling words: a longer one describes a sound, and is not
    something to look for in a name."""
    words = [w for w in re.findall(r"\w+", phrase.lower(), re.UNICODE) if w not in _FILLER]
    if not 1 <= len(words) <= 2:
        return []
    expr = "{name fx_name description keywords category} : (" + " AND ".join(f'"{w}"' for w in words) + ")"
    try:
        return [r[0] for r in conn.execute("SELECT rowid FROM files_fts WHERE files_fts MATCH ?", (expr,))]
    except sqlite3.OperationalError:
        return []


def search(conn: sqlite3.Connection, q: str, filters: Filters | None = None, limit: int = 100,
           offset: int = 0, last: Last | None = None) -> dict:
    filters = filters or Filters()
    where, args = filters.sql()
    match = build_match(q or "")
    after = f"{Last.sql}, " if last and last.ids else ""   # the sounds to avoid come after the others, whatever the order

    def marked(rows) -> list[dict]:
        return last.mark([dict(r) for r in rows]) if last else [dict(r) for r in rows]

    if not match:
        total = conn.execute(f"SELECT count(*) FROM files f {_JOINS} WHERE {where}", args).fetchone()[0]
        order = "fav DESC, f.name COLLATE NOCASE" if filters.collection_id is None else "f.name COLLATE NOCASE"
        order = f"{filters.order}, {order}" if filters.order else order
        rows = conn.execute(f"{_SELECT} FROM files f {_JOINS} WHERE {where} ORDER BY {after}{order} LIMIT ? OFFSET ?",
                            args + [limit, offset]).fetchall()
        return {"total": total, "mode": "browse", "results": marked(rows)}

    def run(expr: str):
        base = f"FROM files_fts JOIN files f ON f.id = files_fts.rowid {_JOINS} WHERE files_fts MATCH ? AND {where}"
        total = conn.execute(f"SELECT count(*) {base}", [expr] + args).fetchone()[0]
        # bm25 is negative (lower is better); favorites and previously used sounds get a small boost.
        rows = conn.execute(
            f"""{_SELECT}, bm25(files_fts, {_WEIGHTS}) AS score {base}
                ORDER BY {after}{filters.order + ',' if filters.order else ''} score * (1.0 + 0.2 * fav + 0.1 * used)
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
    return {"total": total, "mode": mode, "results": marked(rows)}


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


def hybrid(conn: sqlite3.Connection, q: str, filters: Filters, limit: int, offset: int, index, qvec,
           last: Last | None = None) -> dict:
    """Keyword and CLAP results merged by reciprocal-rank fusion: a sound scores 1/(60+rank)
    in each list it appears in, so exact names and good-sounding matches both rise."""
    kw = search(conn, q, filters, POOL, 0, last)   # with sounds to avoid at the end, others take their places in the pool
    vec = relevant(index.search(qvec, allowed_ids(conn, filters), POOL), HYBRID_FLOOR, HYBRID_MARGIN)
    vec = last.split(vec) if last else vec
    if not vec or filters.sort in SORTS:
        # Sorted by a property: every sound that has the words, in that order (sound-alikes without the words
        # would have no place in such a list).
        return search(conn, q, filters, limit, offset, last)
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
    if last:
        ranked = last.mark(ranked)
    return {"total": len(ranked), "mode": "hybrid", "keyword_total": kw["total"] if kw["mode"] == "all" else 0,
            "results": ranked[offset:offset + limit]}


def by_vector(conn: sqlite3.Connection, qvec, filters: Filters, limit: int, index, exclude: int | None = None,
              audio_query: bool = False, last: Last | None = None) -> dict:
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
    if last:
        out = last.mark(out)
    return {"total": len(out), "mode": "similar", "results": out}


def facets(conn: sqlite3.Connection) -> dict:
    live = "f.missing = 0 AND f.dup_of IS NULL"
    cats = conn.execute(
        f"""SELECT m.category AS name, count(*) AS n FROM files f JOIN metadata m ON m.file_id = f.id
            WHERE {live} AND m.category IS NOT NULL GROUP BY m.category ORDER BY m.category""").fetchall()
    libs = conn.execute(
        f"""SELECT s.id, s.name, s.notes,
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
