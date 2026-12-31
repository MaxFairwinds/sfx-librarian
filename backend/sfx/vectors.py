"""Embedding storage, the resumable embed job, and in-memory vector search.

Vectors live in the same SQLite file as everything else (so the index stays one
file to copy or back up) and are searched as one numpy matrix: a few hundred
thousand 512-number vectors is a single matrix product, a few tens of ms.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from . import db, traits

FILE_VEC = -1.0  # seg_start value marking the whole-file vector
UNLIKE_Z, UNLIKE_OWN = 1.4, 0.5   # see VectorIndex.unlike
LEAN = 5.0                        # see VectorIndex.by_example

# Kinds of sound the matching model is asked to choose between (QueryModel.kinds): which of these a sound, or one
# hit inside a recording, sounds most like. Each is put to the model as "the sound of ...", the wording that
# agreed most often with what files are called. Checked on the 18,900 files of a 119,000-sound library whose
# name has exactly one of these words: the first choice is the same family of sound as the name says for about
# half of them, and one of the first three for about seven in ten; most misses are near-synonyms (a whoosh
# called a swish). So a hint about how something sounds, worth more where a name says nothing, never a fact.
KINDS = ("a thud|a thump|a knock|a tap|a click|a snap|a crack|a slap|a smack|a pop|a bang|a boom|a clang|a clank|"
         "a clink|a ding|a crunch|a crash|a smash|a splat|a squelch|a punch|a stomp|a footstep|a door slam|a gunshot|"
         "an explosion|a whoosh|a swish|a rustle|a scrape|a squeak|a creak|a rattle|a jingle|rolling|dragging|sliding|"
         "a zip|tearing|flapping|a whip crack|a hiss|a buzz|a hum|a rumble|a roar|crackling|sizzling|a drip|a splash|"
         "pouring|gurgling|bubbling|water flowing|rain|wind|thunder|fire|an engine|a motor|traffic|a crowd|applause|"
         "room tone|static|a beep|ringing|a bell|a chime|a whistle|a siren|an alarm|a tone|a drone|a musical note|"
         "a drum hit|a cymbal|speech|a laugh|a scream|a cough|breathing|a sigh|a dog bark|a growl|a meow|a bird call|"
         "insects|a howl").split("|")


def active_model(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = 'embed_model'").fetchone()
    return row["value"] if row else None


def counts(conn: sqlite3.Connection) -> dict:
    model = active_model(conn)
    total = conn.execute(
        "SELECT count(*) FROM files WHERE missing = 0 AND dup_of IS NULL AND error IS NULL").fetchone()[0]
    # Of those same files (duplicates and unreadable files are not counted on either side).
    done = conn.execute(
        """SELECT count(*) FROM files f JOIN embeddings e ON e.file_id = f.id AND e.model = ? AND e.seg_start = ?
           WHERE f.missing = 0 AND f.dup_of IS NULL AND f.error IS NULL""", (model, FILE_VEC)).fetchone()[0] if model else 0
    return {"model": model, "embedded": done, "total": total}


def coverage(conn: sqlite3.Connection) -> list[dict]:
    """Per library: how many of its sounds are in sound matching, how many are waiting for the next build,
    and how many could not be listened to (a file the audio reader cannot open)."""
    model = active_model(conn) or ""
    return [dict(r) for r in conn.execute(
        """SELECT f.source_id AS id, count(*) AS total, count(e.file_id) AS matched,
                  sum(e.file_id IS NULL AND x.file_id IS NOT NULL) AS unreadable,
                  sum(e.file_id IS NULL AND x.file_id IS NULL) AS waiting
           FROM files f
           LEFT JOIN embeddings e ON e.file_id = f.id AND e.model = ? AND e.seg_start = ?
           LEFT JOIN embed_errors x ON x.file_id = f.id AND x.model = ?
           WHERE f.missing = 0 AND f.dup_of IS NULL AND f.error IS NULL GROUP BY f.source_id""",
        (model, FILE_VEC, model))]


# --- embed job -----------------------------------------------------------------

def embed_all(model_name: str | None = None, limit: int | None = None,
              progress: Callable[[dict], None] | None = None, stop: threading.Event | None = None) -> dict:
    """Embed every file that has no vector yet. Safe to interrupt and re-run."""
    from . import clap, features

    db.init()
    conn = db.connect()
    report = progress or (lambda _: None)
    try:
        current = active_model(conn)
        model_name = model_name or current or clap.DEFAULT_MODEL
        if current and current != model_name:
            # One model per index: vectors from different models cannot be compared.
            conn.execute("DELETE FROM embeddings WHERE model != ?", (model_name,))
            conn.execute("DELETE FROM embed_errors")
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('embed_model', ?)", (model_name,))
        conn.commit()
        todo = conn.execute(
            """SELECT f.id, f.path FROM files f
               WHERE f.missing = 0 AND f.dup_of IS NULL AND f.error IS NULL
                 AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.file_id = f.id AND e.model = ? AND e.seg_start = ?)
                 AND NOT EXISTS (SELECT 1 FROM embed_errors x WHERE x.file_id = f.id AND x.model = ?)
               ORDER BY (SELECT count(*) FROM collection_items c WHERE c.file_id = f.id) DESC, f.root_id, f.id""",
            (model_name, FILE_VEC, model_name)).fetchall()
        if limit:
            todo = todo[:limit]
        totals = {"model": model_name, "todo": len(todo), "embedded": 0, "failed": 0, "seconds": 0.0}
        if not todo:
            return totals
        report({"phase": "loading model", "done": 0, "total": len(todo)})
        model = clap.Clap(model_name)
        totals["device"] = model.device
        t0 = time.time()

        def load(row):
            try:
                windows = clap.load_windows(row["path"])
                # The audio is in hand, so take the measured properties in the same pass.
                return row["id"], windows, None, features.measure([w for _, w in windows]) if windows else None
            except Exception as e:
                return row["id"], [], str(e)[:200], None

        chunk = 32
        with ThreadPoolExecutor(max_workers=4) as pool:  # decode + resample off the model's thread
            for i in range(0, len(todo), chunk):
                if stop and stop.is_set():
                    break
                writes: list[tuple[str, tuple]] = []   # written together below: the index is not held locked while the model runs
                for file_id, windows, err, measured in pool.map(load, todo[i:i + chunk]):
                    if not windows:
                        writes.append(("INSERT OR REPLACE INTO embed_errors (file_id, model, error) VALUES (?,?,?)",
                                       (file_id, model_name, err or "no audio")))
                        totals["failed"] += 1
                        continue
                    try:
                        vec, segs = clap.file_vectors(model, windows)
                    except Exception as e:
                        writes.append(("INSERT OR REPLACE INTO embed_errors (file_id, model, error) VALUES (?,?,?)",
                                       (file_id, model_name, str(e)[:200])))
                        totals["failed"] += 1
                        continue
                    rows = [(file_id, FILE_VEC, model_name, vec.tobytes())]
                    if len(segs) > 1 and segs[-1][0] + clap.WINDOW >= clap.SEGMENT_MIN:
                        rows += [(file_id, float(s), model_name, v.tobytes()) for s, v in segs]
                    writes += [("INSERT OR REPLACE INTO embeddings (file_id, seg_start, model, vec) VALUES (?,?,?,?)", r)
                               for r in rows]
                    writes.append((f"INSERT OR REPLACE INTO features (file_id, {', '.join(features.COLUMNS)}) "
                                   f"VALUES (?{',?' * len(features.COLUMNS)})",
                                   tuple([file_id] + [(measured or {}).get(k) for k in features.COLUMNS])))
                    totals["embedded"] += 1

                def save():
                    for sql, args in writes:
                        conn.execute(sql, args)
                db.write(conn, save)
                totals["seconds"] = round(time.time() - t0, 1)
                report({"phase": "embedding", "done": min(i + chunk, len(todo)), "total": len(todo),
                        "seconds": totals["seconds"]})
        return totals
    finally:
        conn.close()


# --- embedding on another Mac ---------------------------------------------------------
# Same idea as features.measure_to: a faster Mac with a copy of the audio does the listening and sends back
# only the results, which are matched to this Mac's files by content hash.

def worklist(out_path: str, root_ids: list[int], parent: str) -> int:
    """Write a small file listing the files of the given library folders that still need a vector, with their
    paths as they are on the other Mac: each library folder directly inside `parent`."""
    import os

    conn = db.connect()
    try:
        model = active_model(conn)
        out = sqlite3.connect(out_path)
        out.execute("DROP TABLE IF EXISTS files")
        out.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT, hash TEXT, root_id INTEGER, "
                    "missing INTEGER, dup_of INTEGER, error TEXT)")
        out.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
        out.execute("INSERT OR REPLACE INTO settings VALUES ('embed_model', ?)", (model,))
        n = 0
        for root_id in root_ids:
            root = conn.execute("SELECT path FROM roots WHERE id = ?", (root_id,)).fetchone()["path"]
            there = os.path.join(parent, os.path.basename(root.rstrip("/")))
            for r in conn.execute(
                    """SELECT f.id, f.path, f.hash FROM files f WHERE f.root_id = ? AND f.missing = 0
                         AND f.dup_of IS NULL AND f.error IS NULL AND NOT EXISTS
                         (SELECT 1 FROM embeddings e WHERE e.file_id = f.id AND e.model = ? AND e.seg_start = ?)""",
                    (root_id, model, FILE_VEC)):
                out.execute("INSERT INTO files VALUES (?,?,?,?,0,NULL,NULL)",
                            (r["id"], there + r["path"][len(root.rstrip("/")):], r["hash"], root_id))
                n += 1
        out.commit()
        out.close()
        return n
    finally:
        conn.close()


def embed_to(out_path: str, index_path: str, progress: Callable[[dict], None] | None = None) -> dict:
    """Embed and measure the files listed in `index_path` (read only; a worklist or a whole index) and write the
    results to `out_path`. Resumable."""
    from . import clap, features

    src = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    model_name = (src.execute("SELECT value FROM settings WHERE key = 'embed_model'").fetchone() or [None])[0] \
        or clap.DEFAULT_MODEL
    out = sqlite3.connect(out_path)
    out.execute("CREATE TABLE IF NOT EXISTS embedded (hash TEXT, seg_start REAL, model TEXT, vec BLOB, "
                "PRIMARY KEY (hash, seg_start, model))")
    out.execute(f"CREATE TABLE IF NOT EXISTS measured (hash TEXT PRIMARY KEY, file_id INTEGER, ok INTEGER, "
                f"{', '.join(c + ' REAL' for c in features.COLUMNS)})")
    done = {r[0] for r in out.execute("SELECT hash FROM embedded WHERE seg_start = ?", (FILE_VEC,))}
    todo = [r for r in src.execute("SELECT id, path, hash FROM files WHERE missing = 0 AND dup_of IS NULL "
                                   "AND error IS NULL AND hash IS NOT NULL ORDER BY root_id, id") if r[2] not in done]
    src.close()
    totals = {"model": model_name, "todo": len(todo), "embedded": 0, "failed": 0, "seconds": 0.0}
    if not todo:
        return totals
    model = clap.Clap(model_name)
    totals["device"] = model.device
    t0, report = time.time(), progress or (lambda _: None)

    def load(row):
        try:
            windows = clap.load_windows(row[1])
            return row, windows, features.measure([w for _, w in windows]) if windows else None
        except Exception:
            return row, [], None

    chunk = 32
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(todo), chunk):
            for (file_id, _path, digest), windows, measured in pool.map(load, todo[i:i + chunk]):
                if not windows:
                    totals["failed"] += 1
                    continue
                try:
                    vec, segs = clap.file_vectors(model, windows)
                except Exception:
                    totals["failed"] += 1
                    continue
                rows = [(digest, FILE_VEC, model_name, vec.tobytes())]
                if len(segs) > 1 and segs[-1][0] + clap.WINDOW >= clap.SEGMENT_MIN:
                    rows += [(digest, float(s), model_name, v.tobytes()) for s, v in segs]
                out.executemany("INSERT OR REPLACE INTO embedded VALUES (?,?,?,?)", rows)
                out.execute(f"INSERT OR REPLACE INTO measured VALUES (?,?,?{',?' * len(features.COLUMNS)})",
                            [digest, file_id, 1] + [(measured or {}).get(k) for k in features.COLUMNS])
                totals["embedded"] += 1
            out.commit()
            totals["seconds"] = round(time.time() - t0, 1)
            report({"phase": "embedding", "done": min(i + chunk, len(todo)), "total": len(todo),
                    "seconds": totals["seconds"]})
    out.close()
    return totals


def import_from(path: str) -> dict:
    """Read vectors made elsewhere (embed_to) into this index, for files that have none. Matched by content hash."""
    db.init()
    conn = db.connect()
    try:
        model = active_model(conn)
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        got: dict[str, list] = {}
        for digest, start, vec in src.execute("SELECT hash, seg_start, vec FROM embedded WHERE model = ?", (model,)):
            got.setdefault(digest, []).append((start, vec))
        src.close()
        want = conn.execute(
            """SELECT f.id, f.hash FROM files f WHERE f.missing = 0 AND f.hash IS NOT NULL AND NOT EXISTS
               (SELECT 1 FROM embeddings e WHERE e.file_id = f.id AND e.model = ? AND e.seg_start = ?)""",
            (model, FILE_VEC)).fetchall()
        rows = [(r["id"], start, model, vec) for r in want for start, vec in got.get(r["hash"], [])]

        def save():
            conn.executemany("INSERT OR REPLACE INTO embeddings (file_id, seg_start, model, vec) VALUES (?,?,?,?)", rows)
            conn.execute(f"DELETE FROM embed_errors WHERE file_id IN ({','.join(str(r['id']) for r in want if r['hash'] in got) or 'NULL'})")
        db.write(conn, save)
        return {"files_in_file": len(got), "imported": sum(1 for r in want if r["hash"] in got)}
    finally:
        conn.close()


# --- in-memory index --------------------------------------------------------------

class VectorIndex:
    """All vectors of the active model, loaded once and refreshed when the table grows."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model: str | None = None
        self.stamp = None
        self.ids = np.zeros(0, dtype=np.int64)        # file id per row of `files`
        self.files = np.zeros((0, 1), dtype=np.float32)
        self.seg_row = np.zeros(0, dtype=np.int64)    # row in `files` each segment belongs to
        self.seg_start = np.zeros(0, dtype=np.float32)
        self.segs = np.zeros((0, 1), dtype=np.float32)
        self.checked = 0.0
        self.progress = (0, 0)                        # vectors read so far and in all, while loading
        self.traits = traits.Traits()                 # what is in a sound and where it was heard from (traits.py)
        self.centre: np.ndarray | None = None         # the mean of all sounds: what they have in common
        self.reads = np.zeros((0, 0), dtype=np.float32)   # each sound's reading per trait, in the order of `ids`
        self.highest = np.zeros((0, 0), dtype=np.float32) # the same, of the 10-second stretch where it is highest
        self.said: dict[int, set[str]] = {}           # the sides a sound's name takes outright ("distant", "interior")
        self.trait_lock = threading.Lock()
        self.traits_stamp = None                      # the `stamp` these were read at

    def refresh(self, conn: sqlite3.Connection, force: bool = False) -> None:
        if not force and time.time() - self.checked < 5:
            return
        # Reading every vector from a cold disk takes a minute or two for a big library. Whoever is not the
        # one reading carries on with what is loaded so far (nothing, the first time) instead of waiting:
        # the app opens at once and searches by keyword until matching by meaning is ready.
        if not self.lock.acquire(blocking=force):
            return
        try:
            self.checked = time.time()
            model = active_model(conn)
            stamp = (model,) + tuple(conn.execute(
                "SELECT count(*), coalesce(max(rowid), 0) FROM embeddings WHERE model = ?", (model,)).fetchone())
            if stamp == self.stamp:
                return
            ids, vecs, sfile, sstart, svecs = [], [], [], [], []
            self.progress = (0, stamp[1])
            # Read in the order the table is stored, then put in order here. Asking the database for them in
            # order makes it hop about the file, which on a spinning disk takes minutes instead of seconds.
            for n, (file_id, start, blob) in enumerate(conn.execute(
                    "SELECT file_id, seg_start, vec FROM embeddings NOT INDEXED WHERE model = ?", (model,))):
                if n % 2000 == 0:
                    self.progress = (n, stamp[1])
                v = np.frombuffer(blob, dtype=np.float32)
                if start == FILE_VEC:
                    ids.append(file_id); vecs.append(v)
                else:
                    sfile.append(file_id); sstart.append(start); svecs.append(v)
            order = sorted(range(len(ids)), key=ids.__getitem__)
            ids, vecs = [ids[i] for i in order], [vecs[i] for i in order]
            order = sorted(range(len(sfile)), key=lambda i: (sfile[i], sstart[i]))
            sfile, sstart, svecs = [sfile[i] for i in order], [sstart[i] for i in order], [svecs[i] for i in order]
            dim = len(vecs[0]) if vecs else 1
            self.ids = np.array(ids, dtype=np.int64)
            self.files = np.stack(vecs) if vecs else np.zeros((0, dim), dtype=np.float32)
            row_of = {fid: i for i, fid in enumerate(ids)}
            keep = [i for i, fid in enumerate(sfile) if fid in row_of]
            self.seg_row = np.array([row_of[sfile[i]] for i in keep], dtype=np.int64)
            self.seg_start = np.array([sstart[i] for i in keep], dtype=np.float32)
            self.segs = np.stack([svecs[i] for i in keep]) if keep else np.zeros((0, dim), dtype=np.float32)
            self.centre = self.files.mean(axis=0) if len(ids) else None
            self.model, self.stamp = model, stamp
        finally:
            self.progress = (0, 0)
            self.lock.release()

    def read_traits(self, conn: sqlite3.Connection) -> None:
        """Read every sound's traits off its vectors, unless that is done. Takes a second or two for a large library,
        so it is not part of `refresh`, which search by meaning waits for."""
        with self.trait_lock:
            if self.traits_stamp != self.stamp:
                stamp = self.stamp
                self._read_traits(conn, self.model)
                self.traits_stamp = stamp

    def _read_traits(self, conn: sqlite3.Connection, model: str | None) -> None:
        if not len(self.ids) or self.traits.model != model:   # learned for another matching model
            self.reads = self.highest = np.zeros((0, 0), dtype=np.float32)
            return
        reads = self.traits.read(self.files)
        measured = {r[0]: r[1:] for r in conn.execute(f"SELECT file_id, {', '.join(traits.FIGURES)} FROM features")}
        none = (None,) * len(traits.FIGURES)
        reads[:, self.traits.col("far")] += self.traits.lean(traits.figures([measured.get(int(i), none) for i in self.ids]))
        highest = reads.copy()
        if len(self.segs):
            np.maximum.at(highest, self.seg_row, self.traits.read(self.segs))
        rows = conn.execute("SELECT f.id, f.name, m.fx_name FROM files f LEFT JOIN metadata m ON m.file_id = f.id").fetchall()
        said = {rows[k][0]: sides for k, sides in traits.said_by([f"{r[1]} {r[2] or ''}" for r in rows]).items()}
        self.reads, self.highest, self.said = reads, highest, said

    def having(self, trait: str) -> set[int]:
        """Ids of the sounds that read as having this in them, in the recording as a whole or any stretch of it."""
        if len(self.highest) != len(self.ids) or not len(self.ids):
            return set()
        return set(self.ids[self.highest[:, self.traits.col(trait)] > self.traits.cut[trait]].tolist())

    def side(self, trait: str, first: bool) -> set[int]:
        """Ids of the sounds on one side of a pair (traits.SIDES): by their name where it says so, else by the reading."""
        want, other = traits.SIDES[trait] if first else traits.SIDES[trait][::-1]
        named = {i for i, s in self.said.items() if want in s and other not in s}
        if len(self.reads) != len(self.ids) or not len(self.ids):
            return named
        reads = self.reads[:, self.traits.col(trait)]
        near = set(self.ids[(reads >= self.traits.cut[trait]) if first else (reads <= self.traits.low[trait])].tolist())
        return named | {i for i in near if not (other in self.said.get(i, ()) and want not in self.said.get(i, ()))}

    def reading(self, file_ids: list[int]) -> dict[int, tuple[list[str], list[str]]]:
        """For each of these sounds: which side of each pair (traits.SIDES) it is on, those it is on neither side of
        left out, and what is in it (traits.HAS). What its name says counts before what was read."""
        if len(self.reads) != len(self.ids) or not len(self.ids) or not file_ids:
            return {}
        out, t = {}, self.traits
        want = np.asarray(file_ids, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.ids, want), len(self.ids) - 1)
        for i, k in zip(file_ids, at):
            if self.ids[k] != i:
                continue
            sides, said = [], self.said.get(i, ())
            for trait, (yes, no) in traits.SIDES.items():
                r = self.reads[k, t.col(trait)]
                if (yes in said) != (no in said):
                    sides.append(yes if yes in said else no)
                elif r >= t.cut[trait] or r <= t.low[trait]:
                    sides.append(yes if r >= t.cut[trait] else no)
            out[i] = (sides, [n for n in traits.HAS if self.highest[k, t.col(n)] > t.cut[n]])
        return out

    @property
    def loading(self) -> bool:
        return self.lock.locked()

    def __len__(self) -> int:
        return len(self.ids)

    def vector(self, file_id: int) -> np.ndarray | None:
        hit = np.nonzero(self.ids == file_id)[0]
        return self.files[hit[0]] if len(hit) else None

    def vectors(self, file_ids: list[int]) -> dict[int, np.ndarray]:
        """The whole-file vector of each of these sounds that has one."""
        if not len(self.ids) or not file_ids:
            return {}
        want = np.asarray(file_ids, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.ids, want), len(self.ids) - 1)
        return {int(i): self.files[k] for i, k in zip(want, at) if self.ids[k] == i}

    def stretches(self, starts: dict[int, float | None]) -> dict[int, np.ndarray]:
        """The vector of each of these sounds or, where a start is given, of the 10-second window that starts there."""
        out = self.vectors(list(starts))
        for i, start in starts.items():
            if start is not None and i in out:
                row = int(np.searchsorted(self.ids, i))
                a, b = np.searchsorted(self.seg_row, [row, row + 1])
                if b > a:
                    k = a + int(np.argmin(np.abs(self.seg_start[a:b] - start)))
                    if abs(float(self.seg_start[k]) - start) < 1.0:
                        out[i] = self.segs[k]
        return out

    def sweep(self, descriptions: list[np.ndarray], allowed: np.ndarray | None = None, k: int = 300,
              plus: np.ndarray | None = None) -> list[tuple[int, float, float | None]]:
        """The sounds that fit any of several descriptions of one sound best: [(file_id, score, best window or None)].

        Each description's scores are counted in standard deviations from the library's mean, so one that scores
        high across the board does not drown the others; a sound's score is half its best and half its average
        over them. (Taking the best alone, the average alone, the mean of the descriptions or a fusion of ranks did
        no better on eight sounds, judged by names: 41 to 45 right in the first 200.) `plus`, in the order of
        `ids`, is added to the scores."""
        if not len(self.ids) or not descriptions:
            return []
        each, where = [], []
        for q in descriptions:
            s, at = self.best(q)
            each.append((s - s.mean()) / (s.std() + 1e-9)); where.append(at)
        each = np.stack(each)
        scores = 0.5 * each.max(axis=0) + 0.5 * each.mean(axis=0)
        if plus is not None:
            scores = scores + plus
        if allowed is not None:
            scores = np.where(np.isin(self.ids, allowed), scores, -np.inf)
        best = np.stack(where)[each.argmax(axis=0), np.arange(len(scores))]
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.ids[i]), float(scores[i]), float(best[i]) if best[i] >= 0 else None) for i in top if np.isfinite(scores[i])]

    def best(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per sound, in the order of `ids`: how well its best 10-second window matches a query vector, and
        where that window starts (-1 when the file as a whole matches best)."""
        scores = self.files @ q
        best_seg = np.full(len(scores), -1.0, dtype=np.float32)
        if len(self.segs):
            s = self.segs @ q
            order = np.argsort(s)  # ascending, so the best segment per file is written last
            better = s[order] > scores[self.seg_row[order]]
            rows = self.seg_row[order][better]
            scores = scores.copy()
            scores[rows] = s[order][better]
            best_seg[rows] = self.seg_start[order][better]
        return scores, best_seg

    def search(self, q: np.ndarray, allowed: np.ndarray | None = None, k: int = 200,
               exclude: int | None = None) -> list[tuple[int, float, float | None]]:
        """Best matches for a query vector: [(file_id, score, best_segment_start or None)].
        A long file scores as its best 10-second window, so a detail inside an ambience can be found."""
        if not len(self.ids):
            return []
        scores, best_seg = self.best(q)
        if allowed is not None:
            scores = np.where(np.isin(self.ids, allowed), scores, -np.inf)
        if exclude is not None:
            scores = np.where(self.ids == exclude, -np.inf, scores)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.ids[i]), float(scores[i]), float(best_seg[i]) if best_seg[i] >= 0 else None)
                for i in top if np.isfinite(scores[i])]

    def by_example(self, ids: list[int], liked: list[int], rejected: list[int]) -> dict[int, tuple[float, float]]:
        """A new order for a list of sounds (`ids`, best first) that leans towards sounds the user liked and away
        from ones they turned down: for each of `ids`, (what to order by, smallest first; its lean).

        A sound's lean is how much more it sounds like the liked examples than the list usually does, less how
        much more it sounds like the rejected ones than the list usually does (its similarity to the mean vector
        of each, over the list's median; either set of examples may be empty). A sound that is no nearer to
        either than most keeps its place: what to order by is its place in the list, as a share of the list's
        length, less LEAN times its lean. Empty when none of the examples has a vector.

        Checked on 12 searches in a library of 119,000 sounds where the names say which results are the unwanted
        kind (rain with thunder in it, doors that creak, cars with a horn ...), over each search's 350 to 400
        candidates ordered by their match to a description, with examples drawn at random 20 times. Unwanted
        sounds among the first 20: 21 in 100 as they came; 7 with three liked and three rejected examples; 8 with
        one of each; 10 with three rejected alone; 16 with three liked alone. With rejected examples alone the
        list stays what it was otherwise: two in three of the good sounds that were in the first 20 are still in
        the first 40. (Ordering by the match plus the difference of the two similarities got to 5 in 100, but
        drifted: it filled the top with whatever sounds least like the rejected ones, on topic or not.) An order,
        not a filter: as a yes-or-no rule, "nearer the rejected than the liked" caught three in four of the
        unwanted and nearly half of the rest.
        """
        if not len(self.ids) or len(self.files) != len(self.ids) or not ids:   # nothing read yet, or mid-read
            return {}
        have, lack = self.vectors(liked), self.vectors(rejected)
        if not (have or lack):
            return {}
        want = np.asarray(ids, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.ids, want), len(self.ids) - 1)
        ok = self.ids[at] == want
        lean = np.zeros(len(want), dtype=np.float32)
        if ok.any():
            for examples, sign in ((have, 1.0), (lack, -1.0)):
                if examples:
                    near = self.files[at[ok]] @ np.mean(list(examples.values()), axis=0)
                    lean[ok] += sign * np.maximum(near - np.median(near), 0.0)
        place = np.arange(len(want), dtype=np.float32) / len(want)
        return {int(i): (float(p - LEAN * l), float(l)) for i, p, l in zip(want, place, lean)}

    def unlike(self, avoid: list[np.ndarray], wanted: np.ndarray | None = None) -> np.ndarray:
        """Ids of the sounds that sound like one of the `avoid` descriptions (text vectors).

        A score against a description only means something next to how the rest of the library scores against
        it (a single word scores lower across the board than a sentence does), so each score is counted in
        standard deviations from the library's mean. A sound is picked out when it stands UNLIKE_Z out for
        something to avoid, less UNLIKE_OWN of how far it stands out for `wanted`: a sound that is clearly
        the wanted thing has to be clearly the unwanted thing too.

        Checked against the names in a library of 119,000 sounds, for 14 pairs (rain with and without
        "thunder" in the name, doors with and without "creak", cars and "horn" ...): this picks out a little
        over half of the sounds named as the thing to avoid, and one in ten of the others. It works well for
        thunder, horns, creaking hinges and breaking glass, and hardly at all for "metal" or "whistling". So
        callers move these sounds down a list; they do not remove them.
        """
        if not len(self.ids) or not avoid:
            return np.zeros(0, dtype=np.int64)

        def stands_out(v: np.ndarray) -> np.ndarray:
            scores = self.best(v)[0]
            if len(scores) < 1000:      # too few sounds to say what is usual here: what is usual in a big library
                return scores / 0.10
            return (scores - scores.mean()) / (scores.std() + 1e-9)

        own = UNLIKE_OWN * stands_out(wanted) if wanted is not None else 0.0
        out = np.zeros(len(self.ids), dtype=bool)
        for v in avoid:
            out |= stands_out(v) - own >= UNLIKE_Z
        return self.ids[out]


# --- query-side model (lives in the API process) -------------------------------------

class QueryModel:
    """Loads CLAP in the background and embeds search text, with a small cache for repeated queries."""

    def __init__(self):
        self.model = None
        self.name: str | None = None
        self.error: str | None = None
        self._loading = False
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def ensure(self, name: str | None) -> bool:
        """True when the model for `name` is ready. Starts loading it otherwise."""
        if not name:
            return False
        if self.model is not None and self.name == name:
            return True
        if not self._loading:
            self._loading = True
            threading.Thread(target=self._load, args=(name,), daemon=True).start()
        return False

    def _load(self, name: str) -> None:
        try:
            from . import clap

            model = clap.Clap(name)
            model.embed_text(["warm up"])
            self.model, self.name, self.error = model, name, None
            self._cache.clear()
        except Exception as e:
            self.error = str(e)[:300]
        finally:
            self._loading = False

    @property
    def loading(self) -> bool:
        return self._loading

    def text(self, q: str) -> np.ndarray:
        key = " ".join(q.lower().split())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            v = self.model.embed_text([key])[0]
            self._cache[key] = v
            if len(self._cache) > 512:
                self._cache.popitem(last=False)
            return v

    def kinds(self, vecs: np.ndarray, top: int = 3) -> list[list[tuple[str, float]]]:
        """For each audio vector, the kinds of sound (KINDS) it is closest to: [(word, score)], best first."""
        if not len(vecs):
            return []
        with self._lock:
            if getattr(self, "_kinds_for", None) != self.name:
                self._kinds = np.concatenate([self.model.embed_text([f"the sound of {k}" for k in KINDS[i:i + 32]])
                                              for i in range(0, len(KINDS), 32)])
                self._kinds_for = self.name
            labels = self._kinds
        scores = np.asarray(vecs, dtype=np.float32) @ labels.T
        order = np.argsort(-scores, axis=1)[:, :top]
        word = lambda k: KINDS[k].split(" ", 1)[1] if KINDS[k].startswith(("a ", "an ")) else KINDS[k]
        return [[(word(k), round(float(scores[i, k]), 2)) for k in row] for i, row in enumerate(order)]

    def audio(self, path: str, start: float | None = None, end: float | None = None) -> np.ndarray:
        from . import clap

        with self._lock:
            windows = clap.load_windows(path, start, end)
            if not windows:
                raise ValueError("empty selection")
            return clap.file_vectors(self.model, windows)[0]

    def windows(self, path: str, starts: list[float], stale=lambda: False) -> np.ndarray | None:
        """The vectors of the 10-second windows of a file that begin at `starts`; None when `stale()` says, between
        two of them, that they are no longer wanted."""
        from . import clap

        out = []
        for start in starts:
            if stale():
                return None
            got = clap.load_windows(path, start, start + clap.WINDOW)
            with self._lock:
                out.append(self.model.embed_audio([w for _, w in got[:1]])[0] if got else np.zeros(512, dtype=np.float32))
        return np.stack(out)

    def parts(self, path: str, spans: list[tuple[float, float]]) -> np.ndarray:
        """One vector per (start, end) stretch of a file, in seconds: each stretch heard on its own, the way a
        file holding nothing else would be. Up to one window of each stretch is heard."""
        import soundfile as sf

        from . import clap

        waves = []
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            for start, end in spans:
                a = max(0, min(f.frames, int(round(start * sr))))
                b = max(a, min(f.frames, int(round(min(end, start + clap.WINDOW) * sr))))
                f.seek(a)
                x = clap._to_model_rate(f.read(b - a, dtype="float32", always_2d=True), sr) if b > a else np.zeros(0, np.float32)
                if len(x) < clap.SR // 100:
                    x = np.zeros(clap.SR // 100, dtype=np.float32)
                # The model repeats a short sound to fill its window; without a fade, a stretch cut out of a
                # running recording would click at every repeat.
                fade = min(len(x) // 2, clap.SR // 400)
                if fade > 1:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    x[:fade] *= ramp
                    x[-fade:] *= ramp[::-1]
                waves.append(x)
        with self._lock:
            return np.concatenate([self.model.embed_audio(waves[i:i + 8]) for i in range(0, len(waves), 8)]) \
                if waves else np.zeros((0, 512), dtype=np.float32)
