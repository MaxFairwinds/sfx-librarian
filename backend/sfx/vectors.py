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

from . import db

FILE_VEC = -1.0  # seg_start value marking the whole-file vector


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
            self.model, self.stamp = model, stamp
        finally:
            self.progress = (0, 0)
            self.lock.release()

    @property
    def loading(self) -> bool:
        return self.lock.locked()

    def __len__(self) -> int:
        return len(self.ids)

    def vector(self, file_id: int) -> np.ndarray | None:
        hit = np.nonzero(self.ids == file_id)[0]
        return self.files[hit[0]] if len(hit) else None

    def search(self, q: np.ndarray, allowed: np.ndarray | None = None, k: int = 200,
               exclude: int | None = None) -> list[tuple[int, float, float | None]]:
        """Best matches for a query vector: [(file_id, score, best_segment_start or None)].
        A long file scores as its best 10-second window, so a detail inside an ambience can be found."""
        if not len(self.ids):
            return []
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
        if allowed is not None:
            scores = np.where(np.isin(self.ids, allowed), scores, -np.inf)
        if exclude is not None:
            scores = np.where(self.ids == exclude, -np.inf, scores)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.ids[i]), float(scores[i]), float(best_seg[i]) if best_seg[i] >= 0 else None)
                for i in top if np.isfinite(scores[i])]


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

    def audio(self, path: str, start: float | None = None, end: float | None = None) -> np.ndarray:
        from . import clap

        with self._lock:
            windows = clap.load_windows(path, start, end)
            if not windows:
                raise ValueError("empty selection")
            return clap.file_vectors(self.model, windows)[0]
