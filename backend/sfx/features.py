"""Measured properties of a sound: level, peak, brightness, pitch, how tonal it is, and attack time.

One pass over each file, on the same mono 48 kHz windows the sound-matching model listens to (long files are
sampled, see clap.load_windows), so the figures describe the sound as a whole and cost one read of the file.
They are plain signal measurements, good for sorting and filtering ("the loudest", "lowest pitched",
"sharpest attack"); they say nothing about what the sound is.
"""
from __future__ import annotations

import math
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from . import db

SR = 48000
FRAME, HOP = 2048, 1024          # 43 ms frames for level and spectrum
PITCH_SR, PITCH_FRAME = 24000, 4096   # pitch is found on a 2x decimated signal: 170 ms frames, 30 Hz to 5 kHz
PITCH_MIN, PITCH_MAX = 30.0, 5000.0
TONAL = 0.6                      # at or above this, the pitch is worth reporting

COLUMNS = ("loudness", "peak", "brightness", "noisiness", "pitch", "tonal", "attack")
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _db(x: float) -> float:
    return round(20 * math.log10(max(x, 1e-6)), 1)


def note_name(hz: float) -> str:
    n = int(round(69 + 12 * math.log2(hz / 440.0)))
    return f"{NOTES[n % 12]}{n // 12 - 1}"


def _frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _pitch(x: np.ndarray, loud_at: np.ndarray) -> tuple[float | None, float]:
    """(fundamental in Hz or None, how periodic the sound is from 0 to 1), from the loudest stretches."""
    n = len(x) // 2
    low = x[:n * 2].reshape(n, 2).mean(axis=1)            # crude 2x decimation; fine below 5 kHz
    frames = _frames(low, PITCH_FRAME, PITCH_FRAME // 2)
    energy = (frames ** 2).sum(axis=1)
    pick = np.argsort(-energy)[:24]
    pick = pick[energy[pick] > energy[pick[0]] * 0.05] if len(pick) else pick
    lo, hi = int(PITCH_SR / PITCH_MAX), int(PITCH_SR / PITCH_MIN)
    found = []
    for f in frames[pick]:
        f = f - f.mean()
        spec = np.fft.rfft(f * np.hanning(len(f)), 2 * PITCH_FRAME)
        ac = np.fft.irfft(np.abs(spec) ** 2)[:hi + 2]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        # The first strong peak after the autocorrelation has dipped; taking the highest one overall would
        # often land on a multiple of the period (an octave too low).
        below = np.nonzero(ac[:hi] < 0.3)[0]
        start = max(lo, below[0]) if len(below) else lo
        if start >= hi:
            found.append((0.0, 0.0))
            continue
        seg = ac[start:hi]
        top = seg.max()
        cands = np.nonzero(seg >= top * 0.9)[0]
        k = start + int(cands[0])
        while k + 1 < hi and ac[k + 1] > ac[k]:
            k += 1
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        found.append((PITCH_SR / (k + shift), float(b)))
    if not found:
        return None, 0.0
    strength = float(np.median([s for _, s in found]))
    good = [hz for hz, s in found if s >= TONAL and hz > 0]
    if len(good) < max(1, len(found) // 2):
        return None, round(max(0.0, min(1.0, strength)), 3)
    hz = float(np.median(good))
    steady = np.mean([abs(math.log2(g / hz)) < 1 / 12 for g in good])   # share of frames within a semitone
    return (round(hz, 1) if steady >= 0.5 else None), round(max(0.0, min(1.0, strength * steady)), 3)


def measure(windows: list[np.ndarray]) -> dict | None:
    """Properties of a sound given as mono 48 kHz float arrays. None for silence."""
    x = np.concatenate(windows) if len(windows) > 1 else windows[0]
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 1e-5:
        return None
    frames = _frames(x, FRAME, HOP)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    active = rms >= rms.max() * 0.03          # within 30 dB of the loudest frame: leaves out silence and tails
    level = float(np.sqrt((rms[active] ** 2).mean()))

    spec = np.abs(np.fft.rfft(frames[active][:400] * np.hanning(FRAME), axis=1)) ** 2
    power = spec.mean(axis=0)
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    band = (freqs >= 40) & (freqs <= 16000)
    p, f = power[band], freqs[band]
    centroid = float((f * p).sum() / max(p.sum(), 1e-20))
    flat = float(np.exp(np.log(p + 1e-20).mean()) / max(p.mean(), 1e-20))

    pitch, tonal = _pitch(x, active)

    # Attack: from the sound first reaching 10% of its first peak to reaching 90% of it, on a 1 ms envelope.
    head = np.abs(windows[0][:SR * 10])
    env = head[:len(head) // 48 * 48].reshape(-1, 48).max(axis=1)
    attack = None
    if len(env) > 4:
        first_peak = float(env.max())
        over = np.nonzero(env >= 0.1 * first_peak)[0]
        if len(over):
            hit = np.nonzero(env[over[0]:] >= 0.9 * first_peak)[0]
            attack = float(hit[0]) if len(hit) else None      # milliseconds
    return {"loudness": _db(level), "peak": _db(peak), "brightness": round(centroid, 0),
            "noisiness": round(flat, 4), "pitch": pitch, "tonal": tonal, "attack": attack}


def store(conn: sqlite3.Connection, file_id: int, m: dict | None) -> None:
    m = m or {}
    conn.execute(f"INSERT OR REPLACE INTO features (file_id, {', '.join(COLUMNS)}) VALUES (?{',?' * len(COLUMNS)})",
                 [file_id] + [m.get(k) for k in COLUMNS])


def describe(r: dict) -> str:
    """A few words for a row that has the feature columns, e.g. "-18 dB, pitch A2 (110 Hz), bright, sharp attack"."""
    if r.get("loudness") is None:
        return ""
    parts = [f"level {r['loudness']:.0f} dB"]
    if r.get("pitch") and (r.get("tonal") or 0) >= TONAL:
        parts.append(f"pitch {note_name(r['pitch'])} ({r['pitch']:.0f} Hz)")
    elif (r.get("tonal") or 0) < 0.3:
        parts.append("unpitched")
    b = r.get("brightness") or 0
    parts.append("dark" if b < 700 else "bright" if b > 4500 else "")
    a = r.get("attack")
    parts.append("" if a is None else "sharp attack" if a <= 8 else "slow attack" if a >= 150 else "")
    return ", ".join(p for p in parts if p)


def counts(conn: sqlite3.Connection) -> dict:
    total = conn.execute("SELECT count(*) FROM files WHERE missing = 0 AND dup_of IS NULL AND error IS NULL").fetchone()[0]
    done = conn.execute("SELECT count(*) FROM features x JOIN files f ON f.id = x.file_id "
                        "WHERE f.missing = 0 AND f.dup_of IS NULL AND f.error IS NULL").fetchone()[0]
    return {"measured": done, "total": total}


def analyze_all(limit: int | None = None, progress: Callable[[dict], None] | None = None, workers: int = 4) -> dict:
    """Measure every file that has no figures yet. Safe to interrupt and run again."""
    from . import clap

    db.init()
    conn = db.connect()
    report = progress or (lambda _: None)
    try:
        todo = conn.execute(
            """SELECT f.id, f.path FROM files f WHERE f.missing = 0 AND f.dup_of IS NULL AND f.error IS NULL
                 AND NOT EXISTS (SELECT 1 FROM features x WHERE x.file_id = f.id)
               ORDER BY (SELECT count(*) FROM collection_items c WHERE c.file_id = f.id) DESC, f.root_id, f.id""").fetchall()
        if limit:
            todo = todo[:limit]
        totals = {"todo": len(todo), "measured": 0, "failed": 0, "seconds": 0.0}
        t0 = time.time()

        def one(row):
            try:
                windows = clap.load_windows(row["path"])
                return row["id"], measure([w for _, w in windows]) if windows else None, bool(windows)
            except Exception:
                return row["id"], None, False

        chunk = 64
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(todo), chunk):
                got = list(pool.map(one, todo[i:i + chunk]))   # measure first, then write in one short step

                def save():
                    for file_id, m, _ok in got:
                        store(conn, file_id, m)   # an unreadable or silent file gets an empty row, so it is not retried
                db.write(conn, save)
                for _id, _m, ok in got:
                    totals["measured" if ok else "failed"] += 1
                totals["seconds"] = round(time.time() - t0, 1)
                report({"done": min(i + chunk, len(todo)), "total": len(todo), "seconds": totals["seconds"]})
        return totals
    finally:
        conn.close()


# --- measuring on another Mac --------------------------------------------------------
# The index on the working Mac keeps changing, so a faster Mac that has a copy of the audio does not send its
# whole index back: it writes only the measurements to a small file (`measure_to`), and the working Mac reads
# that file in (`import_from`). Files are matched by content hash, so differing paths and ids do not matter.

def _measure_path(job: tuple[int, str, str]):
    from . import clap

    file_id, path, digest = job
    try:
        windows = clap.load_windows(path)
        return file_id, digest, measure([w for _, w in windows]) if windows else None, bool(windows)
    except Exception:
        return file_id, digest, None, False


def measure_to(out_path: str, index_path: str, workers: int = 8, limit: int | None = None,
               progress: Callable[[dict], None] | None = None, reverse: bool = False) -> dict:
    """Measure the files listed in the index at `index_path` (opened read-only) and write the results to
    `out_path`. Resumable: files already in `out_path` are skipped."""
    from concurrent.futures import ProcessPoolExecutor

    src = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    out = sqlite3.connect(out_path)
    out.execute(f"CREATE TABLE IF NOT EXISTS measured (hash TEXT PRIMARY KEY, file_id INTEGER, ok INTEGER, "
                f"{', '.join(c + ' REAL' for c in COLUMNS)})")
    done = {r[0] for r in out.execute("SELECT hash FROM measured")}
    todo = [r for r in src.execute("SELECT id, path, hash FROM files WHERE missing = 0 AND dup_of IS NULL "
                                   "AND error IS NULL AND hash IS NOT NULL ORDER BY root_id, id") if r[2] not in done]
    src.close()
    if reverse:   # start from the far end, when the working Mac is measuring from the front at the same time
        todo.reverse()
    if limit:
        todo = todo[:limit]
    totals = {"todo": len(todo), "measured": 0, "failed": 0, "seconds": 0.0}
    t0, report = time.time(), progress or (lambda _: None)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (file_id, digest, m, ok) in enumerate(pool.map(_measure_path, todo, chunksize=8), 1):
            out.execute(f"INSERT OR REPLACE INTO measured VALUES (?,?,?{',?' * len(COLUMNS)})",
                        [digest, file_id, int(ok)] + [(m or {}).get(k) for k in COLUMNS])
            totals["measured" if ok else "failed"] += 1
            if n % 200 == 0 or n == len(todo):
                out.commit()
                totals["seconds"] = round(time.time() - t0, 1)
                report({"done": n, "total": len(todo), "seconds": totals["seconds"]})
    out.commit()
    out.close()
    return totals


def import_from(path: str) -> dict:
    """Read measurements made elsewhere into this index, for files that have none yet. Matched by content hash.
    Files the other Mac could not read are left to be measured here."""
    db.init()
    conn = db.connect()
    try:
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        rows = src.execute(f"SELECT hash, {', '.join(COLUMNS)} FROM measured WHERE ok = 1").fetchall()
        src.close()
        by_hash = {r[0]: r[1:] for r in rows}
        want = conn.execute("""SELECT f.id, f.hash FROM files f WHERE f.missing = 0 AND f.hash IS NOT NULL
                               AND NOT EXISTS (SELECT 1 FROM features x WHERE x.file_id = f.id)""").fetchall()
        hits = [(r["id"], by_hash[r["hash"]]) for r in want if r["hash"] in by_hash]

        def save():
            conn.executemany(f"INSERT OR REPLACE INTO features (file_id, {', '.join(COLUMNS)}) "
                             f"VALUES (?{',?' * len(COLUMNS)})", [(i, *vals) for i, vals in hits])
        db.write(conn, save)
        return {"in_file": len(rows), "imported": len(hits), "still_unmeasured": len(want) - len(hits)}
    finally:
        conn.close()
