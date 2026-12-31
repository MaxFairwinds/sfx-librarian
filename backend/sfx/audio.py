"""Preview stream, waveform peaks, and file/region export for drags into Logic."""
from __future__ import annotations

import os
import re
import sqlite3
import struct
import time
from typing import Iterator

import numpy as np
import soundfile as sf

from . import config

PREVIEW_CHANNELS = 2
_BLOCK = 16384


# --- preview ---------------------------------------------------------------
# The UI plays a "virtual" 16-bit WAV: same sample rate and length as the
# original, generated on the fly. Because its layout is fixed, any byte range
# the player asks for maps straight to a frame offset in the source file, so
# seeking is instant for every format and bit depth, with nothing written to disk.

def _wav_header(frames: int, sr: int, ch: int) -> bytes:
    data = frames * ch * 2
    return (b"RIFF" + struct.pack("<I", min(36 + data, 0xFFFFFFFF)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, ch, sr, sr * ch * 2, ch * 2, 16) +
            b"data" + struct.pack("<I", min(data, 0xFFFFFFFF)))


def preview_layout(path: str) -> tuple[int, int, int, int]:
    """(frames, sample_rate, channels, total_bytes) of the virtual preview WAV."""
    info = sf.info(path)
    ch = min(info.channels, PREVIEW_CHANNELS)
    return info.frames, info.samplerate, ch, 44 + info.frames * ch * 2


def preview_bytes(path: str, start: int, end: int) -> Iterator[bytes]:
    """Yield bytes [start, end] (inclusive) of the virtual preview WAV."""
    frames, sr, ch, _total = preview_layout(path)
    pos = start
    if pos < 44:
        head = _wav_header(frames, sr, ch)[pos:min(44, end + 1)]
        yield head
        pos += len(head)
    if pos > end:
        return
    align = ch * 2
    data_off = pos - 44
    frame = data_off // align
    skip = data_off - frame * align
    remaining = end - pos + 1
    with sf.SoundFile(path) as f:
        f.seek(min(frame, frames))
        while remaining > 0:
            block = f.read(_BLOCK, dtype="float32", always_2d=True)
            if not len(block):
                break
            pcm = (np.clip(block[:, :ch], -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            if skip:
                pcm, skip = pcm[skip:], 0
            pcm = pcm[:remaining]
            remaining -= len(pcm)
            yield pcm
    if remaining > 0:  # source shorter than its header claimed: pad so Content-Length holds
        yield b"\x00" * remaining


def parse_range(header: str | None, total: int) -> tuple[int, int] | None:
    m = re.match(r"bytes=(\d*)-(\d*)$", (header or "").strip())
    if not m or (not m.group(1) and not m.group(2)):
        return None
    if not m.group(1):
        n = int(m.group(2))
        return max(0, total - n), total - 1
    start = int(m.group(1))
    end = min(int(m.group(2)), total - 1) if m.group(2) else total - 1
    return (start, end) if start <= end < total else None


# --- waveform peaks ---------------------------------------------------------

class Superseded(Exception):
    """The waveform being worked out is no longer the one wanted."""


def compute_peaks(path: str, n: int = 2000, stale=None) -> np.ndarray:
    """Peak (max abs, all channels) in n buckets, as uint8. A long file takes seconds to read through, more on
    a busy disk: `stale`, asked between blocks, says when nobody is waiting for it any more."""
    with sf.SoundFile(path) as f:
        frames = f.frames
        if frames <= 0:
            return np.zeros(1, dtype=np.uint8)
        n = max(1, min(n, frames))
        peaks = np.zeros(n, dtype=np.float32)
        if frames <= 30_000_000:
            edges = (np.arange(n + 1, dtype=np.int64) * frames) // n  # first frame of each bucket
            pos = 0
            while pos < frames:
                if stale and stale():
                    raise Superseded
                block = f.read(1 << 18, dtype="float32", always_2d=True)
                if not len(block):
                    break
                mono = np.abs(block).max(axis=1)
                b0 = int(np.searchsorted(edges, pos, "right")) - 1
                b1 = min(n - 1, int(np.searchsorted(edges, pos + len(mono) - 1, "right")) - 1)
                starts = np.maximum(edges[b0:b1 + 1] - pos, 0)
                np.maximum(peaks[b0:b1 + 1], np.maximum.reduceat(mono, starts), out=peaks[b0:b1 + 1])
                pos += len(mono)
        else:  # very long file: sample a window per bucket instead of decoding everything
            win = 8192
            for i in range(n):
                if stale and i % 16 == 0 and stale():
                    raise Superseded
                f.seek(int(i * frames / n))
                block = f.read(win, dtype="float32", always_2d=True)
                if len(block):
                    peaks[i] = np.abs(block).max()
    return (np.clip(peaks, 0, 1) * 255).astype(np.uint8)


def get_peaks(conn: sqlite3.Connection, file_id: int, path: str, n: int = 2000, stale=None) -> list[float]:
    row = conn.execute("SELECT data FROM peaks WHERE file_id = ? AND n = ?", (file_id, n)).fetchone()
    if row:
        data = np.frombuffer(row["data"], dtype=np.uint8)
    else:
        data = compute_peaks(path, n, stale)
        conn.execute("INSERT OR REPLACE INTO peaks (file_id, n, data) VALUES (?,?,?)", (file_id, n, data.tobytes()))
        conn.commit()
    return [round(float(v) / 255, 3) for v in data]


# --- every waveform ahead of time ---------------------------------------------
# A waveform is otherwise worked out when a sound is first opened, which reads the whole file: seconds for a
# long one, more on a slow disk. Working them all out is a read of the entire library, hours of it, so it can
# be done on another Mac that has the sounds: `waveforms_worklist` lists the files here, `waveforms_to` works
# through that list there and writes a small file, `waveforms_read` takes it in here. Matched by content hash.
PEAKS_N = 2000   # what the window asks for


def _need_peaks(conn: sqlite3.Connection) -> list:
    """One readable file per distinct content that has no waveform yet."""
    return conn.execute(
        """SELECT min(f.id) AS id, f.path, f.hash, f.root_id FROM files f
           WHERE f.missing = 0 AND f.error IS NULL AND f.hash IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM peaks p WHERE p.file_id = f.id AND p.n = ?)
           GROUP BY f.hash ORDER BY f.root_id, f.path""", (PEAKS_N,)).fetchall()


def waveforms_worklist(out_path: str, parent: str | None) -> int:
    """Write the files that need a waveform to a small file. With `parent`, their paths are as on the other
    Mac: each library folder directly inside `parent`."""
    from . import db

    conn = db.connect()
    try:
        roots = {r["id"]: r["path"].rstrip("/") for r in conn.execute("SELECT id, path FROM roots")}
        out = sqlite3.connect(out_path)
        out.execute("DROP TABLE IF EXISTS files")
        out.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT, hash TEXT)")
        n = 0
        for r in _need_peaks(conn):
            path, root = r["path"], roots.get(r["root_id"])
            if parent and root and path.startswith(root):
                path = os.path.join(parent, os.path.basename(root)) + path[len(root):]
            out.execute("INSERT INTO files VALUES (?,?,?)", (r["id"], path, r["hash"]))
            n += 1
        out.commit()
        out.close()
        return n
    finally:
        conn.close()


def _peaks_job(job: tuple[str, str]):
    path, digest = job
    try:
        return digest, compute_peaks(path, PEAKS_N).tobytes()
    except Exception:
        return digest, None


def waveforms_to(out_path: str, list_path: str, workers: int = 4, limit: int | None = None, progress=None) -> dict:
    """Work out the waveform of every file in the list at `list_path` and write them to `out_path`.
    Resumable: what `out_path` already holds is skipped; a file that could not be read is tried again."""
    from concurrent.futures import ProcessPoolExecutor

    src = sqlite3.connect(f"file:{list_path}?mode=ro", uri=True)
    out = sqlite3.connect(out_path)
    out.execute("CREATE TABLE IF NOT EXISTS waveforms (hash TEXT PRIMARY KEY, n INTEGER, data BLOB)")
    done = {r[0] for r in out.execute("SELECT hash FROM waveforms WHERE data IS NOT NULL")}
    todo = [(p, h) for p, h in src.execute("SELECT path, hash FROM files ORDER BY id") if h not in done]
    src.close()
    if limit:
        todo = todo[:limit]
    totals = {"todo": len(todo), "drawn": 0, "failed": 0, "seconds": 0.0}
    t0, report = time.time(), progress or (lambda _: None)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (digest, data) in enumerate(pool.map(_peaks_job, todo, chunksize=4), 1):
            out.execute("INSERT OR REPLACE INTO waveforms VALUES (?,?,?)", (digest, PEAKS_N, data))
            totals["drawn" if data else "failed"] += 1
            if k % 100 == 0 or k == len(todo):
                out.commit()
                totals["seconds"] = round(time.time() - t0, 1)
                report({"done": k, "total": len(todo), "seconds": totals["seconds"], "failed": totals["failed"]})
    out.commit()
    out.close()
    return totals


def waveforms_read(path: str) -> dict:
    """Take waveforms worked out elsewhere into this index, for every file with the same content that has
    none yet."""
    from . import db

    conn = db.connect()
    try:
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        got = dict(src.execute("SELECT hash, data FROM waveforms WHERE data IS NOT NULL AND n = ?", (PEAKS_N,)))
        src.close()
        want = conn.execute(
            """SELECT f.id, f.hash FROM files f WHERE f.hash IS NOT NULL
               AND NOT EXISTS (SELECT 1 FROM peaks p WHERE p.file_id = f.id AND p.n = ?)""", (PEAKS_N,)).fetchall()
        hits = [(r["id"], PEAKS_N, got[r["hash"]]) for r in want if r["hash"] in got]
        for i in range(0, len(hits), 5000):   # in parts, so the app is not kept waiting to write
            part = hits[i:i + 5000]
            db.write(conn, lambda: conn.executemany("INSERT OR REPLACE INTO peaks (file_id, n, data) VALUES (?,?,?)", part))
        return {"in_file": len(got), "taken_in": len(hits), "still_without": len(want) - len(hits)}
    finally:
        conn.close()


def waveforms_here(limit: int | None = None, progress=None) -> dict:
    """Work out every missing waveform on this computer, one file at a time."""
    from . import db

    conn = db.connect()
    try:
        todo = _need_peaks(conn)[:limit]
        totals, t0 = {"todo": len(todo), "drawn": 0, "failed": 0}, time.time()
        for k, r in enumerate(todo, 1):
            try:
                get_peaks(conn, r["id"], r["path"], PEAKS_N)
                totals["drawn"] += 1
            except Exception:
                totals["failed"] += 1
            if progress and (k % 20 == 0 or k == len(todo)):
                progress({"done": k, "total": len(todo), "seconds": time.time() - t0, "failed": totals["failed"]})
        return totals
    finally:
        conn.close()


# --- exports for dragging ----------------------------------------------------

def _safe(name: str) -> str:
    return re.sub(r'[/\\:\x00]', "-", name).strip() or "sound"


def prune_cache(max_age_days: float = 7) -> None:
    cutoff = time.time() - max_age_days * 86400
    for base, _dirs, files in os.walk(config.CACHE):
        for fn in files:
            p = os.path.join(base, fn)
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
            except OSError:
                pass


def drag_icon() -> str:
    """Small PNG shown under the cursor during a drag (the native drag API needs an image file)."""
    import zlib

    out = config.CACHE / "drag-icon.png"
    if not out.exists():
        size = 48
        img = np.zeros((size, size, 4), dtype=np.uint8)
        heights = [6, 14, 22, 10, 18, 8, 20, 12, 4]
        for i, h in enumerate(heights):
            x = 4 + i * 5
            img[size // 2 - h:size // 2 + h, x:x + 3] = (240, 165, 58, 255)
        raw = b"".join(b"\x00" + img[y].tobytes() for y in range(size))

        def chunk(tag: bytes, body: bytes) -> bytes:
            return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) +
                        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return str(out)


def _write(path: str, data: np.ndarray, sr: int, subtype: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    sf.write(tmp, data, sr, subtype=subtype, format="WAV")
    os.replace(tmp, path)


def drag_path(file_id: int, path: str) -> str:
    """Path to hand to Logic for a whole-file drag. WAV and AIFF go as they are;
    other formats (FLAC etc.) are converted once to a WAV at the original sample rate."""
    ext = os.path.splitext(path)[1].lower()
    if ext in config.LOGIC_NATIVE_EXTS:
        return path
    stem = os.path.splitext(os.path.basename(path))[0]
    out = str(config.CACHE / "converted" / str(file_id) / f"{_safe(stem)}.wav")
    if not (os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(path)):
        info = sf.info(path)
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        _write(out, data, sr, "PCM_16" if info.subtype == "PCM_16" else "PCM_24")
    else:
        os.utime(out)
    return out


def export_region(file_id: int, path: str, start: float, end: float, sample_rate: int = 48000) -> str:
    """Write [start, end] seconds of a file as a 48 kHz / 24-bit WAV and return its path."""
    stem = os.path.splitext(os.path.basename(path))[0]
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        a = max(0, min(f.frames, int(round(start * sr))))
        b = max(a, min(f.frames, int(round(end * sr))))
        if b - a < 2:
            raise ValueError("empty region")
        out = str(config.CACHE / "regions" / str(file_id) /
                  f"{_safe(stem)} [{a / sr:.3f}-{b / sr:.3f}s].wav")
        if os.path.exists(out):
            os.utime(out)
            return out
        f.seek(a)
        data = f.read(b - a, dtype="float32", always_2d=True)
    if sr != sample_rate:
        import soxr

        data = soxr.resample(data, sr, sample_rate, quality="VHQ")
    _write(out, np.clip(data, -1.0, 1.0), sample_rate, "PCM_24")
    return out


MIX_MOST = 1200.0   # seconds


BED = 10.0   # seconds from which a layer counts as a bed, which goes on, and not as a hit, which happens


def mix(layers: list[dict], sample_rate: int = 48000) -> str:
    """Sounds played together ({"path", "db", "start", "end"}: the part of a file, or all of it) as one stereo WAV,
    as long as the longest. Shorter ones repeat if they are beds (BED seconds or more) and play once from the start
    if they are hits, the way they do when auditioned together (app/src/layers.ts)."""
    import hashlib

    key = hashlib.sha1(repr([BED] + [(x["path"], round(x["db"], 2), x.get("start"), x.get("end")) for x in layers]).encode()).hexdigest()[:10]
    out = str(config.CACHE / "mixes" / f"Layers {key}.wav")
    if os.path.exists(out):
        os.utime(out)
        return out
    parts = []
    for x in layers:
        with sf.SoundFile(x["path"]) as f:
            sr = f.samplerate
            a = max(0, min(f.frames, int(round((x.get("start") or 0.0) * sr))))
            b = f.frames if x.get("end") is None else max(a, min(f.frames, int(round(x["end"] * sr))))
            f.seek(a)
            data = f.read(min(b - a, int(MIX_MOST * sr)), dtype="float32", always_2d=True)
        if len(data) < 2:
            continue
        data = np.repeat(data, 2, axis=1) if data.shape[1] == 1 else data[:, :2]
        if sr != sample_rate:
            import soxr

            data = soxr.resample(data, sr, sample_rate, quality="VHQ")
        parts.append(data * 10 ** (x["db"] / 20))
    if not parts:
        raise ValueError("There is nothing to mix.")
    total = np.zeros((max(len(p) for p in parts), 2), dtype=np.float32)
    for p in parts:
        for at in range(0, len(total) if len(p) >= BED * sample_rate else 1, len(p)):
            n = min(len(p), len(total) - at)
            total[at:at + n] += p[:n]
    peak = float(np.abs(total).max())
    if peak > 0.99:   # several sounds at once can go over full scale: the whole mix comes down, its balance stays
        total *= 0.99 / peak
    _write(out, total, sample_rate, "PCM_24")
    return out


def readable(path: str) -> str:
    """A path libsndfile can read: the file itself, or a WAV copy of its sound made with ffmpeg (for video files
    and formats such as m4a). The copy lives in the cache and is reused."""
    try:
        sf.info(path)
        return path
    except Exception:
        pass
    import hashlib
    import subprocess

    from . import video

    st = os.stat(path)
    key = hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
    config.CACHE.mkdir(parents=True, exist_ok=True)
    out = str(config.CACHE / f"ref-{key}.wav")
    if not os.path.exists(out):
        r = subprocess.run([video.ffmpeg(), "-v", "error", "-y", "-i", path, "-vn", "-ac", "2", "-ar", "48000", out],
                           capture_output=True, text=True, errors="replace")
        if r.returncode != 0 or not os.path.exists(out):
            raise ValueError(r.stderr.strip()[:200] or "no sound in this file")
    return out
