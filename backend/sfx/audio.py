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
