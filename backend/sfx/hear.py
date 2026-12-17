"""What can be told about how a sound sounds without ears.

The assistant reads names and descriptions, and the sound-matching model compares whole files. Neither says which
of the forty takes in one recording is the dull thud and which is the sharp click. This module looks inside a
recording:

- `find_parts` splits it into its separate sounds (the takes in a file of many), or into equal stretches when
  it is one continuous recording;
- `figures` measures one part: level, attack, how fast it dies away, where its energy sits, how bright its
  first instant is next to the rest; `timbres` puts numbers to how deep, bright and hard it is, and `tail` to
  whether it stops dry or rings on in a room;
- `picture` draws the waveform, the level in dB and a spectrogram as a PNG, with the parts numbered, for a
  model that reads images but cannot take audio.

Rating the parts against a description is the sound-matching model's job (vectors.QueryModel.parts). Everything
here is plain signal processing with numpy: no model, nothing that leaves this computer.
"""
from __future__ import annotations

import math
import struct
import zlib

import numpy as np
import soundfile as sf

from . import timbre

STEP = 0.005            # seconds per step of the level curve the parts are found on
GAP = 0.15              # sounds closer together than this are one part (a bounce, a flam)
MAX_SECONDS = 1800.0    # a longer recording is looked at up to here
MAX_PARTS = 48          # as many parts as are measured and rated in one go
WINDOW = 10.0           # length of a part of a continuous recording: what the matching model hears at once
BANDS = (120.0, 500.0, 2000.0, 6000.0)   # edges of the five bands the energy is split over, in Hz
AFTER = 4.0             # seconds past the end of a sound that its tail is followed, when nothing else starts first


# ---------------------------------------------------------------- reading

def _span(f: sf.SoundFile, start: float | None, end: float | None) -> tuple[int, int]:
    sr = f.samplerate
    a = max(0, min(f.frames, int(round((start or 0.0) * sr))))
    b = f.frames if end is None else max(a, min(f.frames, int(round(end * sr))))
    return a, min(b, a + int(MAX_SECONDS * sr))


def level_curve(path: str, start: float | None = None, end: float | None = None) -> tuple[np.ndarray, int, int, int]:
    """Mean power per STEP over [start, end] of a file, all channels together: (power, sample rate, first frame,
    one past the last frame)."""
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        a, b = _span(f, start, end)
        hop = max(1, int(round(STEP * sr)))
        f.seek(a)
        out, left = [], b - a
        while left > 0:
            x = f.read(min(hop * 4096, left), dtype="float32", always_2d=True)
            if not len(x):
                break
            left -= len(x)
            n = len(x) // hop
            if n:
                out.append((x[:n * hop].astype(np.float64) ** 2).reshape(n, hop, -1).mean(axis=(1, 2)))
            elif not out:   # the whole stretch is shorter than one step
                out.append(np.array([float((x.astype(np.float64) ** 2).mean())]))
    return (np.concatenate(out) if out else np.zeros(0)), sr, a, b


def _db(power) -> np.ndarray:
    return 10.0 * np.log10(np.asarray(power, dtype=np.float64) + 1e-12)


# ---------------------------------------------------------------- the separate sounds in a recording

def find_parts(path: str, start: float | None = None, end: float | None = None, limit: int = MAX_PARTS) -> dict:
    """The separate sounds in [start, end] of a file.

    A recording whose sounds stand out from what lies between them gives one part per sound ("kind":
    "separate"); one that carries on without such peaks gives equal stretches of WINDOW seconds ("stretches"),
    or a single part when it is short ("whole"). {"kind", "start", "end", "found", "parts": [{"n", "start",
    "end", "peak", "until"}]}: times in seconds from the start of the file, `peak` in dB, `n` the sound's number
    counting from the start of the stretch, `found` the number of sounds before `limit` kept the loudest. `until`
    is where the next sound starts (the end of the stretch after the last one): up to there the recording holds
    nothing but this sound's tail and the background. Stretches of a continuous recording have none.
    """
    power, sr, a, b = level_curve(path, start, end)
    t0, length = a / sr, (b - a) / sr
    out = {"kind": "silent", "start": t0, "end": t0 + length, "found": 0, "parts": []}
    if not len(power):
        return out
    step = max(1, int(round(STEP * sr))) / sr
    db = _db(np.convolve(power, np.ones(3) / 3, mode="same") if len(power) >= 3 else power)
    peak = float(db.max())
    if peak < -70:
        return out
    floor = max(float(np.percentile(db, 10)), peak - 90)
    spans = _peaks(db, floor, peak, step)
    inside = sum(float(power[s:e].sum()) for s, e, _top in spans)
    covered = sum(e - s for s, e, _top in spans) * step
    # Separate sounds hold nearly all of the energy between them. A steady recording with a few bumps does not,
    # and neither does one sound that fills the file.
    if spans and inside >= 0.7 * float(power.sum()) and not (len(spans) == 1 and covered >= 0.9 * length):
        out["kind"], out["found"] = "separate", len(spans)
        # Numbered in the order they come, before the loudest are kept: a sound keeps its number whatever the limit.
        numbered = [(n, *span) for n, span in enumerate(spans, 1)]
        if len(numbered) > limit:
            numbered = sorted(sorted(numbered, key=lambda x: -x[3])[:limit])
        for n, s, e, top in numbered:
            nxt = spans[n][0] * step if n < len(spans) else length
            out["parts"].append({"n": n, "start": t0 + s * step, "end": t0 + min(e * step, length), "peak": round(top, 1),
                                 "until": t0 + min(nxt, length)})
    elif length <= WINDOW + 2:
        out["kind"], out["found"] = "whole", 1
        out["parts"].append({"start": t0, "end": t0 + length, "peak": round(peak, 1), "until": t0 + length})
    else:
        n = int(math.ceil(length / WINDOW))
        starts = [min(i * WINDOW, length - WINDOW) for i in range(n)]
        out["kind"], out["found"] = "stretches", n
        if n > limit:
            starts = [i * (length - WINDOW) / (limit - 1) for i in range(limit)]
        for s in starts:
            i, j = int(s / step), min(len(db), int((s + WINDOW) / step))
            out["parts"].append({"start": t0 + s, "end": t0 + s + WINDOW, "peak": round(float(db[i:j].max()), 1)})
    for n, p in enumerate(out["parts"], 1):
        p.setdefault("n", n)
    return out


def _peaks(db: np.ndarray, floor: float, peak: float, step: float) -> list[tuple[int, int, float]]:
    """Sounds as peaks of the level curve: [(first step, one past the last, level at the top)].

    A peak counts when it is within 40 dB of the loudest and well clear of the background. Neighbouring peaks
    are one sound when they are closer than GAP or the level between them does not dip 12 dB under the lower
    of the two (a bounce, a rattle, a flam). A sound reaches out from its peaks until it is 35 dB down or has
    sunk into what lies between it and the next sound, whichever comes first.
    """
    n, reach = len(db), max(1, int(round(0.075 / step)))
    need = max(floor + 12, peak - 40)
    tops = [i for i in np.flatnonzero(db >= need)
            if db[i] == db[max(0, i - reach):i + reach + 1].max() and (i == 0 or db[i - 1] < db[i])]
    groups = [[i, i, float(db[i])] for i in tops]           # first peak, last peak, level at the top
    merged = True
    while merged and len(groups) > 1:
        merged, kept = False, [groups[0]]
        for g in groups[1:]:
            last = kept[-1]
            dip = float(db[last[1]:g[0] + 1].min())
            if (g[0] - last[1]) * step < GAP or dip > min(last[2], g[2]) - 12:
                kept[-1] = [last[0], g[1], max(last[2], g[2])]
                merged = True
            else:
                kept.append(g)
        groups = kept
    spans = []
    for k, (first, last, top) in enumerate(groups):
        lo = groups[k - 1][1] if k else 0                    # the stretch between this sound and its neighbours
        hi = groups[k + 1][0] if k + 1 < len(groups) else n - 1
        left, right = db[lo:first + 1], db[last:hi + 1]
        under = np.flatnonzero(left < max(top - 35, float(left.min()) + 3))
        s = lo + int(under[-1]) + 1 if len(under) else lo
        under = np.flatnonzero(right < max(top - 35, float(right.min()) + 3))
        e = last + int(under[0]) if len(under) else hi + 1
        s = max(s - 2, lo + int(left.argmin()) if k else 0)                          # 10 ms of lead-in and 30 ms
        e = min(e + 6, last + int(right.argmin()) + 1 if k + 1 < len(groups) else n)  # of tail, never past the dip
        if e - s >= 2:
            spans.append((s, e, top))
    return spans


# ---------------------------------------------------------------- figures for one part

def _frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    """Frames of `size` samples every `hop`, the k-th centred on sample k * hop (the ends are padded with silence)."""
    x = np.concatenate([np.zeros(size // 2, x.dtype), x, np.zeros(size, x.dtype)])
    n = 1 + (len(x) - size - size // 2) // hop
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop][:max(1, n)]


def figures(x: np.ndarray, sr: int) -> dict | None:
    """Plain measurements of one sound, given as frames x channels. None for silence.

    peak, level: dB. attack: ms from 10% to 90% of the peak. lead: ms it is already within 30 dB of its peak
    before it gets there (a clean hit: a few ms; a swing through the air before the landing: 50 and up). falls20,
    falls40: ms from the loudest moment until the level is 20 and 40 dB down (None when it never gets there inside
    the part). hits: how many separate peaks it has. bands: share of the energy below 120 Hz, 120-500, 500-2k, 2k-6k and above 6 kHz. centre: the
    balance point of the spectrum in Hz; onset: the same for the first instant alone; body: for what follows it.
    `measure` adds depth, brightness and hardness (`timbres`) and, for a single hit, ring, followed and tail (`tail`).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    mag = np.abs(x).max(axis=1)
    peak = float(mag.max()) if len(mag) else 0.0
    if peak < 1e-5:
        return None
    ms = max(1, sr // 1000)
    env = mag[:len(mag) // ms * ms].reshape(-1, ms).max(axis=1) if len(mag) >= ms else mag[:1]
    first = int(np.flatnonzero(env >= 0.1 * peak)[0])
    hit = np.flatnonzero(env[first:] >= 0.9 * peak)
    attack = float(hit[0]) if len(hit) else None

    # How it dies away, on an envelope that holds each peak for 20 ms: a low thump swings through zero many
    # times while it is still loud, and that must not read as silence.
    held = np.lib.stride_tricks.sliding_window_view(np.concatenate([env, np.zeros(19, env.dtype)]), 20).max(axis=1)
    top = int(env.argmax())

    def falls(by: float) -> float | None:
        under = np.flatnonzero(held[top:] < peak * 10 ** (-by / 20))
        return float(under[0]) if len(under) else None

    # What leads into it, on the same kind of envelope held the other way: the last moment before the loudest one
    # at which it was still more than 30 dB under it. The attack alone misses a swell that stays under a tenth of
    # the peak.
    was = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(19, env.dtype), env]), 20).max(axis=1)
    low = np.flatnonzero(was[:top + 1] < peak * 10 ** (-30 / 20))
    lead = float(top - low[-1]) if len(low) else float(top)

    two = max(1, sr // 500)                                             # level in 2 ms steps
    n = len(x) // two
    lvl = _db((x[:n * two].astype(np.float64) ** 2).reshape(n, two, -1).mean(axis=(1, 2))) if n else _db([peak ** 2])
    loud = lvl >= lvl.max() - 30
    level = float(10 * np.log10(np.mean(10 ** (lvl[loud] / 10))))
    # Separate hits: peaks within 12 dB of the loudest, at least 50 ms apart, with a dip of 6 dB between them.
    soft = np.lib.stride_tricks.sliding_window_view(np.pad(env, 5), 11).max(axis=1)[:len(env)]
    hits, last = 0, None
    for i in np.flatnonzero((soft >= peak * 10 ** (-12 / 20)) & (env >= soft)):
        if last is None:
            hits, last = 1, i
        elif i - last >= 50 and soft[last:i + 1].min() <= min(soft[last], soft[i]) * 10 ** (-6 / 20):
            hits, last = hits + 1, i
        elif soft[i] > soft[last]:
            last = i

    size = 1 << max(8, int(round(math.log2(sr * 0.0213))))              # about 21 ms: 1024 samples at 48 kHz
    hop = size // 4
    win = np.hanning(size)
    spec = sum(np.abs(np.fft.rfft(_frames(x[:, c], size, hop) * win, axis=1)) ** 2 for c in range(x.shape[1]))
    freqs = np.fft.rfftfreq(size, 1 / sr)
    heard = (freqs >= 20) & (freqs <= 20000)

    def centre(p: np.ndarray) -> float | None:
        p = p[heard]
        return float((freqs[heard] * p).sum() / p.sum()) if p.sum() > 0 else None

    whole = spec.sum(axis=0)
    edges = (20.0, *BANDS, 1e9)
    total = float(whole[heard].sum()) or 1.0
    bands = [round(float(whole[(freqs >= lo) & (freqs < hi) & heard].sum()) / total, 3) for lo, hi in zip(edges, edges[1:])]
    k = min(len(spec) - 1, int(round((first * ms + 0.004 * sr) / hop)))   # the frame that sits on the first instant
    rest = spec[k + int(math.ceil(0.025 * sr / hop)):]
    return {"peak": round(20 * math.log10(peak), 1), "level": round(level, 1), "attack": attack, "lead": lead,
            "falls20": falls(20), "falls40": falls(40), "hits": max(1, hits), "bands": bands,
            "centre": centre(whole), "onset": centre(spec[k]),
            "body": centre(rest.sum(axis=0)) if len(rest) else None}


DRY, RINGS = 0.3, 0.6      # a tail that would fall 60 dB in under DRY seconds is dry; in RINGS or more, it rings on
DEEP = 40.0                # dB a decay must have been followed before a fast one is called dry


def tail(x: np.ndarray, sr: int, floor: float = -120.0) -> dict:
    """How a sound dies away after its loudest moment: `x` is frames x channels and runs on past the sound as far
    as there is before the next one; `floor` is a level in dB the background is known not to be under.

    The energy still to come is added up backwards from the end (as room acoustics does for an impulse
    response), which gives a smooth decay curve even for a short thump. ring: seconds the later part of that
    decay would take to fall 60 dB: a reverberation time when it is a room that is ringing, the object's own ring
    otherwise (a car door, a bell); the two cannot be told apart from the curve. followed: dB of decay that could
    be followed before the background or the next sound took over. tail: "dry", "short" or "rings" from `ring`,
    None when too little could be followed to say (a decay that starts fast is only called dry when it could be
    followed DEEP dB down: a room's tail shows late).

    Checked on impacts named reverberant or echoing against ones named dry, close up or Foley (138 and 158
    hits): "rings" for 54 in 100 of the first and 28 of the second (mostly car doors), "dry" for none of the
    first and 20 of the second, nothing said for 29 and 12. A lead, not a verdict.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    ms = max(1, sr // 1000)
    n = len(x) // ms
    out = {"ring": None, "followed": 0.0, "tail": None}
    if n < 20:
        return out
    e = (x[:n * ms] ** 2).reshape(n, ms, -1).mean(axis=(1, 2))
    smooth = np.convolve(e, np.ones(5) / 5, mode="same")
    top = int(smooth.argmax())
    e = e[top:]
    if len(e) < 20 or smooth[top] <= 0:
        return out
    slow = np.convolve(e, np.ones(30) / 30, mode="same")
    # The background, from the recording itself: what the end of the stretch has sunk to, then (three rounds) the
    # mean of everything after the point where the sound comes within 5 dB of that. Never under the given floor.
    last = max(30, len(e) // 10)
    noise = max(10 ** (floor / 10), float(e[-last:].mean()))
    for _ in range(3):
        near = np.flatnonzero(slow <= 3.2 * noise)
        if not len(near) or len(e) - near[0] < 30:
            break
        noise = max(10 ** (floor / 10), float(e[near[0]:].mean()))
    # Stop where the sound has sunk to within 3 dB of the background, or starts to rise again for good (the next
    # sound's lead-in): what follows is not this sound's tail.
    sunk = np.flatnonzero(slow <= 2 * noise)
    end = int(sunk[0]) if len(sunk) else len(e)
    low = int(slow[:end].argmin()) if end else 0
    if low < end - 60 and slow[low:end].max() > 4 * slow[low]:
        end = low + 1
    if end < 20:
        return out
    left = np.cumsum(np.maximum(e[:end] - noise, 0.0)[::-1])[::-1]
    if left[0] <= 0:
        return out
    curve = 10 * np.log10(np.maximum(left / left[0], 1e-12))
    # The curve bends down towards its own end whatever the sound did, so the last 8 dB are not used.
    followed = float(min(-curve[-1], 10 * np.log10(smooth[top] / max(float(slow[:end].min()), noise, 1e-15))))
    out["followed"] = round(max(0.0, followed), 1)
    deep = min(followed - 8.0, 35.0)
    if deep < 10.0:
        return out
    upper = 15.0 if deep >= 25.0 else 5.0
    span = np.flatnonzero((curve <= -upper) & (curve >= -deep))
    if len(span) < 8:
        return out
    t = span / 1000.0
    slope = np.polyfit(t, curve[span], 1)[0]
    if slope >= -1.0:                       # under 1 dB a second is not a decay
        return out
    ring = float(-60.0 / slope)
    out["ring"] = round(ring, 3)
    out["tail"] = "rings" if ring >= RINGS else "short" if ring >= DRY else "dry" if followed >= DEEP else None
    return out


def timbres(x: np.ndarray, sr: int, single: bool = True) -> dict:
    """How deep, bright and hard a sound is (frames x channels), on the 0 to 100 scales of the timbral models
    (timbre.py): {"depth", "brightness", "hardness"}, each None when it cannot be said. Hardness is about how a
    sound starts, so only a `single` hit gets one."""
    x = np.asarray(x, dtype=np.float32)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if sr != timbre.RATE and len(mono):
        import soxr
        mono = soxr.resample(mono, sr, timbre.RATE, quality="HQ")
    out = {"depth": timbre.depth(mono), "brightness": timbre.brightness(mono),
           "hardness": timbre.hardness(mono) if single else None}
    return {k: None if v is None or not math.isfinite(v) else round(v, 1) for k, v in out.items()}


def measure(path: str, parts: list[dict]) -> list[dict]:
    """The parts with their figures added (`find_parts` gives the parts): `figures`, `timbres`, and for a single
    hit that `find_parts` gave an `until`, `tail`. A silent part gets none."""
    out = []
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        for p in parts:
            a = max(0, min(f.frames, int(round(p["start"] * sr))))
            b = max(a, min(f.frames, int(round(p["end"] * sr))))
            b = min(b, a + int(30 * sr))                                      # the first 30 s of a long part
            on = max(b, min(f.frames, int(round(min(p.get("until", p["end"]), p["end"] + AFTER) * sr))))
            f.seek(a)
            x = f.read(on - a, dtype="float32", always_2d=True)
            got = figures(x[:b - a], sr)
            if got:
                single = got["hits"] == 1
                got.update(timbres(x[:b - a], sr, single and b - a <= 5 * sr))     # hardness is about one short sound
                if single and "until" in p:
                    got.update(tail(x, sr))
            out.append({**p, **(got or {})})
    return out


def _hz(v: float | None) -> str:
    if v is None:
        return "?"
    return f"{v / 1000:.1f} kHz" if v >= 1000 else f"{v:.0f} Hz"


def clock(seconds: float) -> str:
    m, s = divmod(max(0.0, float(seconds)), 60)
    return f"{int(m)}:{s:05.2f}"


def in_words(p: dict) -> str:
    """One part's figures as a line of text."""
    bits = [f"{clock(p['start'])}-{clock(p['end'])} ({p['end'] - p['start']:.2f} s)"]
    if "level" not in p:
        return bits[0] + " | silent"
    bits.append(f"peak {p['peak']:.0f} dB")
    f20, f40 = p["falls20"], p["falls40"]
    if p["hits"] > 1:
        bits.append(f"{p['hits']} hits")           # rise and fall times mean little across several hits
    else:
        if p["attack"] is not None:
            bits.append(f"attack {p['attack']:.0f} ms")
        bits.append(f"lead-in {p['lead']:.0f} ms")
        bits.append("dies away: " + (f"20 dB down in {f20:.0f} ms" if f20 is not None else "less than 20 dB down by its end")
                    + (f", 40 dB in {f40:.0f} ms" if f40 is not None else ""))
    names = ("below 120 Hz", "120-500 Hz", "500 Hz-2 kHz", "2-6 kHz", "above 6 kHz")
    shares = sorted(zip(p["bands"], names), reverse=True)
    bits.append("energy: " + ", ".join(f"{s * 100:.0f}% {n}" for s, n in shares if s >= 0.05))
    bits.append(f"first instant centred at {_hz(p['onset'])}" + (f", the rest at {_hz(p['body'])}" if p["body"] else ""))
    scales = [f"{k} {p[k]:.0f}" for k in ("depth", "brightness", "hardness") if p.get(k) is not None]
    if scales:
        bits.append(", ".join(scales) + " (of 100)")
    if "followed" in p:
        ring = p["ring"]
        rate = "" if ring is None else f" (would fall 60 dB in {ring:.1f} s)" if ring >= 1 else f" (would fall 60 dB in {ring:.2f} s)"
        bits.append("tail: " + ({"dry": "dry", "short": "short", "rings": "rings on"}[p["tail"]] + rate if p["tail"] else
                                f"cannot be told (the background or the next sound takes over {p['followed']:.0f} dB down)"))
    return " | ".join(bits)


# ---------------------------------------------------------------- a picture of a sound

# 5 x 7 letters, one row per number (bit 4 is the left column).
_FONT = {
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14), "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (31, 2, 4, 2, 1, 17, 14), "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8), "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12), ".": (0, 0, 0, 0, 0, 12, 12), "-": (0, 0, 0, 31, 0, 0, 0),
    ":": (0, 12, 12, 0, 12, 12, 0), " ": (0, 0, 0, 0, 0, 0, 0), "k": (16, 16, 18, 20, 24, 20, 18),
    "H": (17, 17, 17, 31, 17, 17, 17), "z": (0, 0, 31, 2, 4, 8, 31), "s": (0, 0, 14, 16, 14, 1, 30),
    "d": (1, 1, 13, 19, 17, 17, 15), "B": (30, 17, 17, 30, 17, 17, 30), "m": (0, 0, 26, 21, 21, 17, 17),
}
_SCALE = 2
_CHAR = 6 * _SCALE          # width of a letter with its gap
# Palette: 0-199 the spectrogram's colours from quiet to loud, then the fixed colours.
_BACK, _PANEL, _INK, _DIM, _WAVE, _LEVEL, _MARK = 200, 201, 202, 203, 204, 205, 206
_ANCHORS = ((0, 0, 4), (28, 16, 68), (79, 18, 123), (129, 37, 129), (181, 54, 122), (229, 80, 100),
            (251, 135, 97), (254, 194, 135), (252, 253, 191))   # dark violet to pale yellow ("magma")
_FIXED = ((24, 24, 28), (0, 0, 0), (226, 226, 226), (120, 120, 128), (120, 205, 255), (255, 208, 96), (96, 255, 150))
RANGE_DB = 70.0             # from the loudest point of the spectrogram down to black


def _palette() -> bytes:
    at = np.linspace(0, len(_ANCHORS) - 1, 200)
    lo = np.floor(at).astype(int).clip(0, len(_ANCHORS) - 2)
    a, b = np.array(_ANCHORS, dtype=np.float64)[lo], np.array(_ANCHORS, dtype=np.float64)[lo + 1]
    ramp = np.round(a + (b - a) * (at - lo)[:, None]).astype(np.uint8)
    return ramp.tobytes() + np.array(_FIXED, dtype=np.uint8).tobytes()


def _text(img: np.ndarray, x: int, y: int, text: str, colour: int = _INK, align: str = "left") -> None:
    width = len(text) * _CHAR - _SCALE
    x = x - width if align == "right" else x - width // 2 if align == "centre" else x
    for ch in text:
        for row, bits in enumerate(_FONT.get(ch, _FONT[" "])):
            for col in range(5):
                if bits >> (4 - col) & 1:
                    yy, xx = y + row * _SCALE, x + col * _SCALE
                    if 0 <= yy and yy + _SCALE <= img.shape[0] and 0 <= xx and xx + _SCALE <= img.shape[1]:
                        img[yy:yy + _SCALE, xx:xx + _SCALE] = colour
        x += _CHAR


def _png(img: np.ndarray) -> bytes:
    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    h, w = img.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img], axis=1).tobytes()   # each row starts with "no filter"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0)) +
            chunk(b"PLTE", _palette()) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _tick_step(length: float, most: int = 10) -> float:
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600):
        if length / step <= most:
            return step
    return 900.0


def _fill(cols: np.ndarray, seen: np.ndarray) -> None:
    """Give the columns nothing fell into the content of the nearest one before (a clip shorter than the picture
    is wide has fewer samples than columns)."""
    idx = np.where(seen, np.arange(len(seen)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(seen)) if seen.any() else 0
    idx[:first] = first
    cols[:] = cols[idx]


def _wave_cols(f: sf.SoundFile, a: int, total: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and the highest sample (channels averaged) falling in each of `w` columns."""
    lo, hi, seen = np.zeros(w), np.zeros(w), np.zeros(w, dtype=bool)
    f.seek(a)
    done = 0
    while done < total:
        x = f.read(min(1 << 19, total - done), dtype="float32", always_2d=True)
        if not len(x):
            break
        mono = x.mean(axis=1)
        col = np.minimum(w - 1, (done + np.arange(len(mono))) * w // total)
        cuts = np.concatenate([[0], np.flatnonzero(np.diff(col)) + 1])
        at = col[cuts]
        low, high = np.minimum.reduceat(mono, cuts), np.maximum.reduceat(mono, cuts)
        lo[at] = np.where(seen[at], np.minimum(lo[at], low), low)
        hi[at] = np.where(seen[at], np.maximum(hi[at], high), high)
        seen[at] = True
        done += len(x)
    for arr in (lo, hi):
        _fill(arr, seen)
    return lo, hi


def _pieces(f: sf.SoundFile, a: int, total: int, rate: int | None = None):
    """The stretch as consecutive blocks of frames x channels: at the file's own rate or, with `rate`, brought
    down to that rate first (a band that ends at 700 Hz does not need 48,000 samples a second)."""
    sr, ch = f.samplerate, f.channels
    stream = None
    if rate and rate != sr:
        import soxr
        stream = soxr.ResampleStream(sr, rate, ch, dtype="float32", quality="HQ")
    f.seek(a)
    done = 0
    while done < total:
        x = f.read(min(1 << 18, total - done), dtype="float32", always_2d=True)
        if not len(x):
            break   # the file ended early
        done += len(x)
        if stream is None:
            yield x
        else:
            y = stream.resample_chunk(x, last=done >= total)
            if len(y):
                yield y
    if stream is not None and done < total:
        y = stream.resample_chunk(np.zeros((0, ch), dtype=np.float32), last=True)
        if len(y):
            yield y


def _band_cols(pieces, sr: int, ch: int, total: int, w: int, size: int, edges: np.ndarray, pad: int = 2) -> np.ndarray:
    """Power per Hz in the frequency rows bounded by `edges`, for each of `w` columns of a stretch of `total`
    samples at `sr` that arrives as `pieces`, from frames of `size` samples: columns x rows. A column shows
    the loudest of the frames that fall in it, so a click is not lost between frames or averaged away in a
    long file."""
    nfft = size * pad                                 # padded, so rows narrower than a bin come out smooth
    hop = max(1, min(size // 2, total // w))
    win = np.hanning(size)
    norm = sr * float((win ** 2).sum())
    x = np.clip(edges / (sr / nfft) + 0.5, 0, nfft // 2 + 1)   # row edges in bins (bin k spans k - 0.5 to k + 0.5)
    i_lo, i_hi = np.floor(x[:-1]).astype(int), np.floor(x[1:]).astype(int)
    top = min(nfft // 2 + 1, int(i_hi.max()) + 2)     # bins above the highest row are not worked out
    i_lo, i_hi = np.minimum(i_lo, top - 1), np.minimum(i_hi, top - 1)
    f_lo, f_hi = x[:-1] - i_lo, x[1:] - i_hi
    span = np.maximum(x[1:] - x[:-1], 1e-9)
    mid = np.clip((x[:-1] + x[1:]) / 2 - 0.5, 0, nfft // 2)
    k0 = np.clip(np.floor(mid).astype(int), 0, max(0, top - 2))
    frac = np.clip(mid - k0, 0, 1)
    narrow = span < 1.0
    out = np.zeros((w, len(edges) - 1))
    got = np.zeros(w, dtype=bool)
    frame0, last = 0, (total + hop - 1) // hop

    win32 = win.astype(np.float32)

    def take(buf: np.ndarray, n: int) -> None:
        power = np.zeros((n, top))
        for c in range(ch):
            fr = np.lib.stride_tricks.sliding_window_view(buf[:, c], size)[::hop][:n]
            spec = np.fft.rfft(fr * win32, nfft, axis=1)[:, :top]
            power += spec.real ** 2 + spec.imag ** 2
        # The frames that fall in one column are reduced to their loudest, bin by bin, before the rows are
        # worked out: in a long recording hundreds of frames share a column.
        col = np.minimum(w - 1, (frame0 + np.arange(n)) * hop * w // max(total, 1))
        cuts = np.concatenate([[0], np.flatnonzero(np.diff(col)) + 1])
        at = col[cuts]
        power = np.maximum.reduceat(power, cuts, axis=0) / (ch * norm)
        cs = np.concatenate([np.zeros((len(at), 1)), np.cumsum(power, axis=1)], axis=1)
        padded = np.concatenate([power, power[:, -1:]], axis=1)
        mean = ((cs[:, i_hi] + f_hi * padded[:, i_hi]) - (cs[:, i_lo] + f_lo * padded[:, i_lo])) / span
        rows = np.where(narrow, (1 - frac) * power[:, k0] + frac * power[:, np.minimum(k0 + 1, top - 1)], mean)
        out[at] = np.maximum(out[at], rows)
        got[at] = True

    # Frame k is centred on sample k * hop of the stretch, so the signal gets half a frame of silence in front.
    # `carry` keeps the samples the next frames still need.
    carry = np.zeros((size // 2, ch), dtype=np.float32)
    done = 0
    for piece in pieces:
        piece = piece[:total - done]
        done += len(piece)
        buf = np.concatenate([carry, piece])
        n = min((len(buf) - size) // hop + 1 if len(buf) >= size else 0, last + 1 - frame0)
        if n > 0:
            take(buf, n)
            frame0 += n
        carry = buf[max(n, 0) * hop:]
        if done >= total:
            break
    # The end: silence behind the last sample, so the last frames are whole.
    last = min(last, (done + hop - 1) // hop)
    buf = np.concatenate([carry, np.zeros((size, ch), dtype=np.float32)])
    n = min((len(buf) - size) // hop + 1, last + 1 - frame0)
    if n > 0:
        take(buf, n)
    _fill(out, got)
    return out


def _spectrogram(f: sf.SoundFile, a: int, total: int, w: int, h: int, fmin: float, fmax: float) -> np.ndarray:
    """Columns x rows (low frequencies first) of power, heard the way an ear does: long frames at the low
    end, where pitch needs telling apart, and short frames at the high end, where timing does. With one frame
    length a click is smeared over 20 ms or more and a rumble under it looks as loud as the click."""
    sr = f.samplerate
    edges = fmin * (fmax / fmin) ** (np.arange(h + 1) / h)
    centre = np.sqrt(edges[:-1] * edges[1:])
    out = np.zeros((w, h))
    # Each frame length covers its own range, and neighbouring ranges fade into each other over an octave.
    # Frame lengths in seconds: 43 ms (85 for a long stretch) up to 500 Hz, 11 ms up to 4 kHz, 2.7 ms above.
    low = 4096 if total / sr > 20 else 2048
    for seconds, pad, (lo, hi) in ((low / 48000, 4, (0.0, 500.0)), (512 / 48000, 2, (500.0, 4000.0)),
                                   (128 / 48000, 2, (4000.0, 1e9))):
        weight = np.clip(np.log2(np.maximum(centre, 1e-9) / (lo / 2 ** 0.5)) if lo else 1.0, 0, 1) * \
                 np.clip(np.log2((hi * 2 ** 0.5) / centre), 0, 1)
        rows = np.flatnonzero(weight > 0)
        if not len(rows):
            continue
        # The band is worked out at the lowest rate that still holds it (halving the file's rate while 2.6
        # times its top frequency fits): the low band of a long recording is then a few thousand samples a
        # second, not 48,000 or 96,000.
        rate = sr
        while rate / 2 >= 2.6 * min(hi * 2 ** 0.5, fmax):
            rate //= 2
        size = max(16, 1 << int(round(math.log2(seconds * rate))))
        some = total * rate // sr if rate != sr else total
        out[:, rows] += weight[rows] * _band_cols(_pieces(f, a, total, None if rate == sr else rate), rate, f.channels,
                                                  max(1, some), w, size, edges[rows[0]:rows[-1] + 2], pad)
    # Power in each row's band, not per Hz: the rows are equal steps of pitch, so a row high up spans many more
    # Hz. Per Hz, a faint rumble would shine as brightly as a loud click.
    return out * (edges[1:] - edges[:-1])


def picture(path: str, start: float | None = None, end: float | None = None, parts: list[dict] | None = None,
            width: int = 1200) -> bytes:
    """A PNG of [start, end] of a file: the waveform, the level in dB, and a spectrogram with frequency on a
    logarithmic scale (30 Hz to 20 kHz) and brightness for loudness. `parts` (from find_parts) are numbered
    along the top. Times on the bottom edge count from the start of the file."""
    left, right, top, bottom, gap = 70, 64, 24, 30, 12
    wave_h, level_h, spec_h = 96, 72, 352
    w = width - left - right
    height = top + wave_h + gap + level_h + gap + spec_h + bottom
    y_wave, y_level, y_spec = top, top + wave_h + gap, top + wave_h + gap + level_h + gap
    img = np.full((height, width), _BACK, dtype=np.uint8)
    img[y_wave:y_wave + wave_h, left:left + w] = _PANEL
    img[y_level:y_level + level_h, left:left + w] = _PANEL

    with sf.SoundFile(path) as f:
        sr = f.samplerate
        a, b = _span(f, start, end)
        total = b - a
        if total < 2:
            raise ValueError("there is nothing in that stretch of the file")
        length = total / sr
        fmin, fmax = 30.0, min(20000.0, sr * 0.49)
        lo_w, hi_w = _wave_cols(f, a, total, w)
        spec = _spectrogram(f, a, total, w, spec_h, fmin, fmax)

    sdb = 10 * np.log10(spec + 1e-14)
    loudest = float(sdb.max())
    shade = np.clip((sdb - (loudest - RANGE_DB)) / RANGE_DB, 0, 1)
    img[y_spec:y_spec + spec_h, left:left + w] = np.round(shade * 199).astype(np.uint8).T[::-1]

    # Waveform: a bar from the lowest to the highest sample of each column, scaled to the loudest sample.
    scale = max(float(np.abs(lo_w).max()), float(np.abs(hi_w).max()), 1e-9)
    half = wave_h / 2 - 2
    y0 = np.round(y_wave + wave_h / 2 - hi_w / scale * half).astype(int)
    y1 = np.round(y_wave + wave_h / 2 - lo_w / scale * half).astype(int)
    for i in range(w):
        img[y0[i]:max(y1[i], y0[i]) + 1, left + i] = _WAVE

    # Level in dB against full scale, 0 at the top and -80 at the bottom.
    power, _sr, _a, _b = level_curve(path, a / sr, b / sr)
    ldb = _db(power)
    if len(ldb):
        at = np.minimum(len(ldb) - 1, (np.arange(w) * len(ldb) // w))
        if len(ldb) > w:   # more steps than columns: the loudest step in each column
            cuts = np.arange(w) * len(ldb) // w
            col_db = np.maximum.reduceat(ldb, cuts)
        else:
            col_db = ldb[at]
        ys = np.round(y_level + np.clip(-col_db / 80.0, 0, 1) * (level_h - 1)).astype(int)
        for i in range(w):
            img[ys[i]:y_level + level_h, left + i] = _DIM
            img[ys[i]:ys[i] + 2, left + i] = _LEVEL
        for mark in (0, -20, -40, -60):
            y = int(round(y_level + (-mark / 80.0) * (level_h - 1)))
            img[y, left - 5:left] = _INK
            _text(img, left - 9, y - 6 if mark else y, str(mark), align="right")
    _text(img, left + w + 8, y_level, "dB")

    # Frequency scale on the left of the spectrogram, loudness scale on its right. No grid lines inside it: a
    # line across could be taken for a tone, a line down for a click.
    for hz in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        if fmin <= hz <= fmax:
            y = int(round(y_spec + spec_h - 1 - math.log(hz / fmin) / math.log(fmax / fmin) * (spec_h - 1)))
            img[y, left - 5:left] = _INK
            _text(img, left - 9, min(y_spec + spec_h - 14, max(y_spec, y - 6)), f"{hz // 1000}k" if hz >= 1000 else str(hz), align="right")
    _text(img, 4, y_spec - 13, "Hz", _DIM)
    bar_x = left + w + 10
    ramp = np.round(np.linspace(199, 0, spec_h)).astype(np.uint8)
    img[y_spec:y_spec + spec_h, bar_x:bar_x + 10] = ramp[:, None]
    for mark in (0, -35, -70):
        y = int(round(y_spec + (-mark / RANGE_DB) * (spec_h - 1)))
        _text(img, bar_x + 14, min(y_spec + spec_h - 14, max(y_spec, y - 6)), str(mark))
    _text(img, bar_x + 14, y_spec + 22, "dB", _DIM)

    # Time along the bottom, counted from the start of the file.
    t0 = a / sr
    step = _tick_step(length)
    first = math.ceil(t0 / step - 1e-9) * step
    for i in range(int((t0 + length - first) / step + 1e-9) + 1):
        t = first + i * step
        x = int(round(left + (t - t0) / length * (w - 1)))
        img[y_spec + spec_h:y_spec + spec_h + 5, x] = _INK
        label = f"{int(t // 60)}:{t % 60:02.0f}" if length >= 120 else f"{t:.2f}".rstrip("0").rstrip(".") if step < 1 else f"{t:g}"
        _text(img, min(width - 4 - len(label) * _CHAR // 2, max(len(label) * _CHAR // 2, x)), y_spec + spec_h + 9, label, align="centre")
    _text(img, left + w + 10, y_spec + spec_h + 9, "m:s" if length >= 120 else "s", _DIM)

    # The parts, numbered along the top.
    edge = -100
    for p in parts or []:
        x0 = int(round(left + (p["start"] - t0) / length * (w - 1)))
        x1 = int(round(left + (p["end"] - t0) / length * (w - 1)))
        if x1 < left or x0 > left + w - 1:
            continue
        x0, x1 = max(left, x0), min(left + w - 1, x1)
        img[top - 5:top - 2, x0:x1 + 1] = _MARK
        label = str(p.get("n", ""))
        mid_x = (x0 + x1) // 2
        if label and mid_x - len(label) * _CHAR // 2 > edge:
            _text(img, mid_x, 2, label, _MARK, align="centre")
            edge = mid_x + len(label) * _CHAR // 2 + 4
    return _png(img)
