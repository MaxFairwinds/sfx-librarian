"""What a sound has in it and where it was heard from: an engine, voices, birds; close or distant; dry or in a
room that rings; indoors or outdoors.

Read off the vectors the matching model has already made of every sound (vectors.py), so nothing is listened to
again. Each trait is one direction in that space, learned from what thousands of sounds are called: a sound's
reading is how far it lies along it. The directions are in `traits.npz`, made by tools/train_traits.py, and belong
to one matching model.

How far to trust them, measured on libraries that were kept out of the learning (0.5 is guessing, 1 never wrong,
see the script): insects 0.98, voices 0.96, water 0.94, birds 0.93, engines 0.92, wind 0.91, distance 0.88, indoors
or outdoors 0.87. Reverb: 0.98 for the same sound with and without a room added to it, 0.78 for recordings named
reverberant against others of their library and kind; good on hits and footsteps, not much use on designed sounds or
in the open air. A name or description that says the thing outright is believed over the reading.
"""
from __future__ import annotations

import re
import sqlite3
from bisect import bisect_right
from pathlib import Path

import numpy as np

# Things that can be in a recording: what a name or description says when it is there (matched as whole words by
# the text index, which also takes their plurals and -ing forms).
HAS = {
    "engine": ("engine", "motor", "truck", "car", "traffic", "vehicle", "outboard", "motorboat", "speedboat", "diesel",
               "idling", "highway", "freeway", "bus", "motorcycle", "airplane", "aircraft", "helicopter", "generator",
               "tractor", "train", "jet"),
    "voices": ("voice", "walla", "talking", "speech", "people", "crowd", "chatter", "conversation", "shout", "yell",
               "children", "kids", "laugh", "murmur"),
    "birds": ("bird", "gull", "seagull", "crow", "songbird", "chirp", "robin", "sparrow", "dove", "geese", "duck"),
    "water": ("water", "river", "stream", "creek", "surf", "wave", "ocean", "lake", "lapping", "splash", "brook", "waterfall"),
    "wind": ("wind", "windy", "breeze", "gust"),
    "insects": ("insect", "cricket", "cicada", "katydid", "grasshopper", "bugs"),
}
# Pairs of opposites: a sound is asked to be one or the other.
SIDES = {
    "far": ("distant", "close"),
    "wet": ("reverberant", "dry"),
    "indoor": ("indoors", "outdoors"),
}
SAID = {   # what a name, in small letters, says when it says it outright; in names only, where it is about the whole recording
    "distant": re.compile(r"\b(distant|dist|far away|far off|in the distance)\b"),
    "close": re.compile(r"\b(close ?up|close|closeup|cu|close mic(?:ed)?)\b"),
    "reverberant": re.compile(r"\b(reverb|reverberant|reverberating|echo|echoes|echoey|echoing|cathedral|stairwell)\b"),
    "dry": re.compile(r"\b(anechoic|very dry|close dry|dry close|no reverb|dead ?room)\b"),
    "indoors": re.compile(r"\b(interior|int|indoors?)\b"),
    "outdoors": re.compile(r"\b(exterior|ext|outdoors?|outside)\b"),
}
# "Close" in these is what the thing does, not where the microphone was.
_SHUTS = re.compile(r"\b(door|drawer|lid|window|gate|zipper|curtain|cabinet|hatch|trunk|hood|valve|switch|open)s?\b")
FIGURES = ("loudness", "brightness", "attack", "noisiness", "tonal")   # what `far` also goes by (features.py)
_FILE = Path(__file__).with_name("traits.npz")


def figures(rows) -> np.ndarray:
    """The measured properties `far` goes by, one line per row of FIGURES (None where not measured)."""
    out = np.empty((len(rows), len(FIGURES)))
    for i, (loud, bright, attack, noisy, tonal) in enumerate(rows):
        out[i] = (loud if loud is not None else np.nan, np.log2(max(bright or 1500.0, 50.0)), np.log2((attack or 50.0) + 1.0),
                  np.log10((noisy or 1e-3) + 1e-4), tonal or 0.0)
    return out


def said_by(names: list[str]) -> dict[int, set[str]]:
    """Which sides names take outright ("Church Bell Distant" -> {"distant"}), by place in the list; those that take
    none are left out. All are searched as one text: one at a time, a large library takes seconds."""
    lines = re.sub(r"[_\-.]+", " ", "\n".join(re.sub(r"\s+", " ", n or "") for n in names).lower())
    begins = [0, *(m.end() for m in re.finditer("\n", lines))]
    out: dict[int, set[str]] = {}
    for side, rx in SAID.items():
        for m in rx.finditer(lines):
            out.setdefault(bisect_right(begins, m.start()) - 1, set()).add(side)
    for i in [i for i, sides in out.items() if "close" in sides]:
        if _SHUTS.search(lines, begins[i], begins[i + 1] if i + 1 < len(begins) else len(lines)):
            out[i].discard("close")
            if not out[i]:
                del out[i]
    return out


def said(name: str) -> set[str]:
    return said_by([name]).get(0, set())


class Traits:
    """The learned directions, and readings of vectors along them. `cut` is the reading from which something counts
    as present in any 10-second stretch or, for a pair, a sound counts as the first of the two; at `low` and under
    it counts as the second. In between neither is claimed."""

    def __init__(self, path: Path = _FILE):
        self.model, self.names, self.cut, self.low = None, [], {}, {}
        if path.is_file():
            with np.load(path) as z:
                if "low" not in z:      # written by an older train_traits.py: as good as none, until it is learned again
                    return
                self.model = str(z["model"])
                self.names = [str(n) for n in z["names"]]
                self.w, self.b = z["w"].astype(np.float32), z["b"].astype(np.float32)
                self.cut = {n: float(c) for n, c in zip(self.names, z["cut"])}
                self.low = {n: float(c) for n, c in zip(self.names, z["low"])}
                self.fig_w, self.fig_mean = z["fig_w"].astype(np.float64), z["fig_mean"].astype(np.float64)

    def read(self, vecs: np.ndarray) -> np.ndarray:
        """Readings of vectors, one column per trait in `names`."""
        return np.asarray(vecs, dtype=np.float32) @ self.w.T - self.b

    def lean(self, fig: np.ndarray) -> np.ndarray:
        """What the measured properties add to the reading for `far`; nothing where a sound was not measured."""
        return np.nan_to_num((fig - self.fig_mean) @ self.fig_w)

    def col(self, name: str) -> int:
        return self.names.index(name)


def named(conn: sqlite3.Connection, trait: str) -> set[int]:
    """Ids of the sounds whose name, description, keywords or category say they have this in them."""
    expr = "{name fx_name description keywords category} : (" + " OR ".join(f'"{w}"' for w in HAS[trait]) + ")"
    return {r[0] for r in conn.execute("SELECT rowid FROM files_fts WHERE files_fts MATCH ?", (expr,))}


def spans(reads: list[tuple[float, float, bool]], least: float = 0.0) -> list[tuple[float, float]]:
    """Neighbouring stretches (start, end, wanted) joined up where they are wanted, longest first."""
    out: list[list[float]] = []
    for start, end, wanted in reads:
        if not wanted:
            continue
        if out and start <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return sorted(((a, b) for a, b in out if b - a >= least), key=lambda s: s[0] - s[1])
