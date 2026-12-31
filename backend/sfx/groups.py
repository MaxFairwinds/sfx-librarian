"""A list of sounds sorted into a few groups by how they sound, so that one example of each says which to open.

The groups are found in the matching model's vectors (k-means on the sphere), not in names, so a group can hold
sounds that no word connects. Names are used afterwards, to say what a group is: the words its sounds have and the
rest of the list has not.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

LEAST = 12          # a list shorter than this is not worth grouping
MOST_GROUPS = 9     # one per number key
IN_PASSING = 0.4    # what a word of a description counts for, next to one in a name
SPEAKS_FOR = 0.5    # the share of a group that has to have one of its label's words
_STOP = set("a an the of and or in on with to from by for at as is are it its this that one two three four five six seven "
            "eight nine ten some any other more less very then than into out up down off over under through between while "
            "take takes version versions various multiple several single series sound sounds effect effects sfx wav flac aif mp3 "
            "recording recorded recordings stereo mono surround left right front rear center lfe multichannel ambisonics "
            "mic mics microphone set file track mix mixdown pse close distant perspective pov misc designed no not "
            "about times time heard hear hearing there here when where which while have has had been being such also only just "
            "each per via both around near like good great nice you your they them their encoded decoded atmo room sized "
            "can could will would made make makes making use used using get gets put short long part".split())


def how_many(n: int) -> int:
    return max(2, min(MOST_GROUPS, round(math.sqrt(n) / 2)))


def cluster(X: np.ndarray, k: int, tries: int = 6, steps: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """(group of each row, the groups' centres) for unit vectors; the same input always gives the same groups."""
    rng, best = np.random.default_rng(0), None
    for _ in range(tries):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                      # start from sounds that are far apart
            d = np.clip(1.0 - (X @ C.T).max(1), 0.0, None).astype(np.float64) ** 2 + 1e-12
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(steps):
            of = np.argmax(X @ C.T, axis=1)
            new = np.stack([X[of == j].sum(0) if (of == j).any() else C[j] for j in range(k)])
            new /= np.linalg.norm(new, axis=1, keepdims=True) + 1e-9
            if np.allclose(new, C, atol=1e-5):
                break
            C = new
        fit = float((X @ C.T).max(1).sum())
        if best is None or fit > best[0]:
            best = (fit, np.argmax(X @ C.T, axis=1), C)
    return best[1], best[2]


def _plain(row: dict) -> list[str]:
    """The words of a sound's own name, without catalogue codes: anything with a digit in it, short runs of
    capitals, and mixed-case tags like "AMBUrbn" or "ZwPzN"."""
    name = re.sub(r"\.\w{2,4}$", "", row.get("name") or "")
    parts = re.split(r"[\s_\-.,()\[\]+&/#]+", name)
    return [p for p in parts if p.isalpha() and not (p.isupper() and len(p) <= 4)
            and not re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", p)]


def title(row: dict, most: int = 6) -> str:
    """What to call a sound in a few words; nothing for one that is only numbered ("Track 14")."""
    parts = (row.get("fx_name") or "").split() or _plain(row)
    parts = [p for p in parts if len(p) > 1 and not re.search(r"\d", p) and p.lower() not in ("track", "untitled")]
    return " ".join(parts[:most]).strip(" ,;:-")


def words(row: dict) -> dict[str, float]:
    """The telling words of a sound, each with its weight: whole for its name, less for its description, which runs
    to things said in passing."""
    def of(text: str) -> list[str]:
        return [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP]
    out = dict.fromkeys(of((row.get("description") or "")[:200]), IN_PASSING)
    out.update(dict.fromkeys(of(" ".join(_plain(row) + [row.get("fx_name") or ""])), 1.0))
    return out


def _root(w: str) -> str:
    return re.sub(r"(ings?|ers?|ed|es|s|e)$", "", w) if len(w) > 4 else w.rstrip("s")


def label(inside: list[dict[str, float]], outside: list[dict[str, float]], most: int = 3) -> str:
    """The words many of a group's sounds have and most of the others have not; nothing where no words speak for
    a good part of the group."""
    a, b = Counter(), Counter()
    for into, sounds in ((a, inside), (b, outside)):
        for s in sounds:
            for w, weight in s.items():
                into[w] += weight
    n, m = len(inside), max(1, len(outside))
    score = {w: (c / n) * math.log((c / n + .02) / (b[w] / m + .02)) for w, c in a.items() if c >= max(2, .12 * n)}
    out, seen = [], set()
    for w in sorted(score, key=lambda w: (-score[w], w)):
        if score[w] <= 0.05 or len(out) == most:
            break
        if _root(w) not in seen:
            seen.add(_root(w)); out.append(w)
    spoken_for = sum(any(w in s for w in out) for s in inside) / n
    return ", ".join(out) if spoken_for >= SPEAKS_FOR else ""


def series(row: dict) -> str:
    """What the takes and channels of one recording have in common: its name without numbers, channels and codes."""
    name = re.sub(r"\.\w{2,4}$", "", row.get("name") or "")
    name = re.sub(r"[ ._\-](L|R|C|Ls|Rs|M|S|Mr|Ml|Cs|LFE)$", "", name)
    name = re.sub(r"_[A-Za-z0-9]{5}$", "", name)          # the random tag some libraries end their names with
    return re.sub(r"[\W\d_]+", " ", name).strip().lower()


def spread(rows: list[dict]) -> list[dict]:
    """The same sounds with one of each series first, then the second of each, and so on: the first few heard are
    not all takes of one thing."""
    nth: Counter = Counter()
    keyed = []
    for i, r in enumerate(rows):
        s = series(r)
        keyed.append((nth[s], i, r)); nth[s] += 1
    return [r for *_, r in sorted(keyed, key=lambda t: t[:2])]


def group(rows: list[dict], vecs: dict[int, np.ndarray], centre: np.ndarray | None = None, kinds=None, k: int | None = None) -> list[dict]:
    """Groups of `rows` (a list, best first), each {"label", "like", "ids"}: ids start with the sound most typical of
    the group. `vecs` has the vector each sound is grouped by, `centre` the library's mean vector (what all sounds
    share, taken out so that the differences count), `kinds(vectors)` the kinds of sound the model hears. The group
    with the best places in the list comes first; sounds without a vector are in a last group of their own."""
    have = [r for r in rows if r["id"] in vecs]
    rest = [r for r in rows if r["id"] not in vecs]
    if len(have) < LEAST:
        return []
    place = {r["id"]: i for i, r in enumerate(have)}
    have.sort(key=lambda r: r["id"])      # so that the same sounds make the same groups whatever order they come in
    X = np.stack([vecs[r["id"]] for r in have]).astype(np.float32)
    raw = X
    if centre is not None:
        X = X - 0.9 * centre
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    of, C = cluster(X, k or how_many(len(have)))
    said = [words(r) for r in have]
    out = []
    for j in range(len(C)):
        at = np.nonzero(of == j)[0]
        if not len(at):
            continue
        typical = at[np.argsort(-(X[at] @ C[j]), kind="stable")]
        inside = set(at.tolist())
        name = label([said[i] for i in at], [said[i] for i in range(len(have)) if i not in inside])
        like = ""
        if kinds is not None:
            mean = raw[at].mean(0)
            like = ", ".join(w for w, _ in kinds((mean / (np.linalg.norm(mean) + 1e-9))[None])[0][:2])
        members = spread([have[i] for i in typical])
        if {*name.split(", ")} in [{*g["label"].split(", ")} for g in out]:
            name = ""                    # two groups by one name say nothing about which to open
        out.append({"label": name or title(have[typical[0]]) or like or "other", "like": like, "ids": [r["id"] for r in members],
                    "_place": (float(np.median([place[have[i]["id"]] for i in at])), int(have[at[0]]["id"]))})
    out.sort(key=lambda g: g.pop("_place"))
    if rest:
        out.append({"label": "not in sound matching yet", "like": "", "ids": [r["id"] for r in rest]})
    return out
