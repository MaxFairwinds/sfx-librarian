"""Learns the directions in sfx/traits.npz from an index whose sounds have been through sound matching.

    uv run python tools/train_traits.py [--pairs FILE] [--write]

What is learned from: the names and descriptions the libraries' makers gave (never suggested ones) and, for dry
against reverberant, the same dry sounds with and without a room added to them, so that the direction is the room
and not the kind of sound people like to record in one. `--pairs` keeps those pairs, which take about ten minutes
to listen to. Every figure printed is for libraries that were left out of the learning.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sfx import clap, db, traits, vectors   # noqa: E402

FOLDS, RIDGE = 5, 10.0
EDGE = 0.30      # the share of clear cases given up on either side of a pair, to be surer of the rest


def auc(y, s) -> float:
    y, s = np.asarray(y, bool), np.asarray(s)
    rank = np.empty(len(s))
    rank[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    p, n = int(y.sum()), int((~y).sum())
    return float((rank[y].sum() - p * (p + 1) / 2) / (p * n)) if p and n else float("nan")


def fit(X, y, ridge=RIDGE):
    """Least squares to +1 and -1, both kinds weighing the same. (weights, what to subtract)"""
    w = np.where(y == 1, .5 / y.mean(), .5 / (1 - y.mean()))
    m = (X * w[:, None]).sum(0) / w.sum()
    Z = X - m
    d = np.linalg.solve((Z * w[:, None]).T @ Z + ridge * np.eye(X.shape[1]), (Z * w[:, None]).T @ (2 * y - 1.0))
    return d, float(m @ d)


def folds(groups) -> np.ndarray:
    n, load, of = Counter(groups.tolist()), [0] * FOLDS, {}
    for g, _ in n.most_common():
        k = int(np.argmin(load)); of[g] = k; load[k] += n[g]
    return np.array([of[g] for g in groups.tolist()])


def held_out(X, y, groups):
    f, s = folds(groups), np.zeros(len(y))
    for k in range(FOLDS):
        d, b = fit(X[f != k], y[f != k])
        s[f == k] = X[f == k] @ d - b
    return s, f


def balanced(y, s, cut=0.0) -> float:
    return float(np.mean([((s > cut) == (y == 1))[y == v].mean() for v in (0, 1)]))


def room(rng, seconds: float, level: float) -> np.ndarray:
    """An invented room: noise that dies away over `seconds`, its high end sooner, `level` dB against the sound."""
    n = int(clap.SR * min(seconds * 1.1, 4.0))
    t, X, f = np.arange(n) / clap.SR, np.fft.rfft(rng.standard_normal(n)), np.fft.rfftfreq(n, 1 / clap.SR)
    h = sum(np.fft.irfft(X * ((f >= lo) & (f < hi)), n) * np.exp(-6.91 * t / (seconds * k))
            for lo, hi, k in ((60, 500, 1.15), (500, 2000, 1.0), (2000, 6000, .75), (6000, 16000, .45)))
    h = np.concatenate([np.zeros(int(clap.SR * rng.uniform(.004, .025))), h])
    h *= 10 ** (level / 20) / np.sqrt((h ** 2).sum())
    h[0] += 1
    return h


def pairs(rows, path: str | None, want: int = 420):
    """(vectors, which sound each is of, the room's seconds: 0 for the sound as it is)."""
    if path and os.path.isfile(path):
        with np.load(path) as z:
            return z["V"], z["meta"][:, 0].astype(int), z["meta"][:, 1]
    import soundfile as sf
    import soxr
    rng, by = np.random.default_rng(5), defaultdict(list)
    for i, r in enumerate(rows):
        if r["duration"] and .15 < r["duration"] < 7 and (r["channels"] or 9) <= 2 and not re.search(
                r"AMB|DSGN|MUSIC|DESIGN", (r["category"] or "").upper()) and not re.search(r"reverb|echo|hall|cave|tunnel|garage", r["text"], re.I):
            by[r["root_id"]].append(i)
    model, V, meta, picked = clap.Clap(), [], [], 0
    while picked < want and any(by.values()):
        for g in [g for g in by if by[g]]:
            i = by[g].pop(int(rng.integers(len(by[g]))))
            try:
                x, sr = sf.read(rows[i]["path"], dtype="float32", always_2d=True)
            except Exception:
                continue
            x = x.mean(1)
            x = soxr.resample(x, sr, clap.SR) if sr != clap.SR else x
            if not len(x) or np.abs(x).max() < 1e-3:
                continue
            versions = [(0.0, x)]
            for seconds in (rng.uniform(.3, .8), rng.uniform(1., 3.)):
                h = room(rng, seconds, rng.uniform(-9, 0))
                n = 1 << int(np.ceil(np.log2(len(x) + len(h))))
                y = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[:len(x) + len(h)]
                versions.append((seconds, (y / np.abs(y).max() * np.abs(x).max()).astype(np.float32)))
            for seconds, y in versions:
                V.append(clap.file_vectors(model, [(0.0, y[:int(clap.SR * clap.WINDOW)])])[0]); meta.append((i, seconds, 0.0))
            picked += 1
    V, meta = np.stack(V), np.array(meta)
    if path:
        np.savez(path, V=V, meta=meta)
    return V, meta[:, 0].astype(int), meta[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs"); ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    conn = db.connect()
    index = vectors.VectorIndex()
    index.refresh(conn, force=True)
    got = {r["id"]: dict(r) for r in conn.execute(
        """SELECT f.id, f.root_id, f.name, f.path, f.duration, f.channels, m.category, m.fx_name, m.description,
                  m.auto_description, x.loudness, x.brightness, x.attack, x.noisiness, x.tonal
           FROM files f LEFT JOIN metadata m ON m.file_id = f.id LEFT JOIN features x ON x.file_id = f.id
           WHERE f.missing = 0 AND f.error IS NULL AND f.dup_of IS NULL""")}
    at = np.array([k for k, i in enumerate(index.ids) if int(i) in got])
    rows = [got[int(index.ids[k])] for k in at]
    X = index.files[at].astype(np.float64)
    for r in rows:
        r["title"] = re.sub(r"[_\-.]+", " ", r["name"] or "") + " . " + (r["fx_name"] or "")
        r["own"] = "" if r["auto_description"] else (r["description"] or "")
        r["text"] = r["title"] + " . " + r["own"]
    groups = np.array([r["root_id"] or 0 for r in rows])
    segs = defaultdict(list)
    for k, row in enumerate(index.seg_row):
        segs[int(row)].append(k)
    names, W, B, cuts, lows = [], [], [], [], []

    # What is in a recording: ambiences whose maker wrote at least a sentence. What it does not mention counts as absent.
    q = np.array([i for i, r in enumerate(rows) if len(r["own"]) >= 50 and
                  ((r["duration"] or 0) > 30 or re.search("AMB|WATER|WIND|RAIN|NATURE|WEATHER", (r["category"] or "").upper()))])
    print(f"what is in a recording: {len(q)} described ambiences from {len(set(groups[q].tolist()))} libraries")
    for name, words in traits.HAS.items():
        rx = re.compile(r"\b(?:" + "|".join(words) + r")(?:s|es|ing)?\b", re.I)
        y = np.array([bool(rx.search(rows[i]["text"])) for i in q]).astype(int)
        s, f = held_out(X[q], y, groups[q])
        top = np.zeros(len(q))          # the highest reading of any 10-second stretch, by a direction that never saw the library
        for k in range(FOLDS):
            d, b = fit(X[q][f != k], y[f != k])
            for j in np.nonzero(f == k)[0]:
                ks = segs.get(int(at[q[j]]))
                v = X[q[j]] @ d - b
                top[j] = max(v, float((index.segs[ks] @ d).max() - b)) if ks else v
        # Present from the reading that tells the two apart best, and never one that says yes to more than one in
        # six of the recordings that do not mention it.
        tries = np.quantile(top[y == 0], np.linspace(5 / 6, 0.99, 60))
        cut = float(max(tries, key=lambda c: (top[y == 1] > c).mean() - (top[y == 0] > c).mean()))
        d, b = fit(X[q], y)
        names.append(name); W.append(d); B.append(b); cuts.append(cut); lows.append(cut)
        print(f"  {name:8s} AUC {auc(y, s):.3f}  any stretch {auc(y, top):.3f}; from {cut:+.2f} up: "
              f"{(top[y == 1] > cut).mean():.2f} of those named so, {(top[y == 0] > cut).mean():.2f} of the others")

    fig = traits.figures([[r[k] for k in traits.FIGURES] for r in rows])
    fig_mean, fig_sd = np.nanmean(fig, axis=0), np.nanstd(fig, axis=0)
    fig_w = np.zeros(len(traits.FIGURES))
    said = [traits.said(r["title"]) for r in rows]
    for name, (yes, no) in traits.SIDES.items():
        q = np.array([i for i, s in enumerate(said) if (yes in s) != (no in s)])
        y = np.array([yes in said[i] for i in q]).astype(int)
        if name == "wet":
            V, of, seconds = pairs(rows, a.pairs)
            yp = (seconds > 0).astype(int)
            own = held_out(V, yp, of)[0]
            by = {i: own[(of == i) & (seconds == 0)][0] for i in set(of.tolist()) if ((of == i) & (seconds == 0)).any()}
            up = [own[k] > by[of[k]] for k in range(len(of)) if seconds[k] > 0]
            print(f"  wet      the same sound with a room added: AUC {auc(yp, own):.3f}, the room reads higher in {np.mean(up):.3f}")
            d0, b0 = fit(V.astype(np.float64), yp)
            # Real recordings: those named reverberant against the rest of their own library and category.
            each = []
            yes_ = {int(i) for i, s in enumerate(said) if yes in s}
            reads, cells = X @ d0 - b0, defaultdict(list)
            for i, r in enumerate(rows):
                cells[(r["root_id"], r["category"])].append(i)
            for cell in cells.values():
                y = np.array([i in yes_ for i in cell])
                if 5 <= y.sum() <= len(y) - 5:
                    each.append(auc(y, reads[cell]))   # every library and category counts once, however many takes it has
            print(f"           recordings named reverberant against others of the same library and category: AUC {np.mean(each):.3f}"
                  f" (the mean of {len(each)}; half of them above {np.median(each):.3f})")
            d, b, y, s = d0, b0, yp, own
        else:
            Z = X[q]
            if name == "far":
                Z = np.hstack([Z, np.nan_to_num((fig[q] - fig_mean) / fig_sd) * .15])
            s, f = held_out(Z, y, groups[q])
            print(f"  {name:8s} AUC {auc(y, s):.3f}, right side {balanced(y, s):.3f} ({y.sum()} {yes}, {(1 - y).sum()} {no})")
            d, b = fit(Z, y)
            if name == "far":
                fig_w, d = d[512:] * .15 / fig_sd, d[:512]
        # Between the two there is a middle ground where neither is claimed: the weakest EDGE of the clear cases on
        # either side fall in it.
        up, down = float(np.quantile(s[y == 1], EDGE)), float(np.quantile(s[y == 0], 1 - EDGE))
        up, down = max(up, 0.0), min(down, 0.0)
        print(f"           {yes} from {up:+.2f} up: {(s[y == 1] >= up).mean():.2f} of them, {(s[y == 0] >= up).mean():.2f} of the {no} ones; "
              f"{no} from {down:+.2f} down: {(s[y == 0] <= down).mean():.2f} of them, {(s[y == 1] <= down).mean():.2f} of the {yes} ones")
        names.append(name); W.append(d); B.append(b); cuts.append(up); lows.append(down)
    if a.write:
        np.savez(traits._FILE, model=index.model, names=np.array(names), w=np.stack(W).astype(np.float32),
                 b=np.array(B, np.float32), cut=np.array(cuts, np.float32), low=np.array(lows, np.float32), fig_w=fig_w, fig_mean=fig_mean)
        print("wrote", traits._FILE, os.path.getsize(traits._FILE), "bytes")


if __name__ == "__main__":
    main()
