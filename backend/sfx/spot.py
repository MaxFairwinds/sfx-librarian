"""Spotting: a reference video in, a cue sheet with ranked library candidates per cue out.

The steps leave their results in the output folder (shots.json, cues.json), so a later run picks up
where the last one stopped, and cues.json can be edited by hand before the library is searched again.
Searching goes through the local API, the same one the app uses, so results match the app's.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import config, describe, reaper, soundcraft, video

LICENSE = {1: "cleared", 0: "no commercial use", None: "not confirmed"}
MATCHED = {"hybrid": "words and sound", "all": "all words", "any": "some words", "similar": "sound"}


class Api:
    """The local API, started for the length of the run when the app is not already running it."""

    def __init__(self, port: int = config.PORT):
        self.base = f"http://{config.HOST}:{port}"
        self.proc = None

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None, timeout: float = 120):
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def get(self, path: str, **params):
        return self.call("GET", path, params)

    def start(self, log) -> None:
        try:
            self.get("/status")
            return
        except (urllib.error.URLError, OSError):
            pass
        log("starting the local API…")
        self.proc = subprocess.Popen([sys.executable, "-m", "sfx.cli", "serve", "--quiet",
                                      "--port", self.base.rsplit(":", 1)[1]])
        for _ in range(120):
            time.sleep(0.5)
            try:
                self.get("/status")
                return
            except (urllib.error.URLError, OSError):
                if self.proc.poll() is not None:
                    break
        raise RuntimeError("the local API did not start; try `sfx serve` to see why")

    def wait_for_model(self, log) -> bool:
        """True when search by meaning is available. Waits while the model loads."""
        emb = self.get("/status").get("embeddings") or {}
        if not emb.get("embedded"):
            return False
        self.get("/search", q="warm up", limit=1)   # the first search by meaning starts loading the model
        told = False
        for _ in range(600):
            emb = self.get("/status").get("embeddings") or {}
            if emb.get("ready"):
                return True
            if emb.get("error") or not emb.get("loading"):
                break
            if not told:
                log("loading the sound-matching model…")
                told = True
            time.sleep(1)
        log("search by meaning is not available; using words only" + (f" ({emb['error']})" if emb.get("error") else ""))
        return False

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()


# --- shots ----------------------------------------------------------------------

def _video_key(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}"


def breakdown(path: str, info: video.VideoInfo, out: Path, per_shot: int, log) -> list[dict]:
    """Split the video at cuts and save a few frames per shot. Reuses shots.json from an earlier run."""
    store, key = out / "shots.json", _video_key(path)
    if store.exists():
        saved = json.loads(store.read_text())
        if saved.get("video_key") == key and saved.get("per_shot") == per_shot and \
                all(os.path.exists(f["path"]) for s in saved["shots"] for f in s["frames"]):
            return saved["shots"]
    log("finding cuts…")
    changes = video.frame_changes(path, info.fps)
    shots = video.shots_from_cuts(video.find_cuts(changes, info.fps), len(changes), info.fps)
    frames = out / "frames"
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir(parents=True)
    log(f"{len(shots)} shots; saving frames…")
    for s in shots:
        s["frames"] = []
        for k, t in enumerate(video.frame_times(s["start"], s["end"], per_shot, every=4.0, max_frames=8)):
            jpg = str(frames / f"shot{s['shot']:04d}_{k + 1}.jpg")
            if video.save_frame(path, t, jpg):
                s["frames"].append({"time": t, "path": jpg})
    shots = [s for s in shots if s["frames"]]
    store.write_text(json.dumps({"video": path, "video_key": key, "per_shot": per_shot, "fps": info.fps,
                                 "shots": shots}, indent=1))
    return shots


# --- cues -----------------------------------------------------------------------

def normalise_cues(raw) -> list[dict]:
    """Accepts a list of cues or {"cues": [...]}. Only a start time and something to search for are required."""
    items = raw.get("cues") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError('a cue file holds a list of cues, or {"cues": [...]}')
    cues = []
    for n, c in enumerate(items, 1):
        if "start" not in c or not (c.get("keywords") or c.get("description")):
            raise ValueError(f"cue {n} needs a start time (seconds) and keywords or a description")
        start = float(c["start"])
        kind = c.get("kind") if c.get("kind") in describe.KINDS else "hard_effect"
        cues.append({"shot": c.get("shot"), "kind": kind, "start": round(start, 3),
                     "end": round(max(start, float(c.get("end", start))), 3),
                     "title": str(c.get("title") or c.get("keywords") or c["description"])[:80],
                     "keywords": str(c.get("keywords") or ""), "description": str(c.get("description") or ""),
                     "note": str(c.get("note") or "")})
    cues.sort(key=lambda c: (c["start"], c["kind"] != "ambience"))
    for n, c in enumerate(cues, 1):
        c["id"] = n
    return cues


def sync_hints(cue: dict, onsets: list[tuple[float, float]], limit: int = 8) -> list[float]:
    """Abrupt sounds in the video's own audio during a cue: where footsteps and impacts probably land."""
    if cue["kind"] == "ambience":
        return []
    inside = [o for o in onsets if cue["start"] - 0.08 <= o[0] <= cue["end"] + 0.08]
    return sorted(t for t, _ in sorted(inside, key=lambda o: -o[1])[:limit])


# --- candidates -----------------------------------------------------------------

def find_candidates(api: Api, cue: dict, n: int, cleared_only: bool, semantic: bool) -> list[dict]:
    length = cue["end"] - cue["start"]
    words, sentence = cue["keywords"].strip(), cue["description"].strip()
    base = {"commercial_only": "true" if cleared_only else None, "limit": n * 3}
    if words:
        # Without a description there is nothing to match by sound; made-up words must not pull in sound-alikes.
        base.update(q=words, meaning=sentence or None, mode="auto" if sentence else "keyword")
    elif semantic:
        base.update(q=sentence, mode="semantic")
    else:
        base.update(q=sentence)
    found: list[dict] = []
    seen: set[int] = set()

    def take(res: dict, label: str | None = None) -> None:
        for r in res["results"]:
            if r["id"] not in seen and not r.get("missing") and len(found) < n:
                seen.add(r["id"])
                r["matched_by"] = label or MATCHED.get(res.get("mode"), res.get("mode") or "")
                found.append(r)

    # An ambience has to cover the cue, so look first for recordings that are long enough.
    if cue["kind"] == "ambience" and length >= 5:
        take(api.get("/search", **base, min_duration=round(min(length, 20.0), 1)))
    if len(found) < n:
        take(api.get("/search", **base))
    if found and len(found) < n:
        try:
            take(api.get("/similar", file_id=found[0]["id"], commercial_only=base["commercial_only"], limit=n * 3),
                 "sounds like candidate 1")
        except urllib.error.HTTPError:
            pass   # the top candidate has no embedding yet
    return found


def _safe(name: str) -> str:
    return re.sub(r"[^\w .()\[\]-]+", "_", name).strip()[:90]


def candidate_file(api: Api, cue: dict, cand: dict, rank: int, tc: str, folder: Path) -> str:
    """Copy the candidate, or the part of it that matched, into the candidates folder, named by timecode."""
    dur = cand.get("duration") or 0.0
    length = cue["end"] - cue["start"]
    want = min(max(length + 4.0, 20.0), 180.0) if cue["kind"] == "ambience" else 30.0
    whole = dur <= (want + 10.0 if cue["kind"] == "ambience" else 60.0)
    try:
        if whole:
            src = api.get(f"/file/{cand['id']}/drag")["path"]
        else:
            start = min(max(cand.get("match_start") or 0.0, 0.0), max(0.0, dur - want))
            src = api.call("POST", "/export-region", body={"file_id": cand["id"], "start": start, "end": start + want})["path"]
            cand["excerpt"] = [round(start, 2), round(start + want, 2)]
    except urllib.error.HTTPError as e:
        cand["file_problem"] = f"not copied (HTTP {e.code})"
        return ""
    stem = os.path.splitext(cand["name"])[0]
    dest = folder / f"{tc.replace(':', '-')} C{cue['id']:03d}-{rank} {_safe(stem)}{os.path.splitext(src)[1].lower()}"
    shutil.copyfile(src, dest)
    return str(dest)


# --- output ---------------------------------------------------------------------

COLUMNS = ["cue", "timecode_in", "timecode_out", "seconds_in", "length", "shot", "kind", "title", "description",
           "keywords", "note", "sync_hints", "rank", "sound", "library", "license", "sound_length", "channels",
           "starts_at", "matched_by", "candidate_file", "original_path", "file_id"]


def write_outputs(out: Path, sheet: dict, log=lambda s: None) -> Path | None:
    """Writes every output file. Returns the SoundCraft session when one was made (soundcraft-cli installed)."""
    (out / "cue_sheet.json").write_text(json.dumps(sheet, indent=1))
    with open(out / "cue_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        for c in sheet["cues"]:
            row = {"cue": c["id"], "timecode_in": c["timecode_in"], "timecode_out": c["timecode_out"],
                   "seconds_in": c["start"], "length": round(c["end"] - c["start"], 2), "shot": c["shot"],
                   "kind": c["kind"], "title": c["title"], "description": c["description"], "keywords": c["keywords"],
                   "note": c["note"], "sync_hints": "; ".join(c["sync_timecodes"])}
            if not c["candidates"]:
                w.writerow(row)
            for k in c["candidates"]:
                w.writerow({**row, "rank": k["rank"], "sound": k["name"], "library": k["library"],
                            "license": k["license"], "sound_length": round(k["duration"] or 0, 2), "channels": k["channels"],
                            "starts_at": k["match_start"] if k["match_start"] is not None else "",
                            "matched_by": k["matched_by"], "candidate_file": k["candidate_file"],
                            "original_path": k["path"], "file_id": k["file_id"]})
    markers = [(c["start"], f"{c['id']:03d} {c['title']}") for c in sheet["cues"]]
    (out / "markers.mid").write_bytes(video.marker_midi(markers, sheet["duration"]))
    (out / "spotting.rpp").write_text(reaper.project(sheet, out), encoding="utf-8")
    (out / "markers.txt").write_text("".join(f"{c['timecode_in']}\t{c['id']:03d} {c['title']}\n" for c in sheet["cues"]))
    try:   # the other outputs are written by now, and none of them depends on SoundCraft
        return soundcraft.write(sheet, out, log=log)
    except (soundcraft.SoundCraftError, OSError) as e:
        log(f"The SoundCraft session was not written: {e}")
        return None


def run(path: str, out: str | None = None, screenplay: str | None = None, shot_list: str | None = None,
        cues_file: str | None = None, candidates: int = 5, cleared_only: bool = False,
        start_tc: str | None = None, per_shot: int = 3, model: str = describe.DEFAULT_MODEL,
        collection: str | None = None, copy_files: bool = True, redo: bool = False, shots_only: bool = False,
        port: int = config.PORT, log=print, describe_with: str = "auto") -> int:
    """`describe_with`: "api" (Anthropic API), "subscription" (the Claude Code sign-in the in-app assistant uses),
    or "auto": the API when ANTHROPIC_API_KEY is set, otherwise the subscription."""
    via = describe_with if describe_with != "auto" else "api" if os.environ.get("ANTHROPIC_API_KEY") else "subscription"
    where = "the Anthropic API" if via == "api" else "Claude on your Claude subscription"
    path = os.path.realpath(os.path.expanduser(path))
    if not os.path.isfile(path):
        log(f"no such video: {path}")
        return 1
    info = video.probe(path)
    out_dir = Path(os.path.expanduser(out)) if out else config.HOME / "spotting" / _safe(Path(path).stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    if redo:
        for name in ("shots.json", "cues.json", "cues.partial.json"):
            (out_dir / name).unlink(missing_ok=True)
    tc0 = start_tc or info.timecode or "00:00:00:00"
    start_frames = video.parse_timecode(tc0, info.fps)
    tc = lambda t: video.timecode(t, info.fps, start_frames)
    log(f"{os.path.basename(path)}: {info.duration:.1f} s, {info.fps:g} fps, {info.width}x{info.height}, "
        f"{'with' if info.has_audio else 'no'} audio, starts at {tc0}")

    # 1. Cues: given, saved by an earlier run, or described from the picture.
    saved = out_dir / "cues.json"
    if cues_file:
        cues = normalise_cues(json.loads(Path(os.path.expanduser(cues_file)).read_text()))
        log(f"{len(cues)} cues from {cues_file}")
    elif saved.exists() and not shots_only:
        cues = normalise_cues(json.loads(saved.read_text()))
        log(f"{len(cues)} cues from {saved} (pass --redo to describe the video again)")
    else:
        shots = breakdown(path, info, out_dir, per_shot, log)
        n_frames = sum(len(s["frames"]) for s in shots)
        n_req = len(describe.batches(shots))
        log(f"{len(shots)} shots, {n_frames} frames in {out_dir / 'frames'}")
        if shots_only:
            log(f"stopped before describing (it would send {n_frames} frames to {where} in {n_req} requests)")
            return 0
        texts = [Path(os.path.expanduser(p)).read_text(errors="replace") if p else None for p in (screenplay, shot_list)]
        log(f"describing: sending {n_frames} frames{' and the script' if any(texts) else ''} to {where} "
            f"({model}) in {n_req} requests…")
        partial = out_dir / "cues.partial.json"
        done = json.loads(partial.read_text()) if partial.exists() else {}
        try:
            found, usage = describe.describe(
                shots, texts[0], texts[1], model, done=done,
                progress=lambda n, total: log(f"  request {n}/{total}"),
                save=lambda d: partial.write_text(json.dumps(d)), via=via)
        except describe.DescribeError as e:
            log(f"\nCould not describe the video: {e}.")
            log(("To sign in: `ant auth login`, or set ANTHROPIC_API_KEY" if via == "api" else
                 "If Claude is not signed in on this Mac: `uv run sfx assistant-login`") + ", then run this again.\n"
                f"The shot breakdown is saved in {out_dir}. To skip this step, write the cues yourself\n"
                "and pass them with --cues FILE (see the README for the format).")
            return 2
        cues = normalise_cues(found)
        saved.write_text(json.dumps({"video": path, "cues": cues}, indent=1))
        partial.unlink(missing_ok=True)
        log(f"{len(cues)} cues saved to {saved}")

    # 2. Sync hints from the video's own audio.
    onsets = video.onsets(video.read_audio(path)) if info.has_audio else []

    # 3. Search the library for each cue.
    api = Api(port)
    try:
        api.start(log)
        if api.get("/status").get("api", 0) < 4:
            log("The app that is running started before this update. Quit and reopen it, then run this again.")
            return 3
        semantic = api.wait_for_model(log)
        if cleared_only and api.get("/search", q="", commercial_only="true", limit=1)["total"] == 0:
            log("\nNo library is marked as cleared for commercial use, so --cleared-only leaves no candidates.\n")
        folder = out_dir / "candidates"
        if copy_files:
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
        coll_id = api.call("POST", "/collections", body={"name": collection})["id"] if collection else None
        empty = 0
        for c in cues:
            c["timecode_in"], c["timecode_out"] = tc(c["start"]), tc(c["end"])
            c["sync"] = sync_hints(c, onsets)
            c["sync_timecodes"] = [tc(t) for t in c["sync"]]
            c["candidates"] = []
            for rank, r in enumerate(find_candidates(api, c, candidates, cleared_only, semantic), 1):
                cand = {"rank": rank, "file_id": r["id"], "id": r["id"], "name": r["name"], "library": r["library"],
                        "license": LICENSE[r["commercial_use"]], "duration": r["duration"], "channels": r["channels"],
                        "sample_rate": r["sample_rate"], "description": r["description"], "path": r["path"],
                        "match_start": r.get("match_start"), "matched_by": r["matched_by"], "candidate_file": ""}
                if copy_files:
                    cand["candidate_file"] = candidate_file(api, c, cand, rank, c["timecode_in"], folder)
                if coll_id is not None:
                    api.call("PUT", f"/collections/{coll_id}/files/{r['id']}")
                del cand["id"]
                c["candidates"].append(cand)
            empty += not c["candidates"]
            log(f"  {c['timecode_in']}  {c['id']:03d} {c['kind']:<11} {c['title'][:40]:<40} {len(c['candidates'])} candidates")
    finally:
        api.stop()

    session = write_outputs(out_dir, {"video": path, "fps": info.fps, "duration": info.duration, "start_timecode": tc0,
                                      "cleared_only": cleared_only, "search_by_meaning": semantic, "cues": cues}, log)
    log(f"\n{len(cues)} cues, {empty} without candidates. Written to {out_dir}:")
    log("  cue_sheet.csv, cue_sheet.json   the cues with their candidates")
    log("  markers.mid, markers.txt        one marker per cue")
    log("  spotting.rpp                    REAPER project: video, markers, and each cue's candidates as takes")
    if session:
        log(f"  {session.relative_to(out_dir)}    SoundCraft session: the same layout, alternates on playlists")
    elif not soundcraft.find_cli():
        log("  (no SoundCraft session: soundcraft-cli is not installed; set SFX_SOUNDCRAFT_CLI to its path)")
    if copy_files:
        log("  candidates/                     the candidate sounds, named by timecode")
    if collection:
        log(f"  and every candidate is in the collection \"{collection}\" in the app")
    return 0
