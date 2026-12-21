from __future__ import annotations

import argparse
import os
import sys
import time

from . import config, db, ingest
from . import search as searchmod


def _fmt_dur(d):
    return "  --  " if d is None else f"{int(d // 60)}:{d % 60:04.1f}"


def cmd_discover(a):
    """List subfolders that contain audio, to help decide what to add."""
    base = os.path.realpath(os.path.expanduser(a.folder))
    with db.connect() as conn:
        have = {r["path"] for r in conn.execute("SELECT path FROM roots")}
    for name in sorted(os.listdir(base), key=str.lower):
        p = os.path.join(base, name)
        if name.startswith(".") or not os.path.isdir(p):
            continue
        n = sum(1 for _ in ingest._walk(p))
        if n:
            print(f"{n:>7}  {'[added] ' if p in have else ''}{p}")


def cmd_add(a):
    conn = db.connect()
    for folder in a.folders:
        rid = ingest.add_root(conn, folder, name=a.name if len(a.folders) == 1 else None)
        print(f"added root {rid}: {os.path.realpath(os.path.expanduser(folder))}")
    conn.close()
    print("Run `sfx scan` to index.")


def cmd_roots(a):
    with db.connect() as conn:
        for r in conn.execute(
                "SELECT r.id, r.path, (SELECT count(*) FROM files f WHERE f.root_id = r.id) AS n FROM roots r ORDER BY r.id"):
            print(f"{r['id']:>4}  {r['n']:>7} files  {'' if os.path.isdir(r['path']) else '[NOT FOUND] '}{r['path']}")


def cmd_relocate(a):
    """After copying the index to another Mac: point library folders at their location there."""
    conn = db.connect()
    roots = conn.execute("SELECT id, path FROM roots ORDER BY id").fetchall()
    if a.root is not None:
        n = ingest.relocate_root(conn, a.root, a.folder)
        print(f"root {a.root}: {n} files now under {os.path.realpath(os.path.expanduser(a.folder))}")
    else:
        # Match each folder that is missing here to a folder of the same name inside the given parent.
        parent = os.path.realpath(os.path.expanduser(a.folder))
        for r in roots:
            if os.path.isdir(r["path"]):
                continue
            candidate = os.path.join(parent, os.path.basename(r["path"]))
            if os.path.isdir(candidate):
                print(f"root {r['id']}: {ingest.relocate_root(conn, r['id'], candidate)} files -> {candidate}")
            else:
                print(f"root {r['id']}: no folder named {os.path.basename(r['path'])!r} in {parent}")
    conn.close()
    print("Run `sfx scan` to check the files against the index.")


def cmd_scan(a):
    t0 = time.time()

    def progress(p):
        if p["phase"] == "listing":
            sys.stderr.write(f"\n{os.path.basename(p['root'])}: listing…")
        else:
            sys.stderr.write(f"\r{os.path.basename(p['root'])[:50]}: {p['done']}/{p['total']} files   ")
        sys.stderr.flush()

    totals = ingest.scan(progress=progress)
    sys.stderr.write("\n")
    skipped = totals.pop("skipped_roots")
    print(", ".join(f"{k} {v}" for k, v in totals.items()), f"in {time.time() - t0:.1f}s")
    for p in skipped:
        print(f"skipped (folder not found): {p}")


def cmd_embed(a):
    from . import vectors

    def progress(p):
        if p["phase"] == "embedding":
            rate = p["done"] / max(p["seconds"], 1e-6)
            left = (p["total"] - p["done"]) / max(rate, 1e-6)
            sys.stderr.write(f"\r{p['done']}/{p['total']} files, {rate:.1f}/s, about {left / 60:.0f} min left   ")
        else:
            sys.stderr.write(f"{p['phase']}… ({p['total']} files to embed)\n")
        sys.stderr.flush()

    if a.worklist:
        n = vectors.worklist(a.worklist, a.root or [], a.under)
        print(f"{n} files listed in {a.worklist}")
        return
    if a.read:
        from . import features
        print(", ".join(f"{k} {v}" for k, v in vectors.import_from(a.read).items()))
        print(", ".join(f"{k} {v}" for k, v in features.import_from(a.read).items()))
        return
    t = vectors.embed_to(a.to, a.index, progress) if a.to else vectors.embed_all(a.model, a.limit, progress)
    sys.stderr.write("\n")
    print(", ".join(f"{k} {v}" for k, v in t.items()))


def cmd_write_back(a):
    from . import curate

    with db.connect() as conn:
        ids = a.ids or [r[0] for r in conn.execute(
            "SELECT m.file_id FROM metadata m JOIN files f ON f.id = m.file_id WHERE m.user_edited = 1 AND f.missing = 0")]
        results = curate.write_back(conn, ids, dry_run=not a.apply)
    for r in results:
        if r["status"] != "already up to date":
            print(f"{r['status']:<12} {r['name']}" + (f"  ({r['detail']})" if r.get("detail") else ""))
    tally = {}
    for r in results:
        tally[r["status"]] = tally.get(r["status"], 0) + 1
    print(", ".join(f"{v} {k}" for k, v in tally.items()) or "nothing to do")
    if not a.apply:
        print("Nothing was changed. Add --apply to write the tags into the files.")


def cmd_search(a):
    with db.connect() as conn:
        res = searchmod.search(conn, " ".join(a.query), searchmod.Filters(), a.limit)
    print(f"{res['total']} matches ({res['mode']})")
    for r in res["results"]:
        print(f"{r['id']:>7}  {_fmt_dur(r['duration'])}  {(r['category'] or ''):<14.14}  {r['name'][:70]:<70}  {r['library']}")


def cmd_hear(a):
    """What stands in for hearing, in the terminal: the separate sounds in a recording, each with what the
    matching model hears it as and its measurements, and a picture of it when asked for."""
    from fastapi import HTTPException
    from . import api, assistant, hear
    which = {"sound_id": int(a.sound)} if a.sound.isdigit() else {"path": os.path.expanduser(a.sound)}
    try:
        with api.conn() as c:
            path = api._sound(c, which.get("sound_id"), which.get("path"))
            while not api._hears(c) and api.qmodel.loading:   # the matching model takes some seconds to load
                time.sleep(0.5)
        print(assistant._inside({**which, "start_seconds": a.start, "end_seconds": a.end, "meaning": a.meaning,
                                 "not_like": a.not_like, "limit": a.limit}, links=False))
        if a.picture:
            with open(a.picture, "wb") as f:
                f.write(hear.picture(path, a.start, a.end, hear.find_parts(path)["parts"]))
            print(f"Picture (waveform, level, spectrogram; the numbers along the top are the ones above): {a.picture}")
    except (ValueError, HTTPException) as e:
        sys.exit(str(getattr(e, "detail", e)))


def cmd_judged(a):
    """The sounds marked "not this", by the search or list each was marked in, and with --score a yardstick: for
    each of those searches, how well the matching model's rating of the search's words puts the favorites that
    belong to it above the sounds turned down for it."""
    from . import api, assistant
    marks = assistant.judged()["judged"]
    with api.conn() as c:
        fav = [r[0] for r in c.execute("SELECT file_id FROM collection_items WHERE collection_id = ?", (db.FAVORITES_ID,))]
    by: dict[str, list[dict]] = {}
    for m in marks:
        by.setdefault(m["wanted"], []).append(m)
    print(f"{len(marks)} marked not this, {len(fav)} favorites")
    for wanted, group in by.items():
        print(f"\n{wanted or '(no search or list)'}")
        for m in group:
            print(f"  not this  #{m['file_id']}  {m['name']}")
    if not a.score or not by:
        return
    with api.conn() as c:
        while not api._semantic(c) and (api.qmodel.loading or api.vindex.loading):   # the model and the vectors take a while to load
            time.sleep(0.5)
        if not api._semantic(c):
            sys.exit("Sound matching is not built, so there is nothing to score with.")
    at = {int(i): k for k, i in enumerate(api.vindex.ids)}
    print("\nYardstick: how often the matching model rates a favorite above a sound turned down, per search "
          "(1.00 always, 0.50 no better than chance). Favorites count for a search when they match its words at all.")
    for wanted, group in by.items():
        if not wanted:
            continue
        scores = api.vindex.best(api.qmodel.text(wanted))[0]
        bad = [float(scores[at[m["file_id"]]]) for m in group if m["file_id"] in at]
        good = [float(scores[at[i]]) for i in fav if i in at and scores[at[i]] >= searchmod.TEXT_FLOOR]
        if not bad or not good:
            print(f"  {wanted}: {len(good)} favorites, {len(bad)} turned down: too few to score")
            continue
        won = sum((g > b) + 0.5 * (g == b) for g in good for b in bad) / (len(good) * len(bad))
        print(f"  {wanted}: {won:.2f} ({len(good)} favorites, {len(bad)} turned down)")


def cmd_stats(a):
    with db.connect() as conn:
        n, dur, size = conn.execute(
            "SELECT count(*), sum(duration), sum(size) FROM files WHERE missing = 0").fetchone()
        dups = conn.execute("SELECT count(*) FROM files WHERE dup_of IS NOT NULL AND missing = 0").fetchone()[0]
        errs = conn.execute("SELECT count(*) FROM files WHERE error IS NOT NULL").fetchone()[0]
        print(f"{n} files, {(dur or 0) / 3600:.1f} hours, {(size or 0) / 1e9:.1f} GB, {dups} duplicates, {errs} unreadable")
        print(f"index: {config.DB_PATH}")
        for r in conn.execute(
                """SELECT s.name, count(f.id) AS n FROM sources s
                   LEFT JOIN files f ON f.source_id = s.id AND f.missing = 0 GROUP BY s.id ORDER BY n DESC"""):
            print(f"{r['n']:>7}  {r['name']}")


def cmd_analyze(a):
    from . import features

    def progress(p):
        rate = p["done"] / max(p["seconds"], 1e-6)
        sys.stderr.write(f"\r{p['done']}/{p['total']} files, {rate:.1f}/s, "
                         f"about {(p['total'] - p['done']) / max(rate, 1e-6) / 60:.0f} min left   ")
        sys.stderr.flush()

    if a.read:
        print(", ".join(f"{k} {v}" for k, v in features.import_from(a.read).items()))
        return
    if a.to:
        from . import config
        t = features.measure_to(a.to, a.index or str(config.DB_PATH), a.workers, a.limit, progress, a.reverse)
    else:
        t = features.analyze_all(a.limit, progress)
    sys.stderr.write("\n")
    print(", ".join(f"{k} {v}" for k, v in t.items()))


def cmd_suggest(a):
    from . import db, suggest

    if a.apply or a.undo:
        db.init()
        conn = db.connect()
        if a.undo:
            print(f"took {suggest.undo(conn)} applied suggestions out again")
        else:
            basis = None if a.apply == "all" else a.apply
            n = suggest.apply(conn, basis=basis, min_score=suggest.LIKELY if a.apply == "sound" else None)
            print(f"applied {n} suggestions")
        return

    def progress(p):
        rate = p["done"] / max(p["seconds"], 1e-6)
        sys.stderr.write(f"\r{p['done']}/{p['total']} items, about {(p['total'] - p['done']) / max(rate, 1e-6) / 60:.0f} min left   ")
        sys.stderr.flush()

    t = suggest.run(a.limit, a.model or suggest.MODEL, progress)
    sys.stderr.write("\n")
    print(", ".join(f"{k} {v}" for k, v in t.items()))


def cmd_spot(a):
    from . import spot

    sys.exit(spot.run(a.video, out=a.out, screenplay=a.screenplay, shot_list=a.shot_list, cues_file=a.cues,
                      candidates=a.candidates, start_tc=a.start_tc,
                      per_shot=a.frames_per_shot, model=a.model, collection=a.collection,
                      copy_files=not a.no_files, redo=a.redo, shots_only=a.shots_only,
                      describe_with=a.describe_with))


def cmd_soundcraft(a):
    import json
    from pathlib import Path

    from . import soundcraft

    out = Path(os.path.expanduser(a.folder))
    sheet = json.loads((out / "cue_sheet.json").read_text())
    try:
        if a.port:
            problems = soundcraft.send(sheet, a.port, log=print)
            print(f"Built in the SoundCraft on port {a.port}.")
        else:
            made = soundcraft.write(sheet, out, log=print)
            if made is None:
                sys.exit("soundcraft-cli was not found: put it on PATH or set SFX_SOUNDCRAFT_CLI to its path.")
            problems = []
            print(f"Saved {made}")
    except soundcraft.SoundCraftError as e:
        sys.exit(str(e))
    for p in problems:
        print(f"  skipped: {p}")


def cmd_assistant_login(a):
    """Sign the in-app assistant in to a Claude account, using Claude Code's own sign-in."""
    from . import assistant

    try:
        os.execv(assistant.cli_path(), ["claude", "auth", "login"])
    except FileNotFoundError as e:
        sys.exit(str(e))


def cmd_waveforms(a):
    from . import audio

    def progress(p):
        rate = p["done"] / max(p["seconds"], 1e-6)
        line = (f"{p['done']}/{p['total']} files, {rate:.1f}/s, {p['failed']} unreadable, "
                f"about {(p['total'] - p['done']) / max(rate, 1e-6) / 60:.0f} min left")
        # On a terminal the line is redrawn in place; into a log file each report is a line of its own.
        sys.stderr.write(f"\r{line}   " if sys.stderr.isatty() else line + "\n")
        sys.stderr.flush()

    if a.worklist:
        print(f"{audio.waveforms_worklist(a.worklist, a.under)} files listed in {a.worklist}")
        return
    if a.read:
        print(", ".join(f"{k} {v}" for k, v in audio.waveforms_read(a.read).items()))
        return
    if a.to:
        if not a.index:
            sys.exit("--to needs --index: the list written with --worklist")
        t = audio.waveforms_to(a.to, a.index, a.workers, a.limit, progress)
    else:
        t = audio.waveforms_here(a.limit, progress)
    print(", ".join(f"{k} {v}" for k, v in t.items()))


def cmd_serve(a):
    # Said step by step, because the first start after an install or update can take a while: the app's window
    # shows the latest line while it waits.
    def say(line):   # plain ASCII: on Windows this log is not written as UTF-8
        print(line, flush=True)

    # Counted from when the app was opened (the app says when), so the log shows the whole wait.
    t0 = float(os.environ.get("SFX_APP_OPENED") or 0) or time.time()
    say(f"Loading the search engine's code ({time.time() - t0:.1f} s since the app opened)")
    import uvicorn
    import fastapi  # noqa: F401  (the slow part of the imports)
    say(f"Opening the library index ({time.time() - t0:.1f} s)")
    os.environ.setdefault("SFX_LIST_FIRST", "1")   # the window's first list before the sound-matching warm-up
    from . import api
    api.start_watching()
    say(f"Starting to answer on port {a.port} ({time.time() - t0:.1f} s)")

    uvicorn.run("sfx.api:app", host=config.HOST, port=a.port, log_level="warning" if a.quiet else "info")


def main():
    p = argparse.ArgumentParser(prog="sfx", description="SFX Librarian")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("discover", help="list subfolders of a folder that contain audio")
    s.add_argument("folder"); s.set_defaults(fn=cmd_discover)
    s = sub.add_parser("add", help="add library folders (one library per folder)")
    s.add_argument("folders", nargs="+"); s.add_argument("--name"); s.set_defaults(fn=cmd_add)
    s = sub.add_parser("roots", help="list library folders and whether they are present on this Mac")
    s.set_defaults(fn=cmd_roots)
    s = sub.add_parser("relocate", help="point library folders at a new location, e.g. on another Mac")
    s.add_argument("folder", help="parent folder holding the libraries, or with --root the library folder itself")
    s.add_argument("--root", type=int, help="relocate only this library folder id (see `sfx roots`)")
    s.set_defaults(fn=cmd_relocate)
    s = sub.add_parser("scan", help="index new and changed files in all library folders")
    s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("embed", help="build CLAP embeddings for search by meaning; resumable")
    s.add_argument("--limit", type=int, help="embed at most this many files in this run")
    s.add_argument("--model", choices=["clap-general", "clap-unfused"],
                   help="switching model discards the existing embeddings")
    s.add_argument("--worklist", metavar="FILE", help="write the files of --root libraries that need a vector to "
                                                      "FILE, for another Mac to embed")
    s.add_argument("--root", type=int, action="append", help="with --worklist: a library folder id (repeatable)")
    s.add_argument("--under", help="with --worklist: the folder on the other Mac that holds those library folders")
    s.add_argument("--to", metavar="FILE", help="on another Mac: embed the files listed in --index and write the "
                                                "results to FILE")
    s.add_argument("--index", help="with --to: the worklist (or index) to take the file list from")
    s.add_argument("--read", metavar="FILE", help="read results written with --to into this Mac's index")
    s.set_defaults(fn=cmd_embed)
    s = sub.add_parser("waveforms", help="work out the waveform of every sound ahead of time, here or on another "
                                         "Mac that has the sounds; resumable")
    s.add_argument("--limit", type=int, help="at most this many files in this run")
    s.add_argument("--worklist", metavar="FILE", help="write the files that need a waveform to FILE, for another Mac")
    s.add_argument("--under", help="with --worklist: the folder on the other Mac that holds the library folders")
    s.add_argument("--to", metavar="FILE", help="on another Mac: work through the list in --index and write the "
                                                "waveforms to FILE")
    s.add_argument("--index", help="with --to: the list written with --worklist")
    s.add_argument("--workers", type=int, default=4, help="with --to: how many files to read at once")
    s.add_argument("--read", metavar="FILE", help="take waveforms written with --to into this computer's index")
    s.set_defaults(fn=cmd_waveforms)
    s = sub.add_parser("write-back", help="write edited metadata into the audio files (lists only, unless --apply)")
    s.add_argument("--ids", type=int, nargs="+", help="file ids; default is every file edited in the app")
    s.add_argument("--apply", action="store_true", help="actually modify the files")
    s.set_defaults(fn=cmd_write_back)
    s = sub.add_parser("search", help="search from the terminal")
    s.add_argument("query", nargs="+"); s.add_argument("--limit", type=int, default=20)
    s.set_defaults(fn=cmd_search)
    s = sub.add_parser("hear", help="the separate sounds inside a recording: what each sounds most like, its "
                                    "measurements, and a picture")
    s.add_argument("sound", help="the path of an audio file, or the number of a sound in the library")
    s.add_argument("--from", dest="start", type=float, metavar="SECONDS", help="only from here")
    s.add_argument("--to", dest="end", type=float, metavar="SECONDS", help="and up to here")
    s.add_argument("--meaning", help="rate each part against this description of how a sound sounds")
    s.add_argument("--not-like", action="append", default=[], metavar="WHAT",
                   help="and against what it must not be (repeatable)")
    s.add_argument("--limit", type=int, default=24, help="how many parts at most, the loudest (default 24)")
    s.add_argument("--picture", metavar="PNG", help="also write a picture of it to this file")
    s.set_defaults(fn=cmd_hear)
    s = sub.add_parser("judged", help="the sounds marked \"not this\" in the app, by the search or list each was marked in")
    s.add_argument("--score", action="store_true", help="also say how well the matching model tells them from the favorites")
    s.set_defaults(fn=cmd_judged)
    s = sub.add_parser("stats", help="index totals per library"); s.set_defaults(fn=cmd_stats)
    s = sub.add_parser("analyze", help="measure level, pitch, brightness and attack of every sound; resumable")
    s.add_argument("--limit", type=int, help="measure at most this many files in this run")
    s.add_argument("--to", metavar="FILE", help="on another Mac: write the measurements to FILE instead of the "
                                                "index, which is only read")
    s.add_argument("--index", help="with --to: the index to take the file list from (default: this Mac's)")
    s.add_argument("--workers", type=int, default=8, help="with --to: how many files to measure at once")
    s.add_argument("--reverse", action="store_true", help="with --to: start from the last library, not the first")
    s.add_argument("--read", metavar="FILE", help="read measurements written with --to into this Mac's index")
    s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("suggest", help="suggest category, description and keywords for files without them "
                                       "(Claude reads the names; sound-alikes for nameless tracks); resumable")
    s.add_argument("--limit", type=int, help="at most this many items (groups of like-named files) in this run")
    s.add_argument("--model", default=None, help="default claude-haiku-5-5, or SFX_SUGGEST_MODEL")
    s.add_argument("--apply", choices=["name", "sound", "all"],
                   help="put suggestions into the index: those read from names, the likely ones from sound, or all")
    s.add_argument("--undo", action="store_true", help="take every applied suggestion out again")
    s.set_defaults(fn=cmd_suggest)
    s = sub.add_parser("spot", help="video in, cue sheet with library candidates per cue out")
    s.add_argument("video")
    s.add_argument("--screenplay", help="text file; sent to the vision model as context")
    s.add_argument("--shot-list", help="text file; sent to the vision model as context")
    s.add_argument("--cues", help="JSON file of cues to search for, instead of describing the video")
    s.add_argument("--out", help="output folder; default data/spotting/<video name>")
    s.add_argument("--candidates", type=int, default=5, help="candidates per cue (default 5)")
    s.add_argument("--start-tc", help="timecode of the first frame, e.g. 01:00:00:00; default is the video's own, or zero")
    s.add_argument("--frames-per-shot", type=int, default=3)
    s.add_argument("--model", default="claude-opus-5-5", help="vision model that describes the shots")
    s.add_argument("--describe-with", choices=["auto", "api", "subscription"], default="auto",
                   help="how to reach Claude: the Anthropic API, or the Claude sign-in the in-app assistant uses "
                        "(auto: the API when ANTHROPIC_API_KEY is set, otherwise the subscription)")
    s.add_argument("--collection", help="also put every candidate in this collection, to audition in the app")
    s.add_argument("--no-files", action="store_true", help="do not copy candidate sounds into the output folder")
    s.add_argument("--shots-only", action="store_true", help="stop after the shot breakdown; sends nothing anywhere")
    s.add_argument("--redo", action="store_true", help="ignore the shots and cues saved by an earlier run")
    s.set_defaults(fn=cmd_spot)
    s = sub.add_parser("soundcraft", help="build a spotting folder's cue sheet as a SoundCraft session")
    s.add_argument("folder", help="a spotting output folder (the one holding cue_sheet.json)")
    s.add_argument("--port", type=int, help="build it in a running SoundCraft started with --control PORT, "
                                            "instead of saving soundcraft/spotting.scraft")
    s.set_defaults(fn=cmd_soundcraft)
    s = sub.add_parser("assistant-login", help="sign the in-app assistant in to your Claude account (once per Mac)")
    s.set_defaults(fn=cmd_assistant_login)
    s = sub.add_parser("serve", help="run the local API (and the UI, once built)")
    s.add_argument("--port", type=int, default=config.PORT); s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args()
    db.init()
    a.fn(a)


if __name__ == "__main__":
    main()
