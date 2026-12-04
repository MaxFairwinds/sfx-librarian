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
        rid = ingest.add_root(conn, folder, name=a.name if len(a.folders) == 1 else None, vendor=a.vendor)
        print(f"added root {rid}: {os.path.realpath(os.path.expanduser(folder))}")
    conn.close()
    print("Run `sfx scan` to index.")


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


def cmd_search(a):
    with db.connect() as conn:
        res = searchmod.search(conn, " ".join(a.query), searchmod.Filters(commercial_only=a.commercial), a.limit)
    print(f"{res['total']} matches ({res['mode']})")
    for r in res["results"]:
        print(f"{r['id']:>7}  {_fmt_dur(r['duration'])}  {(r['category'] or ''):<14.14}  {r['name'][:70]:<70}  {r['library']}")


def cmd_stats(a):
    with db.connect() as conn:
        n, dur, size = conn.execute(
            "SELECT count(*), sum(duration), sum(size) FROM files WHERE missing = 0").fetchone()
        dups = conn.execute("SELECT count(*) FROM files WHERE dup_of IS NOT NULL AND missing = 0").fetchone()[0]
        errs = conn.execute("SELECT count(*) FROM files WHERE error IS NOT NULL").fetchone()[0]
        print(f"{n} files, {(dur or 0) / 3600:.1f} hours, {(size or 0) / 1e9:.1f} GB, {dups} duplicates, {errs} unreadable")
        print(f"index: {config.DB_PATH}")
        for r in conn.execute(
                """SELECT s.name, s.commercial_use, count(f.id) AS n FROM sources s
                   LEFT JOIN files f ON f.source_id = s.id AND f.missing = 0 GROUP BY s.id ORDER BY n DESC"""):
            lic = {1: "commercial ok", 0: "no commercial use", None: "license not confirmed"}[r["commercial_use"]]
            print(f"{r['n']:>7}  {r['name']}  ({lic})")


def cmd_serve(a):
    import uvicorn

    uvicorn.run("sfx.api:app", host=config.HOST, port=a.port, log_level="warning" if a.quiet else "info")


def main():
    p = argparse.ArgumentParser(prog="sfx", description="SFX Library Manager")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("discover", help="list subfolders of a folder that contain audio")
    s.add_argument("folder"); s.set_defaults(fn=cmd_discover)
    s = sub.add_parser("add", help="add library folders (one source/license row per folder)")
    s.add_argument("folders", nargs="+"); s.add_argument("--name"); s.add_argument("--vendor"); s.set_defaults(fn=cmd_add)
    s = sub.add_parser("scan", help="index new and changed files in all library folders")
    s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("search", help="search from the terminal")
    s.add_argument("query", nargs="+"); s.add_argument("--limit", type=int, default=20)
    s.add_argument("--commercial", action="store_true"); s.set_defaults(fn=cmd_search)
    s = sub.add_parser("stats", help="index totals per library"); s.set_defaults(fn=cmd_stats)
    s = sub.add_parser("serve", help="run the local API (and the UI, once built)")
    s.add_argument("--port", type=int, default=config.PORT); s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args()
    db.init()
    a.fn(a)


if __name__ == "__main__":
    main()
