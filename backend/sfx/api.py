"""Local HTTP API. Serves the app UI and the spotting scripts from one index."""
from __future__ import annotations

import functools
import os
import threading
import time
from contextlib import contextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import assistant, audio, config, curate, db, desktop, features, hear, ingest, suggest, vectors
from . import search as searchmod

app = FastAPI(title="SFX Librarian", docs_url="/api-docs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["tauri://localhost", "http://tauri.localhost", "http://localhost:1420", "http://127.0.0.1:1420"],
    allow_methods=["*"], allow_headers=["*"], expose_headers=["Content-Range", "Accept-Ranges"],
)

db.init()
audio.prune_cache()
vindex = vectors.VectorIndex()
qmodel = vectors.QueryModel()


def _semantic(c) -> bool:
    """True when vector search can run right now. Starts loading the model if there are vectors to search."""
    if not _warm_gate.is_set():
        return False   # the window's first list comes before the vectors are read
    vindex.refresh(c)
    return len(vindex) > 0 and qmodel.ensure(vindex.model)


def _hears(c) -> bool:
    """True when the matching model can be put to a sound right now; starts loading it otherwise. Hearing one
    sound takes the model alone, not the library's vectors, so this does not wait for those to be read."""
    return qmodel.ensure(vectors.active_model(c))


@contextmanager
def conn():
    c = db.connect()
    try:
        yield c
    finally:
        c.close()


def _warm():
    """Load the vectors and the matching model as the app starts. Left to the first search, that search
    (or the assistant's first question) waits a minute or more while a cold disk reads them."""
    try:
        with conn() as c:
            qmodel.ensure(vectors.active_model(c))   # the model loads while the vectors are read
            _semantic(c)
    except Exception:
        pass  # the first search tries again and reports what is wrong
    try:
        assistant.account_now()  # so the Assistant panel knows at once whether Claude is signed in
    except Exception:
        pass


# Reading the vectors, loading the model and asking Claude Code who is signed in are heavy on a disk that has
# just been started: begun together with the app, they hold up the window's first list for many seconds. So
# `sfx serve` (which sets SFX_LIST_FIRST) lets the first list go out before any of it, or starts after
# LIST_FIRST seconds if no list is asked for. Anything else that imports this module warms up at once.
LIST_FIRST = 20
_warm_gate = threading.Event()
if not os.environ.get("SFX_LIST_FIRST"):
    _warm_gate.set()
_born = time.time()


def _warm_when_listed():
    _warm_gate.wait(LIST_FIRST)
    _warm_gate.set()
    _warm()


threading.Thread(target=_warm_when_listed, daemon=True).start()


def _lists(fn):
    """Marks the route that fills the window's list: once it has answered, the warm-up may start."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            if not _warm_gate.is_set():
                _warm_gate.set()
                opened = float(os.environ.get("SFX_APP_OPENED") or 0) or _born
                print(f"First list sent {time.time() - opened:.1f} s after the app opened", flush=True)
    return run


def _file(c, file_id: int):
    row = c.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()
    if not row:
        raise HTTPException(404, "no such file")
    return row


def _on_disk(row) -> str:
    if not os.path.exists(row["path"]):
        raise HTTPException(410, f"file is not on disk: {row['path']}")
    return row["path"]


# --- search -------------------------------------------------------------------

def _filters(category, source_id, min_duration, max_duration, channels, sample_rate,
             collection_id, include_duplicates, sort=None, pitched=None, min_pitch=None, max_pitch=None
             ) -> searchmod.Filters:
    if sort and sort not in searchmod.SORTS:
        raise HTTPException(400, f"sort must be one of: {', '.join(searchmod.SORTS)}")
    return searchmod.Filters(category, source_id, min_duration, max_duration, channels, sample_rate,
                             collection_id, include_duplicates, sort or None, pitched, min_pitch, max_pitch)


@app.get("/search")
@_lists
def search(q: str = "", mode: str = "auto", category: str | None = None, source_id: int | None = None,
           min_duration: float | None = None, max_duration: float | None = None,
           channels: int | None = None, sample_rate: int | None = None, collection_id: int | None = None,
           include_duplicates: bool = False, limit: int = 100, offset: int = 0, meaning: str | None = None,
           sort: str | None = None, pitched: bool | None = None, min_pitch: float | None = None,
           max_pitch: float | None = None, avoid: Annotated[list[str] | None, Query()] = None,
           like: Annotated[list[int] | None, Query()] = None, unlike: Annotated[list[int] | None, Query()] = None):
    """sort: order by a measured property instead of relevance (loudest, quietest, brightest, darkest, highest,
    lowest, sharpest, softest, longest, shortest). pitched / min_pitch / max_pitch (Hz) filter on pitch.
    mode: auto (keywords + meaning when embeddings exist), keyword, or semantic (meaning only).
    meaning: optional sentence describing the sound; matched by CLAP in place of q, which then only supplies
    the keywords. Used by the spotting script, which has both a few keywords and a description per cue.
    avoid: what the sound must not be ("whoosh", "a creaking hinge"), repeatable. Sounds named so, and sounds
    that sound like it, go to the end of the results, marked "avoid": true.
    like, unlike: ids of sounds that are right and wrong for this search, repeatable. The best matches are put in
    an order that leans towards sounds like the first and away from sounds like the second (each row gets its
    "lean": above 0 it moved up, below 0 down; vectors.VectorIndex.by_example), with the `unlike` sounds themselves last. Sounds the user turned
    down in this same search (POST /judged with the search's words as `wanted`) count as `unlike` without being
    given. Not applied when sorting by a property. A sound turned down in any search is marked "no": 1."""
    f = _filters(category, source_id, min_duration, max_duration, channels, sample_rate,
                 collection_id, include_duplicates, sort, pitched, min_pitch, max_pitch)
    limit, offset = max(1, min(limit, 1000)), max(0, offset)
    with conn() as c:
        described = (meaning or "").strip() or q.strip()
        last = _avoided(c, avoid, described)
        turned_down = assistant.turned_down()
        unlike = list(dict.fromkeys([*(unlike or []), *(assistant.turned_down_for(q.strip(), (meaning or "").strip()))]))
        examples = bool(like or unlike) and not f.sort
        if examples:
            vindex.refresh(c)
            examples = vindex.model is not None and not vindex.loading   # not while the vectors are being read
        # With examples the whole pool of best matches is put in order before the page asked for is cut from it.
        deep, whole = max(searchmod.POOL, offset + limit), examples
        if mode != "keyword" and described and _semantic(c):
            qvec = qmodel.text(described)
            # Sorted by a property with a description given: the sounds that fit the description, in that order.
            if mode == "semantic" or (f.sort and (meaning or "").strip()):
                res, whole = searchmod.by_vector(c, qvec, f, deep, vindex, last=last), True   # as deep as was asked for
            else:
                res = searchmod.hybrid(c, q, f, deep if examples else limit, 0 if examples else offset, vindex, qvec, last)
        else:
            res = searchmod.search(c, q, f, deep if examples else limit, 0 if examples else offset, last)
        if examples:
            res = _by_example(res, like or [], unlike, last)
        if whole:
            res["results"] = res["results"][offset:offset + limit]
        for r in res["results"]:
            if r["id"] in turned_down:
                r["no"] = 1
        return res


def _by_example(res: dict, like: list[int], unlike: list[int], last: searchmod.Last | None) -> dict:
    """A search's results in the order that leans towards the `like` sounds and away from the `unlike` ones."""
    rows = res["results"]
    got = vindex.by_example([r["id"] for r in rows], like, unlike)
    if not got:
        return res
    for r in rows:
        r["lean"] = round(got[r["id"]][1], 3)
    gone = set(unlike)
    rows = sorted(rows, key=lambda r: got[r["id"]][0])        # stable: sounds that lean neither way keep their order
    rows = [r for r in rows if r["id"] not in gone] + [r for r in rows if r["id"] in gone]
    return {**res, "results": last.mark(rows) if last else rows, "by_example": True}


def _avoided(c, avoid: list[str] | None, described: str) -> searchmod.Last | None:
    """The sounds a search moves to the end: those named as something in `avoid` and, when sound matching is
    ready, those that sound like it."""
    terms = [" ".join(a.split())[:200] for a in avoid or [] if isinstance(a, str) and a.strip()][:8]
    if not terms:
        return None
    ids: set[int] = set()
    for t in terms:
        ids.update(searchmod.named(c, t))
    if _semantic(c):
        # "the sound of ..." because that is how the model was taught to read a label; a bare word scores lower.
        ids.update(int(i) for i in vindex.unlike([qmodel.text(f"the sound of {t}") for t in terms],
                                                 qmodel.text(described) if described else None))
    return searchmod.Last(c, ids)


@app.get("/similar")
def similar(file_id: int, category: str | None = None, source_id: int | None = None,
            min_duration: float | None = None, max_duration: float | None = None, channels: int | None = None,
            sample_rate: int | None = None, limit: int = 100):
    """Sounds that sound like this one (CLAP audio-to-audio)."""
    f = _filters(category, source_id, min_duration, max_duration, channels, sample_rate, None, False)
    with conn() as c:
        _file(c, file_id)
        vindex.refresh(c, force=True)
        qvec = vindex.vector(file_id)
        if qvec is None:
            raise HTTPException(409, "This sound is not in sound matching yet. Click Build sound matching in the Libraries dialog to add it.")
        return searchmod.by_vector(c, qvec, f, max(1, min(limit, 500)), vindex, exclude=file_id, audio_query=True)


class FileQuery(BaseModel):
    path: str
    limit: int = 100


@app.post("/similar-file")
def similar_file(r: FileQuery):
    """Library sounds that sound like an audio file from anywhere on this computer (it need not be in the library).
    A video works too: its sound track is used."""
    path = os.path.realpath(os.path.expanduser(r.path.strip()))
    if not os.path.isfile(path):
        raise HTTPException(404, f"There is no file at {path}")
    with conn() as c:
        if not _semantic(c):
            raise HTTPException(409, "The sound-matching model is still loading; try again in a moment."
                                if qmodel.loading or vindex.loading else "Sound matching has not been built yet. Build it in the Libraries dialog.")
        try:
            qvec = qmodel.audio(audio.readable(path), None, None)
        except Exception as e:   # not audio, or a format neither libsndfile nor ffmpeg can read
            raise HTTPException(400, f"Could not read {os.path.basename(path)} as audio: {str(e)[:200]}")
        return searchmod.by_vector(c, qvec, searchmod.Filters(),
                                   max(1, min(r.limit, 500)), vindex, audio_query=True)


class Pick(BaseModel):
    kind: str = "audio"


@app.post("/pick-file")
def pick_file(body: Pick):
    """Open the system's file picker; returns {"path": ...}, or {"path": null} when the user cancels."""
    try:
        return {"path": assistant.pick_file(body.kind)}
    except ValueError as e:
        raise HTTPException(400, str(e))


# --- SoundCraft ---------------------------------------------------------------------

def _soundcraft_app(c) -> str | None:
    from . import soundcraft
    row = c.execute("SELECT value FROM settings WHERE key = 'soundcraft_app'").fetchone()
    return soundcraft.find_app(row["value"] if row else None)


@app.get("/soundcraft")
def soundcraft_where():
    """Where the SoundCraft app is: the one chosen with PUT, else found in the usual places; null if neither."""
    with conn() as c:
        return {"app": _soundcraft_app(c)}


class AppPath(BaseModel):
    path: str


@app.put("/soundcraft")
def soundcraft_choose(body: AppPath):
    from . import soundcraft
    if not soundcraft.app_program(body.path):
        raise HTTPException(400, f"{os.path.basename(body.path.rstrip('/'))} is not a program that can be run.")
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('soundcraft_app', ?)", (body.path,))
        c.commit()
        return {"app": _soundcraft_app(c)}


class Spotting(BaseModel):
    folder: str   # the name of a folder in the app's spotting folder


def open_in_soundcraft(folder: str) -> dict:
    """Open a spotted video's session in the SoundCraft app (built there the first time). 404 when SoundCraft
    is not found: the window then asks where it is."""
    import json
    from . import soundcraft
    out = config.HOME / "spotting" / os.path.basename(folder)
    if not (out / "cue_sheet.json").is_file():
        raise HTTPException(400, "There is no spotted video of that name.")
    with conn() as c:
        program = _soundcraft_app(c)
    if not program:
        raise HTTPException(404, "SoundCraft was not found on this computer.")
    try:
        path, problems = soundcraft.open_in_app(json.loads((out / "cue_sheet.json").read_text()), out, program)
    except (soundcraft.SoundCraftError, OSError) as e:
        raise HTTPException(502, f"SoundCraft could not build the session: {e}")
    return {"session": str(path), "problems": problems}


@app.post("/soundcraft/open")
def soundcraft_open(body: Spotting):
    return open_in_soundcraft(body.folder)


@app.get("/facets")
def facets():
    with conn() as c:
        return searchmod.facets(c)


# --- files --------------------------------------------------------------------

@app.get("/files")
def files(ids: str):
    """Rows for the given ids (comma-separated), in that order. The chat assistant's picks are shown through this."""
    try:
        wanted = [int(x) for x in ids.split(",") if x.strip()][:1000]
    except ValueError:
        raise HTTPException(400, "ids must be numbers separated by commas")
    with conn() as c:
        found = searchmod.rows_by_id(c, wanted)
    rows = [found[i] for i in dict.fromkeys(wanted) if i in found]
    no = assistant.turned_down()
    for r in rows:
        if r["id"] in no:
            r["no"] = 1
    return {"total": len(rows), "mode": "browse", "results": rows}


@app.get("/file/{file_id}")
def file_detail(file_id: int):
    with conn() as c:
        row = c.execute(
            f"""SELECT f.*, m.cat_id, m.category, m.subcategory, m.fx_name, m.description, m.keywords, m.creator,
                      m.user_edited, m.library AS embedded_library, s.name AS library
               FROM files f LEFT JOIN metadata m ON m.file_id = f.id LEFT JOIN sources s ON s.id = f.source_id
               WHERE f.id = ?""", (file_id,)).fetchone()
        if not row:
            raise HTTPException(404, "no such file")
        out = dict(row)
        out["collections"] = [r[0] for r in c.execute(
            "SELECT collection_id FROM collection_items WHERE file_id = ?", (file_id,))]
        out["used_in"] = [dict(r) for r in c.execute(
            "SELECT project, date FROM usage WHERE file_id = ? ORDER BY date", (file_id,))]
        return out


@app.get("/file/{file_id}/audio")
def file_audio(file_id: int, request: Request):
    """16-bit WAV preview of any indexed file, with byte-range seeking."""
    with conn() as c:
        path = _on_disk(_file(c, file_id))
    try:
        *_, total = audio.preview_layout(path)
    except Exception as e:
        raise HTTPException(415, f"cannot decode: {e}")
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
    rng = audio.parse_range(request.headers.get("range"), total)
    if request.headers.get("range") and rng is None:
        raise HTTPException(416, "bad range", headers={"Content-Range": f"bytes */{total}"})
    start, end = rng or (0, total - 1)
    headers["Content-Length"] = str(end - start + 1)
    if rng:
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    return StreamingResponse(audio.preview_bytes(path, start, end), status_code=206 if rng else 200,
                             media_type="audio/wav", headers=headers)


@app.get("/file/{file_id}/original")
def file_original(file_id: int):
    with conn() as c:
        return FileResponse(_on_disk(_file(c, file_id)))


# The window shows one waveform at a time. Reading through a long file for one takes seconds, and each
# request for another sound's waveform makes the ones still being read pointless: they stop, instead of
# holding the disk while the wanted one waits behind them.
_peaks_turn = 0


@app.get("/file/{file_id}/peaks")
def file_peaks(file_id: int, n: int = 2000, ahead: bool = False):
    """ahead: asked for in advance (the sounds next in the list), so the wanted one's reading is left alone
    and this one gives way as soon as another is wanted."""
    global _peaks_turn
    if not ahead:
        _peaks_turn += 1
    turn = _peaks_turn
    with conn() as c:
        row = _file(c, file_id)
        try:
            return {"duration": row["duration"],
                    "peaks": audio.get_peaks(c, file_id, _on_disk(row), max(100, min(n, 8000)), lambda: turn != _peaks_turn)}
        except audio.Superseded:
            raise HTTPException(409, "another waveform was asked for")
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(415, f"cannot decode: {e}")


@app.get("/file/{file_id}/drag")
def file_drag(file_id: int):
    """Path of a Logic-ready copy of the whole file (the original when it is already WAV/AIFF)."""
    with conn() as c:
        path = _on_disk(_file(c, file_id))
    return {"path": audio.drag_path(file_id, path)}


# --- looking inside a sound ---------------------------------------------------------

def _sound(c, file_id: int | None, path: str | None) -> str:
    """Where the audio of an indexed sound, or of any file on this computer, can be read."""
    if file_id is not None:
        return _on_disk(_file(c, file_id))
    if not (path or "").strip():
        raise HTTPException(400, "Give file_id, or the path of a file.")
    full = os.path.realpath(os.path.expanduser(path.strip()))
    if not os.path.isfile(full):
        raise HTTPException(404, f"There is no file at {full}")
    try:
        return audio.readable(full)
    except Exception as e:
        raise HTTPException(400, f"Could not read {os.path.basename(full)} as audio: {str(e)[:200]}")


class Inside(BaseModel):
    file_id: int | None = None
    path: str | None = None      # a file outside the library, instead of file_id
    meaning: str | None = None   # rate each part against this description of a sound
    avoid: list[str] = []        # and against these
    start: float | None = None
    end: float | None = None
    limit: int = 24


@app.post("/inside")
def inside(r: Inside):
    """The separate sounds inside one recording (the takes in a file of many), or its 10-second stretches when it
    runs on without a break: each with its measurements (hear.measure: level, attack, lead-in, decay, energy by
    band; depth, brightness and hardness out of 100; for a single hit how its tail ends: ring in seconds per
    60 dB and tail "dry", "short" or "rings") and a line saying them in words. When
    sound matching is ready each part is also heard on its own by the matching model: "kinds" is what it sounds
    most like (vectors.KINDS), and with `meaning` or `avoid` it is rated against those descriptions ("match", and
    "avoid" with a score per thing to avoid), on the same scale as `similarity` in a search by meaning."""
    with conn() as c:
        path = _sound(c, r.file_id, r.path)
        ready = _hears(c)
    try:
        found = hear.find_parts(path, r.start, r.end, max(1, min(r.limit, hear.MAX_PARTS)))
        parts = hear.measure(path, found["parts"])
    except Exception as e:
        raise HTTPException(415, f"cannot read: {str(e)[:200]}")
    meaning = " ".join((r.meaning or "").split())
    avoid = [" ".join(a.split())[:200] for a in r.avoid if a.strip()][:8]
    heard = bool(parts) and ready
    if heard:
        vecs = qmodel.parts(path, [(p["start"], p["end"]) for p in parts])
        kinds = qmodel.kinds(vecs)
        for i, p in enumerate(parts):
            if "level" not in p:
                continue   # silence has nothing to rate
            p["kinds"] = kinds[i]
            if meaning:
                p["match"] = round(float(vecs[i] @ qmodel.text(meaning)), 3)
            if avoid:
                p["avoid"] = {a: round(float(vecs[i] @ qmodel.text(f"the sound of {a}")), 3) for a in avoid}
    for p in parts:
        p["words"] = hear.in_words(p)
    return {**found, "parts": parts, "heard": heard,
            "note": None if heard else "Measured only: the parts could not be put to the sound-matching model "
                                       "(it is not built, or still loading), so they have no kinds or ratings."}


def _picture(path: str, start: float | None, end: float | None, numbered: bool) -> Response:
    try:
        parts = hear.find_parts(path, start, end)["parts"] if numbered else None
        return Response(hear.picture(path, start, end, parts), media_type="image/png",
                        headers={"Cache-Control": "no-store"})
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(415, f"cannot read: {str(e)[:200]}")


@app.get("/file/{file_id}/picture")
def file_picture(file_id: int, start: float | None = None, end: float | None = None, numbered: bool = True):
    """A PNG of a sound, or of [start, end] seconds of it: waveform, level in dB, and a spectrogram (30 Hz to
    20 kHz on a logarithmic scale, brighter for louder). With `numbered`, the separate sounds found in it are
    marked along the top with the numbers /inside gives them."""
    with conn() as c:
        path = _sound(c, file_id, None)
    return _picture(path, start, end, numbered)


class PictureOf(BaseModel):
    path: str
    start: float | None = None
    end: float | None = None
    numbered: bool = True


@app.post("/picture")
def picture_of(r: PictureOf):
    """The same picture for any audio file on this computer."""
    with conn() as c:
        path = _sound(c, None, r.path)
    return _picture(path, r.start, r.end, r.numbered)


class Region(BaseModel):
    file_id: int
    start: float
    end: float


@app.post("/export-region")
def export_region(r: Region):
    with conn() as c:
        path = _on_disk(_file(c, r.file_id))
    try:
        return {"path": audio.export_region(r.file_id, path, r.start, r.end)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/file/{file_id}/reveal")
def reveal(file_id: int):
    with conn() as c:
        path = _on_disk(_file(c, file_id))
    desktop.reveal(path)
    return {"ok": True}


# --- collections ----------------------------------------------------------------

class NewCollection(BaseModel):
    name: str


@app.get("/collections")
def collections():
    with conn() as c:
        return searchmod.facets(c)["collections"]


@app.post("/collections")
def create_collection(body: NewCollection):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "name is empty")
    with conn() as c:
        c.execute("INSERT OR IGNORE INTO collections (name) VALUES (?)", (name,))
        c.commit()
        return dict(c.execute("SELECT id, name FROM collections WHERE name = ?", (name,)).fetchone())


@app.patch("/collections/{collection_id}")
def rename_collection(collection_id: int, body: NewCollection):
    name = body.name.strip()
    if collection_id == db.FAVORITES_ID or not name:
        raise HTTPException(400, "cannot rename")
    with conn() as c:
        if c.execute("SELECT 1 FROM collections WHERE name = ? AND id != ?", (name, collection_id)).fetchone():
            raise HTTPException(409, "a collection with that name exists")
        c.execute("UPDATE collections SET name = ? WHERE id = ?", (name, collection_id))
        c.commit()
    return {"ok": True}


@app.post("/collections/{collection_id}/mark-used")
def collection_mark_used(collection_id: int):
    """Record every sound in the collection as used in the project named after it."""
    with conn() as c:
        col = c.execute("SELECT name FROM collections WHERE id = ?", (collection_id,)).fetchone()
        if not col:
            raise HTTPException(404, "no such collection")
        ids = [r[0] for r in c.execute("SELECT file_id FROM collection_items WHERE collection_id = ?", (collection_id,))]
        return {"changed": curate.mark_used(c, ids, col["name"]) if ids else 0, "project": col["name"]}


@app.delete("/collections/{collection_id}")
def delete_collection(collection_id: int):
    if collection_id == db.FAVORITES_ID:
        raise HTTPException(400, "Favorites cannot be deleted")
    with conn() as c:
        c.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
        c.commit()
    return {"ok": True}


@app.get("/collections/{collection_id}/files")
def collection_files(collection_id: int, limit: int = 500, offset: int = 0):
    with conn() as c:
        return searchmod.search(c, "", searchmod.Filters(collection_id=collection_id, include_duplicates=True),
                                limit, offset)


@app.put("/collections/{collection_id}/files/{file_id}")
def collection_add(collection_id: int, file_id: int):
    with conn() as c:
        _file(c, file_id)
        if not c.execute("SELECT 1 FROM collections WHERE id = ?", (collection_id,)).fetchone():
            raise HTTPException(404, "no such collection")
        c.execute("INSERT OR IGNORE INTO collection_items (collection_id, file_id) VALUES (?,?)",
                  (collection_id, file_id))
        c.commit()
    return {"ok": True}


@app.delete("/collections/{collection_id}/files/{file_id}")
def collection_remove(collection_id: int, file_id: int):
    with conn() as c:
        c.execute("DELETE FROM collection_items WHERE collection_id = ? AND file_id = ?", (collection_id, file_id))
        c.commit()
    return {"ok": True}


# --- sources ----------------------------------------------------------------------

class SourcePatch(BaseModel):
    notes: str | None = None


@app.get("/sources")
def sources():
    with conn() as c:
        return searchmod.facets(c)["libraries"]


@app.patch("/sources/{source_id}")
def patch_source(source_id: int, body: SourcePatch):
    fields = body.model_dump(exclude_unset=True)
    with conn() as c:
        if not c.execute("SELECT 1 FROM sources WHERE id = ?", (source_id,)).fetchone():
            raise HTTPException(404, "no such source")
        for k, v in fields.items():
            if isinstance(v, str) and not v.strip():
                v = None
            c.execute(f"UPDATE sources SET {k} = ? WHERE id = ?", (v, source_id))  # k is a model field name
        c.commit()
    return {"ok": True, "updated": 1}


# --- curate: metadata, write-back, usage ----------------------------------------------

class MetadataPatch(BaseModel):
    ids: list[int]
    fields: dict[str, str | None]


@app.patch("/metadata")
def patch_metadata(body: MetadataPatch):
    """Edit metadata in the index for one or many files. Only the fields given are changed."""
    unknown = set(body.fields) - set(curate.EDITABLE)
    if unknown:
        raise HTTPException(400, f"not editable: {', '.join(sorted(unknown))}")
    with conn() as c:
        return {"updated": curate.edit_metadata(c, body.ids[:5000], body.fields)}


class WriteBack(BaseModel):
    ids: list[int]
    dry_run: bool = False


@app.post("/write-back")
def write_back(body: WriteBack):
    """Write the indexed metadata into the audio files themselves (WAV and FLAC)."""
    if len(body.ids) > 500:
        raise HTTPException(400, "at most 500 files per request")
    with conn() as c:
        return {"results": curate.write_back(c, body.ids, body.dry_run)}


class Usage(BaseModel):
    ids: list[int]
    project: str
    used: bool = True


@app.post("/usage")
def set_usage(body: Usage):
    """Record (or remove the record) that sounds were used in a project."""
    with conn() as c:
        try:
            return {"changed": curate.mark_used(c, body.ids, body.project, body.used)}
        except ValueError as e:
            raise HTTPException(400, str(e))


# --- scan / status ------------------------------------------------------------------

# "auto": the scan was started by the app's own look for new files, not by the user.
_scan = {"running": False, "phase": None, "root": None, "done": 0, "total": 0, "last": None, "error": None,
         "auto": False}
_scan_lock = threading.Lock()


def _run_scan():
    try:
        _scan["last"] = ingest.scan(progress=_scan.update)
        _scan["error"] = None
    except Exception as e:  # surfaced through /status
        _scan["error"] = str(e)
    finally:
        _scan.update(running=False, phase=None, root=None)
    # Sounds the scan brought in join sound matching without being asked, once sound matching has been built:
    # otherwise a new library is found by keywords only, and nothing says why.
    last = _scan["last"] or {}
    if not _scan["error"] and (last.get("new") or last.get("updated")):
        with conn() as c:
            built = vectors.active_model(c) is not None
        if built:
            _begin_embed()


@app.post("/scan")
def start_scan(auto: bool = False):
    with _scan_lock:
        if not _scan["running"]:
            _scan.update(running=True, phase="starting", done=0, total=0, auto=auto)
            threading.Thread(target=_run_scan, daemon=True).start()
        elif not auto:
            _scan["auto"] = False   # asked for while the app's own look is running: report it like any scan
    return _scan


WATCH_FIRST, WATCH_EVERY = 30, 300   # seconds


def start_watching():
    """Look through the library folders for new, changed and removed files without being asked: shortly after
    the start, then every few minutes. A look that finds nothing new only lists the folders (seconds for a
    large library); what it does find is indexed and, once sound matching is built, added to it. Started by
    `sfx serve` only, so a script that imports this module does not scan."""
    def loop():
        time.sleep(WATCH_FIRST)
        while True:
            if not _scan["running"]:
                start_scan(auto=True)
            time.sleep(WATCH_EVERY)
    threading.Thread(target=loop, daemon=True).start()


@app.get("/matching")
def matching():
    """Per library (source id): sounds in sound matching, waiting for it, and unreadable."""
    with conn() as c:
        return {"built": vectors.active_model(c) is not None, "libraries": vectors.coverage(c)}


_embed = {"running": False, "phase": None, "done": 0, "total": 0, "error": None}
_embed_stop = threading.Event()
_embed_again = threading.Event()   # sounds arrived while a build was running: it took its list before they did


def _run_embed():
    try:
        while True:
            _embed_again.clear()
            vectors.embed_all(progress=_embed.update, stop=_embed_stop)
            if _embed_stop.is_set() or not _embed_again.is_set():
                break
        _embed["error"] = None
    except Exception as e:  # surfaced through /status
        _embed["error"] = str(e)[:300]
    finally:
        _embed.update(running=False, phase=None)


def _begin_embed():
    with _scan_lock:
        if _embed["running"]:
            _embed_again.set()
        else:
            _embed_stop.clear()
            _embed.update(running=True, phase="starting", done=0, total=0, error=None)
            threading.Thread(target=_run_embed, daemon=True).start()


@app.post("/embed")
def start_embed(stop: bool = False):
    """Listen to every sound that has not been listened to yet, so it can be found by meaning and sorted by its
    measured properties (what `sfx embed` does). Runs in the background; `stop=true` ends it after the files in
    hand, and starting again carries on from there. The first run downloads the model (about 800 MB)."""
    if stop:
        _embed_stop.set()
    else:
        _begin_embed()
    return _embed


@app.get("/whoami")
def whoami():
    """The user this backend runs as. The app asks before using a backend it did not start: one that
    belongs to another user account (left open behind fast user switching) is not this user's library, and
    one started by an earlier version of the app (`app`) is stopped (`pid`) and replaced."""
    return {"user": desktop.user(), "pid": os.getpid(), "app": os.environ.get("SFX_APP_VERSION", "")}


# The counts /status reports walk large tables. On a disk that has just been started, with the vectors being
# read at the same time, that can take a minute, and the window asks for /status twice a second. So the counts
# are taken in the background and /status answers at once with the latest ones (zeros until the first are in).
_counts = {"files": 0, "roots": [], "emb": {"model": None, "embedded": 0, "total": 0},
           "features": {"measured": 0, "total": 0}, "suggestions": 0, "collections": "", "counted": False}
_counting = threading.Lock()
_counted_at = 0.0


def _count():
    global _counted_at
    try:
        with conn() as c:
            fresh = {
                "files": c.execute("SELECT count(*) FROM files WHERE missing = 0").fetchone()[0],
                "roots": [dict(r) for r in c.execute(
                    "SELECT r.id, r.path, s.name AS source FROM roots r JOIN sources s ON s.id = r.source_id ORDER BY r.path")],
                "emb": vectors.counts(c),
                "features": features.counts(c),
                "suggestions": c.execute("SELECT count(*) FROM suggestions WHERE state IN ('new', 'applied')").fetchone()[0],
                # Changes whenever a collection is added, renamed, removed, filled or emptied, by the window or by anything else.
                "collections": "|".join(f"{r[0]}:{r[1]}:{r[2]}" for r in c.execute(
                    """SELECT c.id, c.name, (SELECT count(*) FROM collection_items i WHERE i.collection_id = c.id)
                       FROM collections c ORDER BY c.id""")),
                "counted": True,
            }
        _counts.update(fresh)
    except Exception:
        pass   # the next round tries again
    finally:
        _counted_at = time.monotonic()
        _counting.release()


@app.get("/status")
def status():
    if time.monotonic() - _counted_at > (2 if _counts["counted"] else 0.5) and _counting.acquire(blocking=False):
        threading.Thread(target=_count, daemon=True).start()
    n, roots, emb, measured, waiting = (_counts["files"], _counts["roots"], dict(_counts["emb"]),
                                        _counts["features"], _counts["suggestions"])
    with conn() as c:
        _semantic(c)
    emb.update(ready=qmodel.model is not None and len(vindex) > 0, loading=qmodel.loading or vindex.loading, error=qmodel.error,
               read=vindex.progress[0], to_read=vindex.progress[1])   # vectors read so far, while they load
    # "api" goes up when a route gains something a client depends on (4: /search takes `meaning`; 5: /chat, /files; 6: saved chats; 7: chat search, /activity;
    # 8: sort and pitch filters, /similar-file, /pick-file, suggestions; 9: /judged, /search takes `like` and `unlike`).
    return {"api": 9, "files": n, "roots": roots, "scan": _scan, "embed": _embed, "db": str(config.DB_PATH), "drag_icon": audio.drag_icon(),
            "embeddings": emb, "features": measured, "suggestions": waiting, "collections": _counts["collections"],
            "counted": _counts["counted"]}


# --- suggested details ----------------------------------------------------------

@app.get("/suggestions")
def suggestions(basis: str | None = None, state: str = "new", limit: int = 200, offset: int = 0):
    """Suggested category, description and keywords for files that came without them (see suggest.py)."""
    with conn() as c:
        return {"summary": suggest.summary(c),
                "rows": suggest.listing(c, basis or None, state, max(1, min(limit, 1000)), max(0, offset))}


class SuggestionPick(BaseModel):
    ids: list[int] | None = None
    basis: str | None = None
    min_score: float | None = None


@app.post("/suggestions/apply")
def suggestions_apply(body: SuggestionPick):
    """Fill the empty fields of the chosen files from their suggestions. Marked as suggested until edited."""
    with conn() as c:
        return {"changed": suggest.apply(c, body.basis, body.min_score, body.ids)}


@app.post("/suggestions/undo")
def suggestions_undo(body: SuggestionPick):
    with conn() as c:
        return {"changed": suggest.undo(c, body.ids)}


@app.post("/suggestions/reject")
def suggestions_reject(body: SuggestionPick):
    with conn() as c:
        return {"changed": suggest.reject(c, body.ids or [])}


class NewRoot(BaseModel):
    path: str
    name: str | None = None


@app.post("/roots")
def add_root(body: NewRoot):
    with conn() as c:
        try:
            return {"id": ingest.add_root(c, body.path, body.name)}
        except ValueError as e:
            raise HTTPException(400, str(e))


app.include_router(assistant.router)

if config.UI_DIST.is_dir():
    app.mount("/", StaticFiles(directory=config.UI_DIST, html=True), name="ui")
