"""Builds the result of spotting as a SoundCraft session, by running SoundCraft's own commands.

Layout: the video first, a marker per cue, then tracks for ambiences,
hard effects and foley, with cues of one kind that overlap on separate tracks. Each cue's top candidate
is on the track's main playlist and the alternates are on further playlists ("Alt 2", "Alt 3", ...),
so they are auditioned by switching the track's playlist.

SoundCraft gives each imported clip an id that later commands (trim, fade, loop) need, so the session
is built by talking to SoundCraft and reading its replies, one of two ways:

- `Headless`: `soundcraft-cli mcp`, no window; the session is saved as a .scraft file.
- `Live`: the control port of a running app (`soundcraft --control PORT`); the session appears in it.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

TRACKS = [("ambience", "Ambience"), ("hard_effect", "Effects"), ("foley", "Foley")]
EFFECT_ROOM = 10.0   # an effect's clip shows at most this much of the sound, or the cue's length if longer
IMPORTS = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".m4a", ".caf"}
# frame rate -> the name SoundCraft's Session setup uses (drop-frame is chosen from the start timecode)
FRAME_RATES = {23.976: "23.976", 24.0: "24", 25.0: "25", 29.97: "29.97", 30.0: "30", 50.0: "50", 59.94: "59.94",
               60.0: "60"}
SESSION_FOLDER = "soundcraft"   # inside the spotting folder: SoundCraft keeps copies of the audio beside the session


class SoundCraftError(Exception):
    pass


def _take_length(cand: dict) -> float:
    if cand.get("excerpt"):
        return cand["excerpt"][1] - cand["excerpt"][0]
    return float(cand.get("duration") or 0.0)


def item_length(cue: dict, first: float) -> tuple[float, float]:
    """How long a cue's clip is on the timeline, and its fade length, given its top candidate's length.

    An ambience covers the cue; an effect shows the sound itself, up to EFFECT_ROOM or the cue's length.
    """
    wanted = cue["end"] - cue["start"]
    if cue["kind"] == "ambience":
        length = wanted if wanted >= 1 else first
    else:
        length = min(first, max(wanted, EFFECT_ROOM)) if first > 0 else max(wanted, 1.0)
    length = max(length, 0.1)
    return length, (min(0.5, length / 4) if cue["kind"] == "ambience" else 0.01)


def find_cli() -> str | None:
    """`soundcraft-cli`: SFX_SOUNDCRAFT_CLI, else on PATH, else in the usual install folders."""
    given = os.environ.get("SFX_SOUNDCRAFT_CLI")
    if given:
        return given if os.path.isfile(given) else None
    found = shutil.which("soundcraft-cli")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")   # where SoundCraft's Windows installer puts it
    windows = [Path(local) / "Programs" / "ArtCraft" / "SoundCraft"] if local else []
    for folder in ("/usr/local/bin", "/usr/bin", "/opt/homebrew/bin", "~/.cargo/bin", "~/.local/bin", "~/bin", *windows):
        p = Path(folder).expanduser() / ("soundcraft-cli.exe" if windows else "soundcraft-cli")
        if p.is_file():
            return str(p)
    return None


def app_program(path: str) -> str | None:
    """The program to run for a chosen SoundCraft: the file itself, or the one inside a Mac .app."""
    p = Path(path).expanduser()
    if p.suffix == ".app" and p.is_dir():
        inside = [x for x in (p / "Contents" / "MacOS").glob("*") if x.is_file()]
        named = [x for x in inside if x.name.lower() == "soundcraft"]
        p = (named or inside or [p])[0]
    return str(p) if p.is_file() and os.access(p, os.X_OK) else None


def find_app(chosen: str | None = None) -> str | None:
    """The SoundCraft app itself: the one the user chose, else SFX_SOUNDCRAFT_APP, else where its installers
    put it (Applications on a Mac, ArtCraft's folder on Windows, PATH or an AppImage on Linux)."""
    for given in (chosen, os.environ.get("SFX_SOUNDCRAFT_APP")):
        if given and app_program(given):
            return app_program(given)
    local = os.environ.get("LOCALAPPDATA")
    places = ["/Applications/SoundCraft.app", "~/Applications/SoundCraft.app"]
    if local:
        places += [str(Path(local) / "Programs" / "ArtCraft" / "SoundCraft" / name)
                   for name in ("soundcraft.exe", "SoundCraft.exe")]
    places += [shutil.which("soundcraft") or "", "/usr/bin/soundcraft", "/usr/local/bin/soundcraft", "~/.local/bin/soundcraft"]
    for folder in ("~/Applications", "~", "~/Downloads", "~/Desktop"):
        places += sorted((str(x) for x in Path(folder).expanduser().glob("[sS]ound[cC]raft*.AppImage")), reverse=True)
    for place in places:
        if place and app_program(place):
            return app_program(place)
    return None


class Headless:
    """SoundCraft without a window: `soundcraft-cli mcp`, limited to the folders it is given."""

    def __init__(self, cli: str, read: list[Path], write: Path):
        args = [cli, "mcp", "--automation-write-root", str(write)]
        for folder in read:
            args += ["--automation-read-root", str(folder)]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8")
        self.n = 0
        self._call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                  "clientInfo": {"name": "sfx", "version": "1"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg: dict) -> None:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise SoundCraftError(f"soundcraft-cli stopped: {e}") from e

    def _call(self, method: str, params: dict) -> dict:
        self.n += 1
        self._send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SoundCraftError("soundcraft-cli closed before answering")
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if reply.get("id") == self.n:
                if "error" in reply:
                    raise SoundCraftError(str(reply["error"].get("message", reply["error"])))
                return reply.get("result") or {}

    def run(self, command: str, params: dict | None = None) -> dict:
        result = self._call("tools/call", {"name": "execute", "arguments": {"command": command, "params": params or {}}})
        text = "".join(c.get("text", "") for c in result.get("content", []))
        if result.get("isError"):
            raise SoundCraftError(f"{command}: {text.strip()}")
        try:
            return json.loads(text) if text.strip() else {}
        except ValueError:
            return {}

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


class Live:
    """A running SoundCraft, through its control port (newline-delimited JSON on 127.0.0.1)."""

    def __init__(self, port: int):
        try:
            self.sock = socket.create_connection(("127.0.0.1", port), timeout=120)
        except OSError as e:
            raise SoundCraftError(f"no SoundCraft control port on 127.0.0.1:{port} "
                                  f"(start the app with `soundcraft --control {port}`): {e}") from e
        self.file = self.sock.makefile("rw", encoding="utf-8", newline="\n")
        self.n = 0

    def _call(self, method: str, params: dict) -> dict:
        self.n += 1
        self.file.write(json.dumps({"id": self.n, "method": method, "params": params}) + "\n")
        self.file.flush()
        line = self.file.readline()
        if not line:
            raise SoundCraftError("SoundCraft closed the control connection")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise SoundCraftError(str(reply.get("error")))
        return reply.get("result") or {}

    def run(self, command: str, params: dict | None = None) -> dict:
        try:
            return self._call("engine.execute", {"command": command, "params": params or {}})
        except SoundCraftError as e:
            raise SoundCraftError(f"{command}: {e}") from e

    def is_empty(self) -> bool:
        return not self._call("session.inspect", {"detail": "summary"}).get("tracks")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _source(cand: dict) -> str | None:
    p = cand.get("candidate_file") or cand.get("path")
    return p if p and os.path.splitext(p)[1].lower() in IMPORTS and os.path.isfile(p) else None


def lanes(sheet: dict, kind: str) -> list[list[tuple[dict, float, float]]]:
    """The cues of one kind as tracks of (cue, length, fade): a cue goes on the first track that is free."""
    out: list[list[tuple[dict, float, float]]] = []
    ends: list[float] = []
    for c in sheet["cues"]:
        cands = [k for k in c["candidates"] if _source(k)]
        if c["kind"] != kind or not cands:
            continue
        length, fade = item_length(c, _take_length(cands[0]))
        n = next((i for i, end in enumerate(ends) if end <= c["start"]), None)
        if n is None:
            out.append([])
            ends.append(0.0)
            n = len(out) - 1
        out[n].append((c, length, fade))
        ends[n] = c["start"] + length
    return out


def read_folders(sheet: dict, out: Path) -> list[Path]:
    """The folders a headless SoundCraft has to be allowed to read: the video's and the candidates'."""
    files = [sheet["video"]] + [p for c in sheet["cues"] for p in (_source(k) for k in c["candidates"]) if p]
    return sorted({Path(f).resolve().parent for f in files} | {out.resolve()})


def _place(sc, track: str, cue: dict, cand: dict, length: float, fade: float, rate: int) -> None:
    """One candidate on the track's current playlist: at the cue, cut to the item's length, faded."""
    start = float(cue["start"])
    have = _take_length(cand)
    # A whole file used for an ambience starts where it matched; an excerpt already does.
    offset = 0.0
    if cue["kind"] == "ambience" and not cand.get("excerpt") and cand.get("match_start"):
        offset = min(float(cand["match_start"]), max(0.0, have - length), start)
    made = sc.run("file.import_audio", {"path": _source(cand), "track": track, "at": {"seconds": start - offset},
                                        "new_tracks": False})
    clip, source = made["imported"][0]["clip"], made["imported"][0]["source"]
    have = made["imported"][0]["frames"] / rate - offset
    name = " ".join(f"{cue['id']:03d} {cand['rank']} {os.path.splitext(cand['name'])[0]}".split())
    sc.run("clip.rename", {"clip": clip, "name": name})
    trim = {}
    if offset > 0:
        trim["start"] = {"seconds": start}
    if have > length + 0.001:
        trim["end"] = {"seconds": start + length}
    last = clip   # the clip the fade out goes on: the last repeat when the sound is looped
    if trim:
        sc.run("edit.trim_clip", {"clip": clip, **trim})
    elif cue["kind"] == "ambience" and 0 < have < length - 0.001:
        sc.run("clip.loop", {"clips": [clip], "length": int(round(length * rate))})   # a short ambience repeats
        first = int(round(start * rate))
        repeats = [c for c in sc.run("track.inspect", {"track": track}).get("clips", [])
                   if c.get("source") == source and c.get("id") != clip and first < c.get("start", -1) < first + length * rate]
        for c in repeats:
            sc.run("clip.rename", {"clip": c["id"], "name": name})
        if repeats:
            last = max(repeats, key=lambda c: c["start"])["id"]
            have = min(c["length"] for c in repeats + [{"length": have * rate}]) / rate
    frames = int(round(min(fade, min(have, length) / 2) * rate))
    if frames > 0:
        sc.run("edit.fades_create", {"clip": clip, "side": "in", "length": frames})
        sc.run("edit.fades_create", {"clip": last, "side": "out", "length": frames})


def build(sc, sheet: dict, log=lambda s: None) -> list[str]:
    """Runs the commands that make the session in `sc` (a new, empty session). Returns what went wrong.

    A step that fails is noted and skipped, so one unreadable file or an unsupported movie leaves the
    rest of the session in place.
    """
    problems: list[str] = []

    def attempt(what: str, command: str, params: dict) -> dict | None:
        try:
            return sc.run(command, params)
        except SoundCraftError as e:
            problems.append(f"{what}: {e}")
            return None

    made = sc.run("session.new", {"name": Path(sheet["video"]).stem or "Spotting"})
    rate = int(made.get("sample_rate") or 48000)
    sc.run("edit.mode", {"mode": "slip"})   # trims must not move the neighbouring clips

    fps, tc0 = sheet["fps"], sheet["start_timecode"]
    name = next((v for k, v in FRAME_RATES.items() if abs(k - fps) < 0.01), None)
    if name:
        if ";" in tc0 and name in ("29.97", "59.94"):
            name += " Drop"
        attempt("frame rate", "setup.session", {"frame_rate": name})
    if tc0.replace(";", ":") != "00:00:00:00":
        attempt("start timecode", "setup.session", {"timecode_start": f"timecode:{tc0}"})

    if attempt("video", "file.import_video", {"path": sheet["video"], "at": 0}) is not None:
        log("  video on the Video track")
    for c in sheet["cues"]:
        attempt(f"marker {c['id']}", "markers.add", {"name": f"{c['id']:03d} {c['title']}", "at": {"seconds": c["start"]}})

    placed = 0
    for kind, label in TRACKS:
        for n, lane in enumerate(lanes(sheet, kind), 1):
            track = f"{label} {n}"
            sc.run("track.new", {"kind": "audio", "format": "stereo", "name": track})
            deepest = max(len([k for k in c["candidates"] if _source(k)]) for c, _, _ in lane)
            for rank in range(deepest):
                if rank and attempt(f"{track} playlist {rank + 1}", "track.playlist_new",
                                    {"track": track, "name": f"Alt {rank + 1}"}) is None:
                    break
                for c, length, fade in lane:
                    cands = [k for k in c["candidates"] if _source(k)]
                    if rank < len(cands):
                        try:
                            _place(sc, track, c, cands[rank], length, fade, rate)
                            placed += 1
                        except (SoundCraftError, KeyError, IndexError) as e:
                            problems.append(f"cue {c['id']} candidate {cands[rank]['rank']}: {e}")
            if deepest > 1:
                attempt(f"{track} main playlist", "track.playlist_select", {"track": track, "index": 0})
    log(f"  {placed} sounds placed")
    return problems


def write(sheet: dict, out: Path, cli: str | None = None, log=lambda s: None) -> Path | None:
    """Saves the cue sheet as `<out>/soundcraft/spotting.scraft`. None when soundcraft-cli is not installed."""
    cli = cli or find_cli()
    if not cli:
        return None
    folder = out / SESSION_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "spotting.scraft"
    sc = Headless(cli, read_folders(sheet, out), folder)
    try:
        problems = build(sc, sheet, log)
        sc.run("session.save_as", {"path": str(path), "replace": True})
    finally:
        sc.close()
    for p in problems:
        log(f"  skipped: {p}")
    return path


def send(sheet: dict, port: int, log=lambda s: None) -> list[str]:
    """Builds the session in a running SoundCraft. Refuses when its open session already has tracks."""
    sc = Live(port)
    try:
        if not sc.is_empty():
            raise SoundCraftError("the session open in SoundCraft has tracks; close it or start a new one first, "
                                  "so nothing of yours is replaced")
        return build(sc, sheet, log)
    finally:
        sc.close()


def session_path(out: Path) -> Path:
    return out / SESSION_FOLDER / "spotting.scraft"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _started(app: str, wait: float) -> Live:
    """SoundCraft, started with its control port and ready for commands."""
    import time

    port = _free_port()
    proc = subprocess.Popen([app, "--control", str(port)], **_quiet(), **_apart())
    deadline = time.time() + wait
    while True:
        if proc.poll() is not None:
            raise SoundCraftError("SoundCraft closed before it was ready. Open it once by hand to check that it starts.")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return Live(port)
        except (OSError, SoundCraftError):
            if time.time() > deadline:
                raise SoundCraftError(f"SoundCraft did not answer within {wait:.0f} seconds of being started.")
            time.sleep(0.5)


def _quiet() -> dict:
    return {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}


def _apart() -> dict:
    return {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}


def open_in_app(sheet: dict, out: Path, app: str, log=lambda s: None, wait: float = 90.0) -> tuple[Path, list[str]]:
    """Opens the spotting session in the SoundCraft app, which stays open afterwards.

    A session file that is already there (and newer than the cue sheet) is simply opened. Otherwise the app is
    started with its control port, the session is built in it while the user watches, and saved: this needs
    no soundcraft-cli, which SoundCraft's Mac download does not include.
    """
    path = session_path(out)
    sheet_file = out / "cue_sheet.json"
    if path.is_file() and (not sheet_file.is_file() or path.stat().st_mtime >= sheet_file.stat().st_mtime):
        subprocess.Popen([app, str(path)], **_quiet(), **_apart())
        return path, []
    sc = _started(app, wait)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        problems = build(sc, sheet, log)
        sc.run("session.save_as", {"path": str(path), "replace": True})
    finally:
        sc.close()
    return path, problems


def build_layers(sc, layers: list[dict]) -> list[str]:
    """Sounds meant to play together ({"path", "name", "db"}) as a new session in `sc`: a track each from the start,
    at its level, shorter beds repeated to the length of the longest and hits there once (audio.BED). Returns what
    went wrong."""
    from .audio import BED

    problems: list[str] = []
    rate = int(sc.run("session.new", {"name": "Layers"}).get("sample_rate") or 48000)
    placed = []
    for n, x in enumerate(layers, 1):
        track = f"{n} {os.path.splitext(x['name'])[0]}"[:60]
        try:
            sc.run("track.new", {"kind": "audio", "format": "stereo", "name": track})
            made = sc.run("file.import_audio", {"path": x["path"], "track": track, "at": {"seconds": 0}, "new_tracks": False})
            placed.append((track, made["imported"][0]["clip"], made["imported"][0]["frames"]))
            if x["db"]:
                sc.run("mix.volume", {"track": track, "db": round(x["db"], 1)})
        except (SoundCraftError, KeyError, IndexError) as e:
            problems.append(f"{x['name']}: {e}")
    longest = max((frames for *_, frames in placed), default=0)
    for track, clip, frames in placed:
        if BED * rate <= frames < longest - rate // 100:
            try:
                sc.run("clip.loop", {"clips": [clip], "length": longest})
            except SoundCraftError as e:
                problems.append(f"{track}: {e}")
    return problems


def open_layers(layers: list[dict], folder: Path, app: str, wait: float = 90.0) -> tuple[Path, list[str]]:
    """Starts the SoundCraft app with these layers as a new session, saved in a folder of its own."""
    import time

    path = folder / time.strftime("%Y-%m-%d %H.%M.%S") / "Layers.scraft"
    sc = _started(app, wait)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        problems = build_layers(sc, layers)
        sc.run("session.save_as", {"path": str(path), "replace": True})
    finally:
        sc.close()
    return path, problems
