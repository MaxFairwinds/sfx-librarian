"""Writes the result of spotting as a REAPER project (.rpp, a plain text file).

Layout: the video on the first track, then tracks for ambiences, hard effects and foley. Each cue is
one item at its start time holding every candidate as a take, the top candidate active, so the
alternates are auditioned by switching takes. Cues of one kind that overlap go on separate tracks.
"""
from __future__ import annotations

import os
from pathlib import Path

TRACKS = [("ambience", "Ambience"), ("hard_effect", "Effects"), ("foley", "Foley")]
SOURCE = {".wav": "WAVE", ".aif": "WAVE", ".aiff": "WAVE", ".w64": "WAVE", ".flac": "FLAC", ".mp3": "MP3",
          ".ogg": "VORBIS"}
# frame rate -> (ruler preset, whole frames per second, fractional-rate flag) as REAPER stores them
FRAME_RATES = {23.976: (0, 24, 2), 24.0: (1, 24, 0), 25.0: (2, 25, 0), 29.97: (4, 30, 2), 30.0: (5, 30, 0),
               48.0: (7, 48, 0), 50.0: (8, 50, 0), 60.0: (9, 60, 0)}
EFFECT_ROOM = 10.0   # an effect's item shows at most this much of the sound, or the cue's length if longer


def quote(s: str) -> str:
    """A string as REAPER writes it: in double quotes, or other quotes when it contains those."""
    s = " ".join(str(s).split())
    if '"' not in s:
        return f'"{s}"'
    if "'" not in s:
        return f"'{s}'"
    return "`" + s.replace("`", "'") + "`"


def _num(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".") or "0"


def _file(path: str, base: Path) -> str:
    """Relative to the project's folder when inside it, so the folder can be moved as a whole."""
    try:
        return str(Path(path).resolve().relative_to(base.resolve()))
    except ValueError:
        return path


def _take_length(cand: dict) -> float:
    if cand.get("excerpt"):
        return cand["excerpt"][1] - cand["excerpt"][0]
    return float(cand.get("duration") or 0.0)


def item_length(cue: dict, first: float) -> tuple[float, float]:
    """How long a cue's item is on the timeline, and its fade length, given its top candidate's length.

    An ambience covers the cue; an effect shows the sound itself, up to EFFECT_ROOM or the cue's length.
    """
    wanted = cue["end"] - cue["start"]
    if cue["kind"] == "ambience":
        length = wanted if wanted >= 1 else first
    else:
        length = min(first, max(wanted, EFFECT_ROOM)) if first > 0 else max(wanted, 1.0)
    length = max(length, 0.1)
    return length, (min(0.5, length / 4) if cue["kind"] == "ambience" else 0.01)


def _item(cue: dict, base: Path) -> tuple[float, list[str]] | None:
    takes = [(k, k.get("candidate_file") or k.get("path")) for k in cue["candidates"]]
    takes = [(k, p) for k, p in takes if p and os.path.splitext(p)[1].lower() in SOURCE]
    if not takes:
        return None
    length, fade = item_length(cue, _take_length(takes[0][0]))
    out = ["<ITEM", f"POSITION {_num(cue['start'])}", f"LENGTH {_num(length)}",
           f"LOOP {1 if cue['kind'] == 'ambience' else 0}",   # a short ambience repeats to cover the cue
           f"FADEIN 1 {_num(fade)} 0 1 0 0 0", f"FADEOUT 1 {_num(fade)} 0 1 0 0 0"]
    for n, (k, p) in enumerate(takes):
        if n:
            out.append("TAKE")
        # A whole file copied for an ambience starts where it matched; an excerpt already does.
        offset = 0.0
        if cue["kind"] == "ambience" and not k.get("excerpt") and k.get("match_start"):
            offset = min(float(k["match_start"]), max(0.0, _take_length(k) - length))
        out += [f"NAME {quote(str(k['rank']) + ' ' + os.path.splitext(k['name'])[0])}", f"SOFFS {_num(offset)}",
                f"<SOURCE {SOURCE[os.path.splitext(p)[1].lower()]}", f"FILE {quote(_file(p, base))}", ">"]
    out.append(">")
    return length, out


def project(sheet: dict, base: Path) -> str:
    """The .rpp text for a cue sheet (the same structure as cue_sheet.json). `base` is the folder it is saved in."""
    fps, tc0 = sheet["fps"], sheet["start_timecode"]
    lines = ['<REAPER_PROJECT 0.1 "7.0"', "TEMPO 120 4 4"]
    rate = next((v for k, v in FRAME_RATES.items() if abs(k - fps) < 0.01), None)
    if rate:
        lines.append(f"TIMEMODE 5 {rate[0]} -1 {rate[1]} {rate[2]} 0 -1")   # ruler in hours:minutes:seconds:frames
    h, m, s, f = (int(p) for p in tc0.replace(";", ":").split(":"))
    start_frames = ((h * 60 + m) * 60 + s) * int(round(fps)) + f
    if start_frames:
        lines.append(f"PROJOFFS {_num(start_frames / fps)} 0 0")   # the ruler starts at the video's timecode
    for c in sheet["cues"]:
        lines.append(f"MARKER {c['id']} {_num(c['start'])} {quote('%03d %s' % (c['id'], c['title']))} 0")

    video = sheet["video"]
    lines += ["<TRACK", f"NAME {quote('Video')}", "<ITEM", "POSITION 0", f"LENGTH {_num(sheet['duration'])}", "LOOP 0",
              f"NAME {quote(os.path.basename(video))}", "SOFFS 0", "<SOURCE VIDEO", f"FILE {quote(_file(video, base))}",
              ">", ">", ">"]

    for kind, label in TRACKS:
        lanes: list[tuple[float, list[str]]] = []   # per track: where its last item ends, and its items
        for c in sheet["cues"]:
            made = _item(c, base) if c["kind"] == kind else None
            if made is None:
                continue
            length, item = made
            lane = next((n for n, (end, _) in enumerate(lanes) if end <= c["start"]), None)
            if lane is None:
                lanes.append((0.0, []))
                lane = len(lanes) - 1
            lanes[lane] = (c["start"] + length, lanes[lane][1] + item)
        for n, (_, items) in enumerate(lanes or [(0.0, [])], 1):
            lines += ["<TRACK", f"NAME {quote(f'{label} {n}')}", *items, ">"]
    lines.append(">")

    out, depth = [], 0
    for line in lines:
        if line == ">":
            depth -= 1
        out.append("  " * depth + line)
        if line.startswith("<"):
            depth += 1
    return "\n".join(out) + "\n"
