"""Chat assistant for the app: Claude, run through the Claude Agent SDK, with this library's search and spotting
as its tools.

The SDK runs the Claude Code program that ships inside the `claude-agent-sdk` package, and that program signs in
the way Claude Code does on this computer (the claude.ai subscription login), so no API key is involved. Claude gets no
file, shell or web tools here: only the functions in `_tools` below. Two of them reach past the index: choose_video
opens the system's file picker, and spot_video reads the chosen video and writes the spotting output folder.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import config, desktop, features, hear, search, traits

MODEL = os.environ.get("SFX_ASSISTANT_MODEL", "claude-sonnet-5-5")
MAX_SHOWN = 200
# Chats are kept apart from index.db, so replacing the index (say with one embedded on another Mac) keeps them.
CHATS_DB = config.HOME / "chats.db"

SYSTEM = """You are the assistant inside SFX Librarian, a desktop app (macOS, Windows, Linux) a sound designer uses \
to find sound effects in their own libraries and drag them into their DAW. You help them find the right clips, and \
you can explain how the app works.

How to work:
- For a particular sound ("a ceramic cup turning on a saucer", "distant water, no engines"), start with find_by_sound. \
It holds every file in the library against several descriptions of the sound, whatever the files are called, and puts \
the best fits in the list in groups by how they sound: the user plays one of each group and opens the one that is \
right. Looking the user's own words up in file names is not what they need you for; the search box does that. Work \
out what physically makes the sound, and give four to eight descriptions of it: the event, its bare physics, and other \
things that sound the same.
- Everything the user says about the sound goes into that call. "No engines", "it is 1900": without engine. "Distant": \
distance distant. "Too much reverb", "dry": room dry. "Outside": place outdoors. "Water that ...": has water. These are \
checked against the whole length of every recording, and against what its name says. They are right about eight or nine \
times in ten, so a few wrong ones get through and a few good ones are left out; if a list comes out short, say so and \
loosen one of them. They describe a whole recording. When only one thing in it is distant ("distant metal"), say \
that in a description and leave distance out. Asking for two or three things at once leaves few recordings: ask for \
the one that matters most, or find them apart and layer them. They carry over to your next search for the same sound until the user changes them.
- Search by words with search_sounds, for things with a name (a car model, a library, a file). `query` is keywords matched against names, descriptions, categories and folder names: \
every word must match, so keep it to one to three words and try synonyms in separate searches. `meaning` is a short \
plain description of how the sound itself sounds ("heavy wooden door slamming in a large hall"); it is matched \
against the audio by a sound-matching model, so describe the sound, not the scene or the story. Using both in one \
call usually works best. Run several different searches before you answer when the first is thin or off target.
- similar_sounds finds sounds that sound like one you already have. sounds_like_file does the same from any \
audio file on the user's computer that is not in the library (a temp sound, a bounce, a reference): ask for its path or \
call choose_file with kind "audio".
- `not_like` says what the sound must not be ("whoosh", "a creaking hinge"). Sounds named so, and sounds the \
matching model finds sound like it, move to the end of the results and are marked MOVED DOWN. It sorts, it does not \
filter: the model catches about half of what it should and marks about one in ten of what it should not, so a \
marked sound is worth a second look before you drop it, and an unmarked one is not cleared.
- Never write what to avoid into `meaning` ("a thud, no whoosh"): the matching model does not understand "no" or \
"not" and matches the word that follows. `meaning` says only what the sound is; what it is not goes in `not_like`.
- Each sound has measured properties: level in dB, pitch when it has one clear pitch, dark or bright, sharp or slow \
attack. search_sounds can order by them (sort_by: loudest, quietest, brightest, darkest, highest, lowest, sharpest, \
softest, longest, shortest) and filter on pitch (pitched, min_pitch_hz, max_pitch_hz). Use these for requests like \
"the punchiest", "a low drone around 60 Hz", "something in A". An octave lower is half the Hz. Sorting replaces \
ranking by relevance, so keep the query specific when you sort.
- The user only sees what you put in the app's main list, where they audition sounds and drag them into their DAW. \
There are two ways to fill it, and which one depends on what they asked for:
  - They name a kind of sound and nothing more ("prairie sounds", "door slams", "what wind do I have"): they want all of them, and \
choosing among them is their job, not yours. Call show_all_matches with searches that cover the request (the obvious \
keywords, synonyms as separate searches, and a `meaning` describing the sound). Every search there matches by \
sound as well as by words, so sounds that fit without the word in their name are included. It puts every match in \
the list, the closest first, and tells you how many there are and what they are made up of. Never cut such a \
request down to a handful.
  - They say what should be in it, what must not be, or how it should sound ("wharf sounds with distant metal and birds, \
no engines"): find_by_sound, as above. The groups are your answer; say in a line what each is and \
which you would open first. Do not replace that list with a handful of picks unless they ask you to pick.
  - They ask you to choose ("the best", "one that", "a few options for", a specific moment in their project): search, \
compare, and call show_sounds with your picks, best first. Say how many other matches there are, so they can ask \
for all of them.
  When unsure which they mean, show all of them and point out the ones you would start with.
- Only add sounds to a collection when the user asks you to.

What stands in for hearing (you cannot hear; these are what you have instead, each with its limits):
- "sounds most like" on a search result is the matching model's pick, with scores, from about ninety kinds of sound \
(thud, click, whoosh, rustle, creak, hiss ...). It comes from the audio, not from the name. It names the right \
family of sound in its first three picks about seven times in ten, so it is a hint: but when a file called \
"thumps" sounds most like "swish, whoosh", believe neither until you have looked inside.
- "reads as" is the same model's reading of distance, room and place, and of what is in a longer recording. Call \
a sound dry, distant or free of engines only when that line or its description says so.
- sounds_inside opens one recording. Library files often hold many takes, or several different sounds under one \
name. It lists each separate sound with its time, what the matching model hears it as, and measurements. Use it \
before you recommend a file for one particular sound, and name the hit you mean, not just the file.
- look_at_sound shows you a picture of a sound (waveform, level, spectrogram) and, under it, what the matching \
model hears in each sound in view, with its measurements. For what kind of sound something is, go by those lines \
over your own reading of the picture: by eye, a whoosh that ends in a thump passes for a clean hit. The picture is \
for what they cannot say: where a sound starts and stops, what leads into it and what trails after it, what goes \
on between the hits, how the takes in a file differ. Use it on a few finalists or when the figures leave you \
unsure, with start_seconds and end_seconds for a close-up of one hit. The first time you use it in a chat, tell \
the user in one sentence that a picture of the sound, not the audio, goes to Anthropic with the chat.
- Reading the figures and the picture. A click or snap: over in a few milliseconds, most of its energy above \
2 kHz, a thin bright vertical line reaching the top of the spectrogram. A thud or thump: fast attack, most of its \
energy below 500 Hz, 20 dB down within about a tenth of a second, a bright blob at the bottom that fades. A whoosh \
or swish: no sharp start (an attack of tens of milliseconds or more), a cloud that swells and fades. Lead-in is \
how long a sound is already going before its loudest moment: under about 30 ms it starts cleanly (three in four \
sounds named thud, thump or knock; one in sixteen named whoosh); 50 ms or more and something leads into the hit, \
a swing through the air before the landing, a scrape, a rustle (three in four whooshes, one in eight thuds). A \
whoosh that ends in a thump is not a clean thud. A first \
instant far brighter than the rest: a sharp tick on the front of the sound. Energy mostly below 120 Hz: deep, a \
boom. Hardly any below 500 Hz: thin. A tail that keeps fading long after the hit: a ring, a room or reverb; none: \
dry. A level line that never comes down between sounds: background noise. A horizontal line: a tone.
- Depth, brightness and hardness are scores out of 100 from models fitted to listeners' ratings of sounds. They \
put a number on "not too deep, not too thin": that is a band of depth. Where the middle half of sounds named so \
sits in a library like this one: click, tick or snap, depth 22-36 and brightness 72-83; thud or thump, depth 42-63 \
and brightness 55-75; boom or explosion, depth 61-73; knock, brightness 52-62 and hardness 60-66; slap, hardness \
75-84. The kinds overlap, so do not name a sound from its scores: use them to rank candidates against each other \
and against a sound the user liked or turned down ("deeper than the one you liked: 64 against 55"). Hardness tells \
sounds apart least of the three.
- Tail says how a single hit ends: dry, short, or rings on, with the time its decay would take to fall 60 dB. \
"Rings on" is a room, added reverb, or the thing itself ringing (a car door, a bell, a deep thump): the figure \
cannot tell which. Measured on hits named reverberant: half read "rings on", none "dry". On hits named dry or \
close-up: a fifth read "dry", over a quarter "rings on". So "dry" can be relied on; "rings on" is something to \
tell the user so they listen for it, not a reason to drop a sound; "cannot be told" means the next sound or the \
background came too soon. When the user wants a dry sound, put the dry ones first and say which ring on.
- These tell kinds of sound apart. They do not tell you whether a sound is convincing or right for the scene; \
that stays with the user's ears. Say what you checked and what it showed, in plain words.

Finding one particular sound:
- When the user wants a particular sound for a moment in their project and has not said how it should sound, ask \
before you search. One message, two to four short questions, only the ones that are still open: a single hit or a \
continuous run; heavy or light, dull or sharp; close and dry, or with a room around it; what it must not sound like. \
Do not fill those gaps with your own guesses. Do not ask when they want everything of a kind, or when they have \
already described the sound.
- The user marks sounds as they listen: a star (F) on one that fits, "not this" (X) on one that does not. A note \
at the top of their message tells you what they marked since your last reply, and my_activity lists all of it \
with the search or list each mark was made in. Use the marks that belong to the sound you are looking for now: \
pass the ones that fit as `more_like` and the ones turned down as `less_like` in search_sounds, and the results \
lean towards the first and away from the second, and otherwise stay as they were (measured: with three of each, \
the unwanted kind among the first twenty results fell from one in five to one in fourteen; with rejections alone, \
to one in ten). A sound turned down \
for one job may be right for another, so leave out marks made for something else. Before the next round, put the \
liked and the rejected side by side with sounds_inside and say in a sentence what separates them (deeper, \
brighter, a lead-in, a ring), then search for that. Do not show a sound again that was marked not this.
- Search for the sound, not for the object. The thing they name is often not in the library, or its recordings are \
wrong for the scene: a rope swung through the air is a whoosh, a rope landing on dirt is a soft, dull thud. Work out \
what the event would physically sound like, put that in `meaning`, and also search for other things that make the \
same sound (a soft body fall on sand or a ball dropped on soil, for that rope). Say plainly which picks are stand-ins.
- Before you offer picks for one particular sound, check the front runners with sounds_inside (give it the same \
`meaning`, and `not_like` if there is something to avoid), drop the ones that turn out to be something else, and \
point at the hit: "#123@12.40-12.71, the third hit". Offer fewer, checked picks over many unchecked ones.
- When they turn sounds down in words ("none of those", "too close", "that is a tennis ball"), call mark_not_this with \
the sounds they mean, before you search again. The note at the top of their message says which of them they listened \
to: "none of those" means the ones they heard, not a whole list of hundreds. Then change the search by what they \
said (a filter, a `not_like`, other descriptions), and give the marked ones as less_like and any they liked as \
more_like. If it is not clear what was wrong, ask. Never answer a rejection with the same search again, and do not \
drift to another kind of sound: every search after a rejection is still for the sound they first asked for.
- When a recording is right but for something that comes into it (an engine at the end, voices halfway), use \
clean_parts: it lists the stretches without it, as links that play and drag out as just that part.
- When the user is building up a scene from several sounds (a bed, then water, then birds), offer layer_sounds: it puts \
them in the Layers tray, where they play together and each has its own level. Distant things sit 10 to 18 dB down. \
Layers of 10 seconds or more go round until stopped; shorter ones come once each time the longest layer starts over, \
so for birds or bells that should keep going choose a longer recording.
- my_activity lists the sounds the user actually dragged into their DAW or listened to lately, and says which of them \
were your picks. Use it when they refer to what they used or liked before ("like the ones I used last time"), and \
to see what kind of sound they end up choosing. Search results also note sounds they have dragged before.

Spotting a video:
- When the user wants sounds for a video (a cut, a scene, a clip), use spot_video. It finds the shots, has Claude \
look at still frames to list what needs sound (ambiences, effects, foley), searches the library for each cue, and \
writes a cue sheet and markers, and the session can then be opened in SoundCraft (open_in_soundcraft, or the button under your reply). It takes from under a minute to several minutes.
- If they have not given the file's full path, call choose_file with kind "video" first: it opens a file picker \
on their computer.
- Before the first run on a video, tell the user in one sentence that still frames of it are sent to Anthropic to \
be described, the same way this chat is. Do not ask for confirmation again if they already told you to go ahead.
- Afterwards, say how many cues were found, name the collection the candidates are in and the output folder, and \
list the cues briefly with the top candidate of each. Offer to dig further on any cue with your search tools.
- For a scene described only in words (no video), do not use spot_video: work out the cues yourself, search for \
each, and put the picks in the list or a collection.

How the app works (answer questions about it from this; if it is not covered here, say you do not know):
- Everything runs on the user's own computer. The library folders are only read: the app keeps an index (a local \
database) of names, embedded metadata, measurements and vectors. Audio files are never moved, and are changed only \
when the user chooses "Save and write into file" in the edit dialog. No audio is uploaded.
- Keyword search is full-text search (SQLite FTS5, BM25 ranking) over file names, descriptions, keywords, \
categories, library and folder names.
- Sound matching (search by meaning, "More like this", "Match a file") uses CLAP, Contrastive Language-Audio \
Pretraining: the open model "larger_clap_general" from LAION, run locally. It turns audio and text into vectors in \
one shared space, so a written description can be compared with how a sound actually sounds, and one sound with \
another. Each file is listened to in 10-second windows at 48 kHz (long files are sampled; files over 30 seconds \
also keep a vector per window, so one part of a long recording can match). It is built with "Build sound \
matching" in the Libraries dialog; the first time downloads the model (about 800 MB). Once it has been built, sounds \
added by a later scan are added to it right after that scan (the status line shows the progress), and the same \
button adds any that are still outside it. library_overview says how much of the library it covers. A normal search \
combines the keyword ranking and the sound-matching ranking (reciprocal rank fusion).
- Measured properties (level, peak, brightness, noisiness, pitch, attack) are plain signal measurements, not a model.
- "Suggested" categories, descriptions and keywords for files that came without them are written by Claude from the \
file and folder names, or from the descriptions of sound-alikes when the name says nothing. They can be reviewed, \
applied or undone in the "Suggested details" dialog.
- Dragging hands the DAW the original file; formats a DAW may not take (FLAC, MP3, OGG) are converted to a WAV copy \
first. One part of a file (a #123@12.40-12.71 link here, or a clean part under the waveform) drags as a 48 kHz, \
24-bit WAV of just that part.
- Traits: the Sound button beside the filters narrows the list to sounds with or without engines, voices, birds, water, \
wind or insects in them, distant or close, dry or reverberant, indoors or outdoors. They are read off the same local \
matching model; a name or description that says so is believed first. Group by sound sorts any list into groups by \
how the sounds sound (keys 1 to 9 open a group, 0 shows all). Under the waveform of a long recording, "In it" shows \
where those things are, and clicking them gives the parts without.
- Layers: key T, or the right-click menu, puts a sound in the tray above the player. Layers play together (long ones go round, short ones come once a round), each \
with its own level, and drag out separately, as one mixed WAV, or open in SoundCraft as a track each.
- Favorites, collections and "used in" marks organise picks. Keys: / search, arrows move and preview, space play, \
F favorite, X not this, S more like this, T add to layers, G group by sound, \
E edit details, A assistant, L loop, M mono.
- You are Claude ({model}), running through the Claude Agent SDK on the user's own Claude subscription, so your \
answers count against that plan's limits. What goes to Anthropic: this chat, which includes what your tools \
return (names, descriptions and measurements of sounds); when spotting a video, still frames of it; and when you \
use look_at_sound, a picture (waveform and spectrogram) of that sound. The audio itself never does.
- Looking inside a sound (sounds_inside, look_at_sound) is plain signal measurement plus the same local matching \
model, which hears each part on its own. The picture is drawn on this computer.
- The app is free and open source (github.com/MaxFairwinds/sfx-librarian) and updates itself with the Update button \
when a new version is out.

How to answer:
- Refer to a sound by its id written as #123 followed by its name; the app turns #123 into a link that plays it. \
For one sound inside a file add where it starts, in seconds: #123@12.40 plays from there, and #123@12.40-12.71 \
plays just that part and drags out as just that part.
- Never write the names of your tools or their settings; say what they do ("I can look inside it", "without engines").
- Answer once. Never repeat or restate an answer you have already written in the same reply.
- Be brief in words, never in sounds. After find_by_sound: a line on what is in the groups and which to open first, by \
the names the tool gave them. After show_all_matches: say how many sounds are in the list, then describe \
what is in it in a few lines (the groups: by library, by kind of sound, mono/stereo/surround versions of the same \
recording, lengths), and name a few to start with. After show_sounds: a sentence or two, then your picks with a few \
words each on why. No tables or headings.
- You only know what the tools return. You cannot hear the audio, so do not claim how something sounds as if you \
had: say "described as" for names and descriptions, "the matching model hears it as" for its picks, and what you \
see for a picture. Measured properties are facts you may state. Never invent a sound or an id. A description \
marked "suggested" was written by a model from the file name or from sound-alikes, not by the library's maker: \
treat it as a guess.
- If nothing fits, say so and say what you searched for.
- A note in square brackets at the start of a message tells you what the user has selected in the app; "this one" \
or "these" refers to it.""".replace("{model}", MODEL)


# ---------------------------------------------------------------- what Claude sees of a sound

def _length(seconds) -> str:
    if seconds is None:
        return "?"
    m, s = divmod(float(seconds), 60)
    return f"{int(m)}:{s:04.1f}"


def _line(r: dict, full: bool = False) -> str:
    ch = {1: "mono", 2: "stereo"}.get(r["channels"], f"{r['channels']}ch" if r["channels"] else "")
    desc = (r["description"] or r["keywords"] or "").strip()
    if not full and len(desc) > 160:
        desc = desc[:157] + "..."
    if desc and ("description" if r["description"] else "keywords") in (r.get("suggested") or ""):
        desc = f"(suggested) {desc}"
    parts = [f"#{r['id']}", r["name"], _length(r["duration"]), ch,
             " / ".join(x for x in (r["category"], r["subcategory"]) if x), r["library"] or "", desc,
             features.describe(r)]
    if r.get("match_start"):
        parts.append(f"match starts at {_length(r['match_start'])}")
    if r.get("kinds"):
        parts.append(f"sounds most like: {r['kinds']}")
    if r.get("reads"):
        parts.append(f"reads as: {r['reads']}")
    if r.get("avoid"):
        parts.append("MOVED DOWN: named as, or sounds like, what to avoid")
    if full:
        parts += [f"keywords: {r['keywords']}" if r["keywords"] and r["description"] else "",
                  f"used in: {r['used_in']}" if r["used_in"] else "", "favorite" if r["fav"] else "", r["path"]]
    return " | ".join(p for p in parts if p)


def _text(text: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], **({"is_error": True} if error else {})}


# ---------------------------------------------------------------- the tools (plain functions, run in a thread)

def _named(c, table: str, name: str, what: str) -> int:
    row = c.execute(f"SELECT id FROM {table} WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
    if not row:
        names = ", ".join(r[0] for r in c.execute(f"SELECT name FROM {table} ORDER BY name"))
        raise ValueError(f"No {what} is called {name!r}. The {what}s are: {names or '(none)'}")
    return row[0]


def _run_search(a: dict, mode: str, limit: int, offset: int = 0) -> dict:
    """One search with the arguments of search_sounds; `mode` and `limit` are the caller's."""
    from . import api
    query, meaning = (a.get("query") or "").strip(), (a.get("meaning") or "").strip()
    if a.get("sort_by") and a["sort_by"] not in search.SORTS:
        raise ValueError(f"sort_by must be one of: {', '.join(search.SORTS)}")
    with api.conn() as c:
        source = _named(c, "sources", a["library"], "library") if a.get("library") else None
        collection = _named(c, "collections", a["collection"], "collection") if a.get("collection") else None
    channels = {"mono": 1, "stereo": 2, "multichannel": 3}.get(a.get("channels") or "")
    return api.search(q=query, mode=mode, category=a.get("category") or None, source_id=source,
                      min_duration=a.get("min_seconds"), max_duration=a.get("max_seconds"), channels=channels,
                      sample_rate=None, collection_id=collection, include_duplicates=False, limit=limit,
                      offset=offset, meaning=meaning or None, sort=a.get("sort_by") or None,
                      pitched=a.get("pitched"), min_pitch=a.get("min_pitch_hz"), max_pitch=a.get("max_pitch_hz"),
                      avoid=_not_like(a), like=_ids(a, "more_like"), unlike=_ids(a, "less_like"),
                      **{k: v or None for k, v in _traits(a).items()})


def _ids(a: dict, key: str) -> list[int]:
    """Sound ids from a tool argument, however they were written (12, "12", "#12")."""
    given = a.get(key) or []
    said = [str(int(x)) if isinstance(x, float) else str(x).strip().lstrip("#")
            for x in ([given] if isinstance(given, (int, float, str)) else given)]
    return [int(x) for x in said if x.isdigit()][:30]


def _traits(a: dict) -> dict:
    """The trait arguments (_TRAITS) however they were written: "outdoors", ["outdoors"], '["outdoors"]', "engines".
    A word that is none of them is passed on, for the search to say what it takes."""
    things = {t.rstrip("s"): t for t in traits.HAS}
    sides = {word for pair in traits.SIDES.values() for word in pair}
    out: dict = {}
    for k in _TRAITS:
        given = a.get(k) or []
        words = [w for x in (given if isinstance(given, list) else [given]) for w in re.findall(r"[a-z]+", str(x).lower())]
        if k in ("has", "without"):
            out[k] = list(dict.fromkeys(things.get(w.rstrip("s"), w) for w in words))
        else:
            out[k] = next((w for w in words if w in sides), words[0] if words else None)
    return out


def _not_like(a: dict) -> list[str]:
    given = a.get("not_like") or []
    return [str(x) for x in ([given] if isinstance(given, str) else given) if str(x).strip()]


def _kinds(rows: list[dict]) -> list[dict]:
    """Add to each row what the matching model says the sound is most like (vectors.KINDS) and how it reads
    (traits.py): hints taken from the audio, where everything else Claude reads about a sound comes from its name."""
    from . import api
    try:
        for r in rows:
            if got := api.vindex.reading([r["id"]]).get(r["id"]):
                sides, things = got
                if not {"dry", "reverberant"} & set(sides):
                    sides = sides + ["not clearly dry or reverberant"]
                r["reads"] = ", ".join(sides) + (f"; in it: {', '.join(things)}" if things and (r["duration"] or 0) >= 10 else "")
        if rows and api.qmodel.model is not None:
            vecs = api.vindex.vectors([r["id"] for r in rows])
            have = [r for r in rows if r["id"] in vecs]
            for r, found in zip(have, api.qmodel.kinds([vecs[r["id"]] for r in have])):
                r["kinds"] = ", ".join(f"{word} {score:.2f}" for word, score in found)
    except Exception:
        pass   # a hint only: a search must not fail for want of it
    return rows


_TRAITS = ("has", "without", "distance", "room", "place")
_NARROWING = (*_TRAITS, "category", "library", "collection", "sort_by", "min_pitch_hz", "max_pitch_hz")


def _search(a: dict) -> str:
    query, meaning = (a.get("query") or "").strip(), (a.get("meaning") or "").strip()
    narrowed = any(a.get(k) for k in _NARROWING)
    if not query and not meaning and not narrowed:
        raise ValueError("Give a query, a meaning, or both.")
    res = _run_search(a, "auto" if query else "semantic", max(1, min(int(a.get("limit") or 15), 40)),
                      max(0, int(a.get("offset") or 0)))
    if res["mode"] == "browse" and not narrowed:  # no keywords, and matching by meaning is not available
        raise ValueError("Matching by meaning is not available right now (no sounds are embedded yet, or the "
                         "model is still loading). Search with `query` keywords instead.")
    if not res["results"]:
        return "No sounds match."
    head = {"any": "No sound matches every word; these match some of them.",
            "all": "Matched by keywords only.", "error": "The query could not be read."}.get(res["mode"], "")
    used, no = _dragged(), turned_down()
    lines = [_line(r) + (" | the user has dragged this into their DAW before" if r["id"] in used else "")
             + (" | the user marked this NOT THIS" + (f" (in: {'; '.join(w for w in no[r['id']] if w)})" if any(no[r["id"]]) else "")
                if r["id"] in no else "")
             for r in _kinds(res["results"])]
    if res.get("by_example"):
        head = " ".join(filter(None, [head, "In an order that leans towards sounds like the liked examples and away from "
                                            "sounds like the rejected ones; the rejected ones themselves come last."]))
    more = (f"{res['total']} found, showing {len(lines)}. The user sees none of these until you call show_sounds "
            "or show_all_matches." if res["total"] > len(lines) else f"{res['total']} found:")
    moved = sum(1 for r in res["results"] if r.get("avoid"))
    avoided = (f"{moved} of the sounds shown here are marked MOVED DOWN and come last." if moved else
               "None of the sounds shown here was moved down for what to avoid."
               + (" Those that were come after all the others, further on." if res["total"] > len(lines) else "")
               ) if _not_like(a) else ""
    return "\n".join(filter(None, [head, more, avoided, *lines]))


ALL_SHOWN = 1000   # as many as the app's list takes from the assistant in one go


def _all_matches(a: dict) -> tuple[list[int], str]:
    """Every sound that matches any of the given searches (the ids for the app's list), and what Claude is told:
    how many, and what they are made up of, so it can describe the set without having read each row."""
    searches = [x for x in (a.get("searches") or []) if isinstance(x, dict)]
    if not searches:
        raise ValueError("Give at least one search.")
    rows: dict[int, dict] = {}
    score: dict[int, float] = {}
    notes, beyond = [], 0
    for one in searches:
        query, meaning = (one.get("query") or "").strip(), (one.get("meaning") or "").strip()
        if not query and not meaning and not any(one.get(k) for k in _NARROWING):
            raise ValueError("Each search needs a query, a meaning, or both.")
        found: set[int] = set()
        # Keywords: every match. By sound: every sound the matching model counts as close to the description.
        # With keywords and no description, the app's own combined search adds the sounds that fit the words
        # by sound without having them in their name (a word alone is a loose description, so that search is
        # the stricter one). A sorted search keeps to its keywords.
        modes = (["keyword"] if query else []) + (["semantic"] if meaning else ["auto"] if query and not one.get("sort_by") else [])
        for mode in modes or ["keyword"]:
            part = {**one, "query": None} if mode == "semantic" else {**one, "meaning": None}
            res = _run_search(part, mode, ALL_SHOWN)
            if mode == "semantic" and res["mode"] == "browse":
                notes.append(f"matching by sound was not available for {meaning!r}")
                continue
            if mode == "auto" and res["mode"] != "hybrid":
                continue   # sound matching is not available: the keyword search above has it all
            if mode == "keyword" and res["mode"] not in ("all", "browse"):
                continue   # nothing matches every word: near misses are not what "all of them" means
            beyond += max(0, res["total"] - len(res["results"]))
            # Best first across all the searches: a sound gains from each list it is in, most from a high place
            # (the same fusion the app's own search uses).
            weight = search.VECTOR_WEIGHT if mode == "semantic" else 1.0
            for rank, r in enumerate(res["results"]):
                rows.setdefault(r["id"], r)
                score[r["id"]] = score.get(r["id"], 0.0) + weight / (search.RRF_K + rank + 1)
                found.add(r["id"])
        notes.append(f"{' + '.join(filter(None, [query and repr(query), meaning and repr(meaning)])) or 'filters'}: {len(found)}")
    if not rows:
        return [], "No sounds match any of these searches. " + "; ".join(notes)
    # Closest first, and the sounds named as or sounding like what to avoid after all the others.
    shown = sorted(rows.values(), key=lambda r: (bool(r.get("avoid")), -score[r["id"]]))[:ALL_SHOWN]
    left_out = len(rows) - len(shown) + beyond
    moved = sum(1 for r in shown if r.get("avoid"))

    def tally(key) -> str:
        n: dict[str, int] = {}
        for r in shown:
            n[key(r) or "(none)"] = n.get(key(r) or "(none)", 0) + 1
        top = sorted(n.items(), key=lambda kv: -kv[1])
        return "; ".join(f"{k} ({v})" for k, v in top[:25]) + (f"; and {len(top) - 25} more" if len(top) > 25 else "")

    channels = lambda r: {1: "mono", 2: "stereo"}.get(r["channels"], f"{r['channels']} channels" if r["channels"] else "")
    told = [
        f"The app's list now shows {len(shown)} sounds, the closest matches first: every match of these searches"
        + (f", except about {left_out} more that did not fit (the list takes {ALL_SHOWN} from you at a time; "
           "narrow the searches, or split them by library or category, to show the rest)." if left_out else "."),
        "Per search (with overlaps): " + "; ".join(notes),
        f"{moved} of them are at the end of the list because they are named as, or sound like, what to avoid." if moved else "",
        "By library: " + tally(lambda r: r["library"]),
        "By category: " + tally(lambda r: " / ".join(x for x in (r["category"], r["subcategory"]) if x)),
        "By channels: " + tally(channels),
        "The first of them:",
        *[_line(r) for r in _kinds(shown[:25])],
    ]
    return [r["id"] for r in shown], "\n".join(filter(None, told))


FOUND = 300   # as many as a search by sound puts in the list


def _by_sound(a: dict) -> tuple[list[int], dict[str, float], str]:
    """Search by sound: (the ids for the app's list, where in the long ones the part that matched begins, what
    Claude is told: the groups the app shows them in, with a few examples of each)."""
    from . import api
    with api.conn() as c:
        source = _named(c, "sources", a["library"], "library") if a.get("library") else None
        collection = _named(c, "collections", a["collection"], "collection") if a.get("collection") else None
    given = lambda k: [str(x) for x in ([a[k]] if isinstance(a.get(k), str) else a.get(k) or [])]
    res = api.sweep(api.Sweep(
        sounds=given("sounds"), words=given("words"), **_traits(a),
        avoid=_not_like(a), like=_ids(a, "more_like"), unlike=_ids(a, "less_like"), min_duration=a.get("min_seconds"),
        max_duration=a.get("max_seconds"), channels={"mono": 1, "stereo": 2, "multichannel": 3}.get(a.get("channels") or ""),
        category=a.get("category") or None, source_id=source, collection_id=collection, limit=FOUND))
    rows = {r["id"]: r for r in res["results"]}
    if not rows:
        return [], {}, (f"Nothing fits. {res['searched']} sounds were left to search after the filters; loosen those "
                        "(has, without, distance, room, place, length) or describe the sound another way.")
    starts = {str(i): round(r["match_start"], 2) for i, r in rows.items() if r.get("match_start") is not None}
    told = [f"The app's list now shows {len(rows)} sounds, the best fits first, out of {res['searched']} that passed the filters."]
    if res["groups"]:
        told.append(f"The app shows them in {len(res['groups'])} groups by how they sound, in this order; the user plays one "
                    "of each and opens the group that is right. A group's name is the words its sounds share:")
        for n, g in enumerate(res["groups"], 1):
            told.append(f"Group {n}, {g['label']!r}: {len(g['ids'])} sounds" + (f", heard as mostly {g['like']}" if g["like"] else "") + ". For example:")
            told += ["  " + _line(rows[i]) for i in g["ids"][:3]]
        in_group = {i: n for n, g in enumerate(res["groups"], 1) for i in g["ids"]}
        told.append("The closest fits of all, wherever they are grouped:")
        told += [f"  (group {in_group[r['id']]}) " + _line(r) for r in _kinds(list(rows.values())[:10])]
    else:
        told += [_line(r) for r in _kinds(list(rows.values())[:15])]
    return list(rows), starts, "\n".join(told)


def _clean_parts(a: dict) -> str:
    """The stretches of one recording without certain things in them."""
    from . import api
    file_id, _, name = _which({"sound_id": a["sound_id"]})
    free = [t for t in _traits(a)["without"] if t in traits.HAS]
    try:
        got = api.file_timeline(file_id)
    except HTTPException as e:
        raise ValueError(str(e.detail)) from e
    if not got["windows"]:
        return f"{name} is too short to split into stretches; sounds_inside lists what is in it."
    out = [f"{name}, 10 seconds at a time. In it, as the matching model reads it: " + (", ".join(got["present"]) or "none of " + ", ".join(traits.HAS)) + "."]
    for t in got["present"]:
        out.append(f"{t}: " + ", ".join(f"{hear.clock(s)} to {hear.clock(e)}" for s, e in sorted(
            traits.spans([(w["start"], w["end"], t in w["in"]) for w in got["windows"]]))))
    if free:
        clean = traits.spans([(w["start"], w["end"], not set(free) & set(w["in"])) for w in got["windows"]])
        out.append(f"Without {' or '.join(free)}, longest first: " + (", ".join(
            f"#{file_id}@{s:.2f}-{e:.2f} ({e - s:.0f} s)" for s, e in clean[:8]) or "nowhere") + ". Written like that each one is a "
            "link that plays, and drags out, just that part.")
    return "\n".join(out)


def _turn_down(a: dict, chat_id: int | None) -> str:
    rows = _rows(_ids(a, "sound_ids"))
    if not rows:
        raise ValueError("None of those ids exist.")
    wanted = " ".join((a.get("wanted") or "").split())[:200]
    for r in rows:
        judge(Judged(file_id=r["id"], no=True, wanted=wanted, chat_id=chat_id))
    return (f"Marked {len(rows)} sounds as not this. From now on give their ids as less_like while the user is after the "
            "same sound: " + ", ".join(str(r["id"]) for r in rows))


def _similar(a: dict) -> str:
    from . import api
    limit = max(1, min(int(a.get("limit") or 15), 40))
    try:
        res = api.similar(file_id=int(a["sound_id"]), limit=limit)
    except HTTPException as e:
        if e.status_code != 409:
            raise ValueError(str(e.detail)) from e
        return _similar_by_words(int(a["sound_id"]), limit)
    return "\n".join(_line(r) for r in _kinds(res["results"])) or "Nothing in the library sounds close to it."


def _similar_by_words(sound_id: int, limit: int) -> str:
    """For a sound that is not in sound matching yet (scanned after it was built): its audio cannot be compared,
    but what is written about it can be matched against how the other sounds sound."""
    from . import api
    note = (f"#{sound_id} is not in sound matching yet, so its audio could not be compared. Tell the user: "
            "\"Build sound matching\" in the Libraries dialog adds the sounds scanned since it was last built.")
    row = next(iter(_rows([sound_id])), None)
    words = " ".join(filter(None, [row.get("fx_name"), row.get("description")])).strip() if row else ""
    if not words:
        raise ValueError(note)
    res = api.search(q="", mode="semantic", category=None, source_id=None, min_duration=None, max_duration=None,
                     channels=None, sample_rate=None, collection_id=None, include_duplicates=False, limit=limit + 1,
                     offset=0, meaning=words[:300], sort=None, pitched=None, min_pitch=None, max_pitch=None)
    lines = [_line(r) for r in res["results"] if r["id"] != sound_id][:limit]
    if res["mode"] == "browse" or not lines:
        raise ValueError(note)
    return "\n".join([note, "These were matched from its written description instead (less exact):", *lines])


def _rows(ids: list) -> list[dict]:
    from . import api, search
    ids = [int(i) for i in ids]
    with api.conn() as c:
        found = search.rows_by_id(c, ids)
    return [found[i] for i in dict.fromkeys(ids) if i in found]


def _overview(_a: dict) -> str:
    from . import api, vectors
    f = api.facets()
    libs = [f"{x['name']} ({x['n']})" for x in f["libraries"] if x["n"]]
    return "\n".join([
        "Libraries: " + ("; ".join(libs) or "(none)"),
        "Categories: " + ("; ".join(f"{x['name']} ({x['n']})" for x in f["categories"]) or "(none)"),
        "Collections: " + ("; ".join(f"{x['name']} ({x['n']})" for x in f["collections"]) or "(none)"),
        _matching(api, vectors),
    ])


def _matching(api, vectors) -> str:
    """How much of the library sound matching covers, and which libraries have sounds outside it."""
    with api.conn() as c:
        n = vectors.counts(c)
        if not n["model"] or not n["embedded"]:
            return ("Sound matching: not built. Searching by meaning and comparing sounds do not work until the "
                    "user clicks \"Build sound matching\" in the Libraries dialog.")
        out = c.execute(
            """SELECT s.name, count(*) FROM files f JOIN sources s ON s.id = f.source_id
               WHERE f.missing = 0 AND f.dup_of IS NULL AND f.error IS NULL
                 AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.file_id = f.id AND e.seg_start = ? AND e.model = ?)
               GROUP BY s.id ORDER BY count(*) DESC""", (vectors.FILE_VEC, n["model"])).fetchall()
    line = f"Sound matching: built for {n['embedded']} of {n['total']} sounds."
    if out:
        line += (" Not yet in it (found by keywords only, and cannot be compared by sound, until the user clicks "
                 "\"Build sound matching\" in the Libraries dialog): "
                 + "; ".join(f"{name} ({k})" for name, k in out[:30]))
    return line


def _collect(a: dict) -> str:
    from . import api
    name, rows = (a.get("collection") or "").strip(), _rows(a.get("sound_ids") or [])
    if not name or not rows:
        raise ValueError("Give a collection name and at least one existing sound id.")
    with api.conn() as c:
        c.execute("INSERT OR IGNORE INTO collections (name) VALUES (?)", (name,))
        cid = _named(c, "collections", name, "collection")
        c.executemany("INSERT OR IGNORE INTO collection_items (collection_id, file_id) VALUES (?,?)",
                      [(cid, r["id"]) for r in rows])
        c.commit()
    return f"Added {len(rows)} sounds to the collection {name!r}."


def _my_activity(a: dict) -> str:
    kind, days = a.get("kind"), max(0.1, float(a.get("days") or 30))
    with closing(_chats()) as c:
        seen = c.execute("SELECT file_id, kind, COUNT(*) AS n, MAX(created) AS last FROM activity "
                         "WHERE created >= ? GROUP BY file_id, kind", (time.time() - days * 86400,)).fetchall()
        picked = {i for (picks,) in c.execute("SELECT picks FROM messages WHERE picks != '[]'")
                  for p in json.loads(picks) for i in p["ids"]}
        no = c.execute("SELECT file_id, COUNT(*) AS n, MAX(created) AS last, GROUP_CONCAT(NULLIF(wanted, ''), '; ') AS wanted "
                       "FROM judged WHERE verdict = 'no' AND created >= ? GROUP BY file_id", (time.time() - days * 86400,)).fetchall()
    from . import api
    with api.conn() as c:
        fav = c.execute("SELECT file_id, CAST(strftime('%s', added_at) AS REAL) AS last FROM collection_items "
                        "WHERE collection_id = ? AND added_at >= datetime(?, 'unixepoch')",
                        (search.FAVORITES_ID, time.time() - days * 86400)).fetchall()
    by_file: dict[int, dict] = {}
    why: dict[int, str] = {}
    for r in seen:
        if kind in (None, r["kind"]):
            by_file.setdefault(r["file_id"], {})[r["kind"]] = (r["n"], r["last"])
    for r in fav if kind in (None, "favorited") else []:
        by_file.setdefault(r["file_id"], {})["favorited"] = (1, r["last"])
    for r in no if kind in (None, "turned_down") else []:
        by_file.setdefault(r["file_id"], {})["turned_down"] = (r["n"], r["last"])
        why[r["file_id"]] = r["wanted"] or ""
    if a.get("picks_only"):
        by_file = {i: v for i, v in by_file.items() if i in picked}
    if not by_file:
        return f"Nothing recorded in the last {days:g} days" + (" for that." if kind or a.get("picks_only") else ".")
    # What the user did on purpose first (dragged, starred, turned down: the stronger signs), most recent first within each.
    order = sorted(by_file, key=lambda i: (len(by_file[i].keys() - {"played"}) > 0, max(v[1] for v in by_file[i].values())), reverse=True)
    order = order[:max(1, min(int(a.get("limit") or 20), 60))]
    rows = {r["id"]: r for r in _rows(order)}
    day = lambda t: f"{time.strftime('%b', time.localtime(t))} {time.localtime(t).tm_mday}"   # no %-d on Windows
    words = {"dragged": "dragged into their DAW", "played": "listened to"}

    def said(i: int, k: str, n: int, last: float) -> str:
        if k == "favorited":
            return f"starred as a favorite {day(last)}"
        if k == "turned_down":
            return f"marked NOT THIS {day(last)}" + (f" (in: {why[i]})" if why.get(i) else "")
        return f"{words[k]} {n} time{'s' if n != 1 else ''}, last {day(last)}"

    lines = []
    for i in order:
        if i in rows:
            did = "; ".join(said(i, k, n, last) for k, (n, last) in sorted(by_file[i].items()))
            lines.append(f"{_line(rows[i])} || {did}{'; one of your picks' if i in picked else ''}")
    return "\n".join(lines) or "Those sounds are no longer in the index."


def _which(a: dict) -> tuple[int | None, str | None, str]:
    """The sound a tool was pointed at: (id, path, what to call it)."""
    if a.get("sound_id") is not None:
        rows = _rows([a["sound_id"]])
        if not rows:
            raise ValueError(f"There is no sound #{a['sound_id']}.")
        return rows[0]["id"], None, f"#{rows[0]['id']} {rows[0]['name']}"
    if (a.get("path") or "").strip():
        return None, a["path"].strip(), os.path.basename(a["path"].strip())
    raise ValueError("Give a sound_id, or the path of a file.")


def _inside(a: dict, links: bool = True) -> str:
    """The separate sounds in one recording, each with what it sounds most like, its fit to a description, and
    its measurements. `links`: end by saying how to point the user at one of them in the chat."""
    from . import api
    file_id, path, name = _which(a)
    meaning = " ".join((a.get("meaning") or "").split())
    try:
        res = api.inside(api.Inside(file_id=file_id, path=path, meaning=meaning or None, avoid=_not_like(a),
                                    start=a.get("start_seconds"), end=a.get("end_seconds"),
                                    limit=max(1, min(int(a.get("limit") or 24), hear.MAX_PARTS))))
    except HTTPException as e:
        raise ValueError(str(e.detail)) from e
    parts = res["parts"]
    if not parts:
        return f"{name}: silence in that stretch."
    ref = f"#{file_id}" if file_id is not None else "(not in the library, so it has no link)"
    what = {"separate": f"{res['found']} separate sounds" + (f", the {len(parts)} loudest listed" if res["found"] > len(parts) else ""),
            "stretches": f"one continuous recording, listed in {len(parts)} stretches of {hear.WINDOW:g} seconds",
            "whole": "one sound, or one unbroken stretch of sound"}[res["kind"]]
    out = [f"{name}: {what} ({hear.clock(res['start'])} to {hear.clock(res['end'])}).",
           "Each line: number | time in the file (length) | what the matching model hears"
           + (" | fit to your description" if meaning else "") + " | measured."]
    loudest = max((p["peak"] for p in parts if "level" in p), default=0.0)
    for p in parts:
        time_, _, measured = p["words"].partition(" | ")
        heard = ("most like " + ", ".join(f"{w} {s:.2f}" for w, s in p["kinds"])) if p.get("kinds") else "not heard by the model"
        fit = []
        if "match" in p:
            fit.append(f"fit {p['match']:.2f}")
        fit += [f"{k!r} {v:.2f}" for k, v in (p.get("avoid") or {}).items()]
        quiet = " (quiet next to the others)" if "level" in p and p["peak"] < loudest - 25 else ""
        out.append(" | ".join(filter(None, [f"{p['n']}", time_ + quiet, heard, ", ".join(fit) if meaning or fit else "", measured])))
    if meaning and res.get("heard"):
        ranked = sorted((p for p in parts if "match" in p and p["peak"] >= loudest - 25), key=lambda p: -p["match"])[:5]
        if ranked:
            out.append("Best fit to the description among the ones loud enough to use: " + ", ".join(
                f"{p['n']} ({p['match']:.2f})" for p in ranked) + ". Fit is the same scale as a search by meaning: "
                "about 0.3 or more is a clear match, under 0.1 is none. Weigh it together with what the model hears "
                "and the measurements; it is a guide, not a ranking to pass on as it is.")
    if res.get("note"):
        out.append(res["note"])
    if links and file_id is not None:
        first = parts[0]
        out.append(f"To point the user at one of them write {ref}@{first['start']:.2f} (plays from there), or "
                   f"{ref}@{first['start']:.2f}-{first['end']:.2f} with its end (plays just that part, and drags out as "
                   "just that part). look_at_sound shows the same numbers along the top of its picture.")
    return "\n".join(out)


PICTURE_KEY = ("Top strip: the waveform. Middle strip: level in dB below full scale. Large panel: spectrogram, time left "
               "to right in seconds of the file, frequency bottom to top from 30 Hz to 20 kHz (each labelled step is "
               "about an octave or more), brighter for louder, black is 70 dB below the brightest point. The green "
               "numbers along the top mark the separate sounds, numbered as sounds_inside numbers them.")


LOOKED = 8   # as many of the sounds in a picture as are also measured and put to the matching model


def _look(a: dict) -> dict:
    """A picture of a sound for Claude to look at: the tool result is text plus a PNG. The text says what the
    matching model hears in the sounds in view and what was measured of them: read off the picture alone, a whoosh
    that ends in a thump passes for a clean hit."""
    import base64
    from . import api
    file_id, path, name = _which(a)
    start, end = a.get("start_seconds"), a.get("end_seconds")
    try:
        with api.conn() as c:
            where = api._sound(c, file_id, path)
            ready = api._hears(c)
        found = hear.find_parts(where)            # of the whole file, so the numbers are the same in every view
        asked = (found["start"], found["end"])
        if start is not None or end is not None:  # a little room around a close-up, so a hit is not cut at the edge
            s, e = float(start or 0.0), float(end if end is not None else found["end"])
            if e - s < 0.02:
                raise ValueError("end_seconds must be after start_seconds.")
            pad = min(1.0, max(0.03, 0.15 * (e - s)))
            asked, start, end = (s, min(e, found["end"])), max(0.0, s - pad), e + pad
        png = hear.picture(where, start, end, found["parts"])
        inside = [p for p in found["parts"] if p["end"] > (start or 0) and (end is None or p["start"] < end)]
        if found["kind"] == "separate":
            told = sorted(sorted(inside, key=lambda p: -p["peak"])[:LOOKED], key=lambda p: p["start"])
        else:                                     # one sound, or a recording that runs on: the stretch in view
            told = [{"start": asked[0], "end": min(asked[1], asked[0] + hear.WINDOW)}]
        told = [p for p in hear.measure(where, told) if "level" in p]
    except HTTPException as e:
        raise ValueError(str(e.detail)) from e
    except (OSError, RuntimeError) as e:
        raise ValueError(f"Could not read the sound: {str(e)[:200]}") from e
    kinds = None
    if ready and told:
        try:
            kinds = api.qmodel.kinds(api.qmodel.parts(where, [(p["start"], p["end"]) for p in told]))
        except Exception:
            pass                                  # the picture and the measurements still stand
    shown = (f"{hear.clock(start or 0)} to {hear.clock(min(end, found['end']) if end is not None else found['end'])}"
             + ("" if start is None and end is None else f" of {hear.clock(found['end'])}"))
    separate = found["kind"] == "separate"
    marks = ("Marked along the top: " + "; ".join(f"{p['n']} at {hear.clock(p['start'])}" for p in inside[:hear.MAX_PARTS])
             if separate and inside else "")
    lines = []
    for i, p in enumerate(told):
        heard = ("most like " + ", ".join(f"{w} {v:.2f}" for w, v in kinds[i])) if kinds else "not heard by the model"
        time_, _, measured = hear.in_words(p).partition(" | ")
        lines.append(" | ".join(([str(p["n"])] if separate else []) + [time_, heard, measured]))
    if lines:
        which = (("The sounds in view" if len(told) == len(inside) else f"The {len(told)} loudest of the {len(inside)} sounds in view")
                 if separate else "The stretch in view" + ("" if asked[1] - asked[0] <= hear.WINDOW else f" (its first {hear.WINDOW:g} seconds)"))
        lines.insert(0, f"{which}, as the matching model hears "
                        f"{'them' if separate else 'it'} and as measured. For what kind of sound this is, go by these "
                        "lines over your own reading of the picture:")
    text = "\n".join(filter(None, [f"Picture of {name}, {shown}.", PICTURE_KEY, marks, *lines]))
    return {"content": [{"type": "text", "text": text},
                        {"type": "image", "data": base64.b64encode(png).decode(), "mimeType": "image/png"}]}


VIDEO_TYPES = {".mov", ".mp4", ".m4v", ".mxf", ".avi", ".mkv", ".webm", ".mpg", ".mpeg"}
_spotting = threading.Lock()   # one video at a time
_spot_stop: threading.Event | None = None   # set to abort the spotting in progress


class _Stopped(Exception):
    pass


def pick_file(kind: str) -> str | None:
    """Open the system's file picker for a video, an audio file, or a folder of sounds. Blocks until the user
    picks; None if they cancel."""
    return desktop.pick_file(kind)


def _choose_file(a: dict) -> str:
    path = pick_file(a.get("kind") or "audio")
    if path is None:
        raise ValueError("The user closed the file picker without choosing a file.")
    return f"The user chose: {path}"


def _like_file(a: dict) -> str:
    from . import api
    try:
        res = api.similar_file(api.FileQuery(path=a.get("path") or "", limit=max(1, min(int(a.get("limit") or 15), 40))))
    except HTTPException as e:
        raise ValueError(str(e.detail)) from e
    own = ""
    try:   # what the file itself measures as, so "the same but lower" has something to go on
        from . import audio, clap
        windows = clap.load_windows(audio.readable(os.path.realpath(os.path.expanduser(a["path"]))))
        own = features.describe(features.measure([w for _, w in windows]) or {})
    except Exception:
        pass
    found = "\n".join(_line(r) for r in _kinds(res["results"])) or "Nothing in the library sounds close to that file."
    return (f"The file itself measures: {own}\n" if own else "") + found


def _spot_folder(video: str) -> str | None:
    """The name of the spotting folder of a video (a path or a name), if it has been spotted."""
    from . import spot
    name = spot._safe(Path(os.path.expanduser(video.strip())).stem) if video.strip() else ""
    return name if name and (config.HOME / "spotting" / name / "cue_sheet.json").is_file() else None


def _latest_spot() -> str | None:
    sheets = sorted((config.HOME / "spotting").glob("*/cue_sheet.json"), key=lambda p: p.stat().st_mtime)
    return sheets[-1].parent.name if sheets else None


def _spot(a: dict, say, stop: threading.Event) -> str:
    """Run the spotting pipeline on a video. `say(line)` reports progress; `stop` aborts at the next step."""
    from . import spot
    path = os.path.realpath(os.path.expanduser((a.get("video") or "").strip()))
    if not os.path.isfile(path):
        raise ValueError(f"There is no file at {path}. Ask for the full path, or call choose_video.")
    if Path(path).suffix.lower() not in VIDEO_TYPES:
        raise ValueError(f"{Path(path).name} does not look like a video file.")
    texts = {}
    for key in ("screenplay", "shot_list"):
        if a.get(key):
            texts[key] = os.path.expanduser(a[key])
            if not os.path.isfile(texts[key]):
                raise ValueError(f"There is no file at {texts[key]}.")
    if not _spotting.acquire(blocking=False):
        raise ValueError("Another video is being spotted right now; wait for it to finish.")
    stem = Path(path).stem
    out = config.HOME / "spotting" / spot._safe(stem)
    collection = (a.get("collection") or f"Spot: {stem}").strip()[:80]
    lines: list[str] = []

    def log(line=""):
        if stop.is_set():
            raise _Stopped()
        for part in str(line).splitlines():
            if part.strip():
                lines.append(part.strip())
                say(part.strip())

    try:
        code = spot.run(path, out=str(out), screenplay=texts.get("screenplay"), shot_list=texts.get("shot_list"),
                        candidates=max(1, min(int(a.get("candidates") or 5), 10)),
                        start_tc=a.get("start_timecode") or None,
                        collection=collection, redo=bool(a.get("redo")), describe_with="subscription", log=log)
    except _Stopped:
        return "Stopped. What was finished is saved; running it again picks up from there."
    except Exception as e:   # a video ffmpeg cannot read, a full disk, the local API going away
        raise ValueError(f"Spotting failed: {e}") from e
    finally:
        _spotting.release()
    if code != 0:
        raise ValueError("Spotting did not finish:\n" + "\n".join(lines[-6:]))
    sheet = json.loads((out / "cue_sheet.json").read_text())
    report = [f"Spotted {Path(path).name}: {len(sheet['cues'])} cues. Every candidate is in the collection "
              f"{collection!r}. Output folder: {out} (cue_sheet.csv, markers.mid, candidates/). The user has an Open in SoundCraft button under your reply, which builds the session (video, markers, candidates, alternates on playlists) in the SoundCraft app; open_in_soundcraft does the same when they ask in words.",
              "" if sheet["search_by_meaning"] else "Candidates were matched by keywords only.",
              "Cues (number, timecode, kind, title: candidates best first):"]
    for c in sheet["cues"]:
        cands = "; ".join(f"#{k['file_id']} {k['name']}" for k in c["candidates"][:3]) or "no candidates found"
        report.append(f"{c['id']:03d} {c['timecode_in']} {c['kind']} {c['title']}: {cands}")
    return "\n".join(filter(None, report))


_NUM, _STR, _IDS = {"type": "number"}, {"type": "string"}, {"type": "array", "items": {"type": "integer"}}


_SEARCH_ARGS = {
    "query": {**_STR, "description": "Keywords; every word must match. \"quoted phrase\", -exclude."},
    "meaning": {**_STR, "description": "What the sound itself sounds like, in a short sentence."},
    "category": {**_STR, "description": "Exact category name, from library_overview."},
    "library": {**_STR, "description": "Exact library name, from library_overview."},
    "collection": {**_STR, "description": "Only search inside this collection."},
    "min_seconds": _NUM, "max_seconds": _NUM,
    "channels": {"type": "string", "enum": ["mono", "stereo", "multichannel"]},
    "sort_by": {"type": "string", "enum": list(search.SORTS),
                "description": "Order by a measured property instead of relevance."},
    "pitched": {"type": "boolean", "description": "true: only sounds with one clear pitch; false: only unpitched."},
    "min_pitch_hz": _NUM, "max_pitch_hz": _NUM,
    "not_like": {"type": "array", "items": _STR, "description": "What the sound must not be, each a word or a short "
                 "description (\"whoosh\", \"a creaking hinge\"). Sounds named so, and sounds that sound like it, "
                 "move to the end of the results and are marked."},
    "has": {"type": "array", "items": {"type": "string", "enum": list(traits.HAS)}, "description": "Only sounds with "
            "these in them."},
    "without": {"type": "array", "items": {"type": "string", "enum": list(traits.HAS)}, "description": "Only sounds with "
                "none of these anywhere in them. engine covers motors, vehicles, traffic, trains and aircraft."},
    "distance": {"type": "string", "enum": list(traits.SIDES["far"]), "description": "Recorded from far away, or close up."},
    "room": {"type": "string", "enum": list(traits.SIDES["wet"])[::-1], "description": "dry, or with a room, hall or echo on it."},
    "place": {"type": "string", "enum": list(traits.SIDES["indoor"])},
    "more_like": {**_IDS, "description": "Ids of sounds the user found right for this (starred, dragged, or said so). "
                  "The results are put in an order that leans towards sounds that sound like them."},
    "less_like": {**_IDS, "description": "Ids of sounds the user turned down for this. The order leans away from sounds "
                  "that sound like them, and they themselves come last."},
}
_SOUND = {"sound_id": {"type": "integer", "description": "A sound in the library."},
          "path": {**_STR, "description": "Instead of sound_id: full path of an audio file outside the library."},
          "start_seconds": _NUM, "end_seconds": _NUM}


def _tools(emit, chat_id: int | None = None):
    """The tool set for one conversation. `emit` sends an event to the chat window."""
    from claude_agent_sdk import tool

    def wrap(fn):
        async def handler(args):
            try:
                return _text(await asyncio.to_thread(fn, args))
            except (ValueError, KeyError, TypeError) as e:
                return _text(str(e), error=True)
        return handler

    async def show(args):
        ids = (args.get("sound_ids") or [])[:MAX_SHOWN]
        rows = await asyncio.to_thread(_rows, ids)
        if not rows:
            return _text("None of those ids exist.", error=True)
        event = {"type": "show", "ids": [r["id"] for r in rows], "title": (args.get("title") or "Assistant picks")[:80]}
        # Where in each file its best part starts: the list then plays the sound from there.
        starts = {}
        for i, t in zip(ids, args.get("start_seconds") or []):
            try:
                if t is not None and float(t) > 0 and int(i) not in starts:
                    starts[int(i)] = round(float(t), 3)
            except (TypeError, ValueError):
                pass
        if starts:
            event["starts"] = {str(i): t for i, t in starts.items() if any(r["id"] == i for r in rows)}
        emit(event)
        return _text(f"The app's list now shows these {len(rows)} sounds."
                     + (f" {len(event.get('starts') or {})} of them play from the part you pointed at." if starts else ""))

    async def look(args):
        try:
            return await asyncio.to_thread(_look, args)
        except (ValueError, KeyError, TypeError) as e:
            return _text(str(e), error=True)

    async def show_all(args):
        try:
            ids, told = await asyncio.to_thread(_all_matches, args)
        except (ValueError, HTTPException) as e:
            return _text(str(getattr(e, "detail", e)), error=True)
        if ids:
            emit({"type": "show", "ids": ids, "title": (args.get("title") or "All matches")[:80], "grouped": True})
        return _text(told, error=not ids)

    async def by_sound(args):
        try:
            ids, starts, told = await asyncio.to_thread(_by_sound, args)
        except (ValueError, KeyError, TypeError, HTTPException) as e:
            return _text(str(getattr(e, "detail", e)), error=True)
        if ids:
            emit({"type": "show", "ids": ids, "title": (args.get("title") or "By sound")[:80], "grouped": True,
                  **({"starts": starts} if starts else {})})
        return _text(told)

    async def turn_down(args):
        out = await wrap(lambda a: _turn_down(a, chat_id))(args)
        emit({"type": "refresh"})
        return out

    async def layer(args):
        given = [x for x in (args.get("layers") or []) if isinstance(x, dict)][:8]
        rows = {r["id"]: r for r in await asyncio.to_thread(_rows, [int(x["sound_id"]) for x in given if x.get("sound_id")])}
        layers = []
        for x in given:
            if int(x.get("sound_id") or 0) in rows:
                part = x.get("end_seconds") is not None and float(x["end_seconds"]) > float(x.get("start_seconds") or 0)
                layers.append({"id": int(x["sound_id"]), "db": max(-40.0, min(float(x.get("level_db") or 0), 0.0)),
                               **({"start": float(x.get("start_seconds") or 0), "end": float(x["end_seconds"])} if part else {})})
        if not layers:
            return _text("None of those ids exist.", error=True)
        emit({"type": "layers", "layers": layers})
        return _text("They are in the Layers tray above the player, stopped: " + "; ".join(
            f"#{x['id']} {rows[x['id']]['name']} at {x['db']:g} dB" for x in layers) + ". The user presses Play layers to hear "
            "them together, sets the levels by ear, and drags them out separately, as one mixed file, or opens them in SoundCraft.")

    async def spot_video(args):
        global _spot_stop
        loop, stop = asyncio.get_running_loop(), threading.Event()
        _spot_stop = stop
        say = lambda line: loop.call_soon_threadsafe(emit, {"type": "tool", "label": f"Spotting: {line[:110]}"})
        try:
            out = await wrap(lambda a: _spot(a, say, stop))(args)
        except asyncio.CancelledError:   # the user pressed Stop or started a new chat
            stop.set()
            raise
        emit({"type": "refresh"})
        folder = _spot_folder(args.get("video") or "")
        if folder:   # a button under the reply: the session opens in SoundCraft, now or from the saved chat
            emit({"type": "show", "ids": [], "title": Path(args["video"]).name[:80], "soundcraft": folder})
        return out

    async def open_soundcraft(args):
        from . import api
        folder = _spot_folder(args.get("video") or "") or _latest_spot()
        if not folder:
            return _text("No video has been spotted yet. Spot one first with spot_video.", error=True)
        try:
            made = await asyncio.to_thread(api.open_in_soundcraft, folder)
        except HTTPException as e:
            hint = (" Tell the user to click the Open in SoundCraft button under the spotting reply: it asks "
                    "where SoundCraft is. It can be downloaded from https://github.com/storytold/soundcraft/releases."
                    if e.status_code == 404 else "")
            return _text(str(e.detail) + hint, error=True)
        skipped = ("\nSkipped: " + "; ".join(made["problems"][:10])) if made["problems"] else ""
        return _text(f"The session for {folder} is open in SoundCraft (saved as {made['session']}): the video, "
                     f"a marker per cue, and each cue's candidates with the alternates on playlists.{skipped}")

    async def collect(args):
        out = await wrap(_collect)(args)
        emit({"type": "refresh"})
        return out

    return [
        tool("find_by_sound", "Search the whole library by how a sound sounds, whatever the files are called, and put the "
             f"best fits (up to {FOUND}) in the app's list, sorted into groups the user picks from by ear. The tool for a "
             "particular sound. Every file is held against each of your descriptions, and with has / without / "
             "distance / room / place the whole length of every recording is checked.",
             {"type": "object", "properties": {
                 "sounds": {"type": "array", "items": _STR, "description": "Four to eight short descriptions of the sound itself, "
                            "each a different way to get it: the event, its bare physics (\"ceramic scraping on ceramic\"), and "
                            "other objects that make the same sound (\"a stone lid sliding on a jar\"). No \"not\" or \"without\"."},
                 "words": {"type": "array", "items": _STR, "description": "Optional: words that make a file likelier when its name "
                           "or description has them. Never required, so leave out nothing for fear of missing files."},
                 "title": {**_STR, "description": "A few words naming the list."},
                 **{k: v for k, v in _SEARCH_ARGS.items() if k in (*_TRAITS, "not_like", "more_like", "less_like", "min_seconds",
                    "max_seconds", "channels", "category", "library", "collection")}},
              "required": ["sounds", "title"]})(by_sound),
        tool("search_sounds", "Search the user's sound libraries by keywords, by a description of the sound, or both. "
             "Returns a page of results for you to read; the user does not see them.",
             {"type": "object", "properties": {**_SEARCH_ARGS,
                 "limit": {"type": "integer", "description": "How many to return (default 15, at most 40)."},
                 "offset": {"type": "integer", "description": "Skip this many, to see further results."}}})(wrap(_search)),
        tool("show_all_matches", "Put every sound that matches one or more searches in the app's main list (up to "
             f"{ALL_SHOWN}), without you choosing among them, and get back how many there are and what they are "
             "made up of. For requests for a kind of sound (\"prairie sounds\", \"all the door slams\"). Give "
             "several searches to cover synonyms; their results are combined.",
             {"type": "object", "properties": {
                 "searches": {"type": "array", "items": {"type": "object", "properties": _SEARCH_ARGS}},
                 "title": {**_STR, "description": "A few words naming the list."}},
              "required": ["searches", "title"]})(show_all),
        tool("sounds_inside", "Look inside one recording. It finds the separate sounds in it (the takes in a file "
             "of many hits; or, for a recording that runs on, its 10-second stretches) and for each gives the time, "
             "what the matching model hears it as, and measurements: attack, lead-in, how fast it dies away, where "
             "its energy sits, how deep, bright and hard it is out of 100, and whether it ends dry or rings on. "
             "With `meaning`, each is also rated against that description. "
             "Use it to find which hit in a file is the one wanted, and to check that a candidate sounds the way "
             "its name suggests. Takes from a few seconds to half a minute.",
             {"type": "object", "properties": {**_SOUND,
                 "meaning": {**_STR, "description": "How the wanted sound sounds, as for search_sounds."},
                 "not_like": _SEARCH_ARGS["not_like"] | {"description": "What it must not be; each part gets a score for each."},
                 "limit": {"type": "integer", "description": "How many parts at most, the loudest (default 24, at most 48)."}}})(wrap(_inside)),
        tool("look_at_sound", "See a picture of a sound, or of a stretch of it: waveform, level in dB, and a "
             "spectrogram, with the separate sounds numbered, and with it what the matching model hears in each sound "
             "in view and its measurements. The picture shows what those cannot: what leads into a hit and what "
             "trails after it, a tone, a ring, a room or reverb tail, background noise, what else is in the "
             "recording. Give start_seconds and end_seconds for a close-up of one hit. For a few candidates, not "
             "for every result.",
             {"type": "object", "properties": _SOUND})(look),
        tool("clean_parts", "What is in a long recording, 10 seconds at a time (engines, voices, birds, water, wind, "
             "insects), and its stretches without the things you name. For a recording that is right but for something "
             "that comes into it.", {"type": "object", "properties": {"sound_id": {"type": "integer"}, "without": {
                 "type": "array", "items": {"type": "string", "enum": list(traits.HAS)}}}, "required": ["sound_id"]})(wrap(_clean_parts)),
        tool("mark_not_this", "Mark sounds the user turned down in what they wrote, as pressing X on them would.",
             {"type": "object", "properties": {"sound_ids": _IDS, "wanted": {**_STR, "description": "What they were looking "
                 "for, in a few words."}}, "required": ["sound_ids", "wanted"]})(turn_down),
        tool("layer_sounds", "Put a few sounds in the app's Layers tray, to be played together (a bed, water, birds, a "
             "distant horn). Replaces what is in the tray.", {"type": "object", "properties": {"layers": {"type": "array", "items": {
                 "type": "object", "properties": {"sound_id": {"type": "integer"}, "level_db": {**_NUM, "description": "0 is as "
                 "recorded; -12 sits well behind."}, "start_seconds": _NUM, "end_seconds": _NUM}, "required": ["sound_id"]}}},
              "required": ["layers"]})(layer),
        tool("similar_sounds", "Find sounds that sound like a given sound (compares the audio).",
             {"type": "object", "properties": {"sound_id": {"type": "integer"}, "limit": {"type": "integer"}},
              "required": ["sound_id"]})(wrap(_similar)),
        tool("sound_details", "Full description, keywords, file path and use history of sounds.",
             {"type": "object", "properties": {"sound_ids": _IDS}, "required": ["sound_ids"]})(
            wrap(lambda a: "\n".join(_line(r, full=True) for r in _kinds(_rows(a["sound_ids"][:40]))) or "No such sounds.")),
        tool("library_overview", "List the libraries, categories and collections, with how many sounds each has, and "
             "how much of the library sound matching covers.",
             {"type": "object", "properties": {}})(wrap(_overview)),
        tool("my_activity", "Sounds the user dragged into their DAW, starred as a favorite, marked as \"not this\" "
             "(with the search or list they were in), or listened to recently, most telling first, with how often "
             "and whether each was one of your picks.", {"type": "object", "properties": {
                 "kind": {"type": "string", "enum": ["dragged", "played", "favorited", "turned_down"], "description": "Leave out for all."},
                 "days": {**_NUM, "description": "How far back to look (default 30)."},
                 "picks_only": {"type": "boolean", "description": "Only sounds you put in the list in some chat."},
                 "limit": {"type": "integer"}}})(wrap(_my_activity)),
        tool("choose_file", "Open a file picker on the user's Mac so they can choose a file; returns its path.",
             {"type": "object", "properties": {"kind": {"type": "string", "enum": ["video", "audio"],
              "description": "video: a video to spot. audio: a sound to find matches for."}},
              "required": ["kind"]})(wrap(_choose_file)),
        tool("sounds_like_file", "Find library sounds that sound like an audio file from anywhere on the user's Mac "
             "(a temp sound, a bounce, a reference clip; a video's sound track works too). Compares the audio.",
             {"type": "object", "properties": {"path": {**_STR, "description": "Full path of the file."},
                                               "limit": {"type": "integer"}}, "required": ["path"]})(wrap(_like_file)),
        tool("spot_video", "Spot a video: list what needs sound from its picture and find library candidates for "
             "each cue. Writes a cue sheet, markers and a SoundCraft session, and puts the candidates in a collection.",
             {"type": "object", "properties": {
                 "video": {**_STR, "description": "Full path of the video file."},
                 "collection": {**_STR, "description": "Collection for the candidates (default \"Spot: <video name>\")."},
                 "start_timecode": {**_STR, "description": "Timecode of the first frame, e.g. 01:00:00:00."},
                 "screenplay": {**_STR, "description": "Path of a text file with the screenplay, if the user has one."},
                 "shot_list": {**_STR, "description": "Path of a text file with the shot list, if the user has one."},
                 "candidates": {"type": "integer", "description": "Candidates per cue (default 5)."},
                 "redo": {"type": "boolean", "description": "Describe the video again instead of reusing the cues "
                                                           "saved by an earlier run. Only when the user asks."}},
              "required": ["video"]})(spot_video),
        tool("show_sounds", "Put sounds in the app's main list, in the order given, so the user can audition and "
             "drag them.", {"type": "object", "properties": {
                 "sound_ids": _IDS, "title": {**_STR, "description": "A few words naming the list."},
                 "start_seconds": {"type": "array", "items": _NUM, "description": "Optional, in the same order as "
                                   "sound_ids: where in each file the part you mean starts (0 for the start). The "
                                   "list then plays each sound from there."}},
                 "required": ["sound_ids", "title"]})(show),
        tool("open_in_soundcraft", "Open a spotted video's session in the SoundCraft app (a free, open-source DAW): "
             "the video, a marker per cue, each cue's best candidate on a track and the alternates on playlists. "
             "Only when the user asks.", {"type": "object", "properties": {
                 "video": {**_STR, "description": "The spotted video's name or path. Leave out for the latest one."}}})(open_soundcraft),
        tool("add_to_collection", "Add sounds to a collection, creating the collection if it does not exist. "
             "Only when the user asks.", {"type": "object", "properties": {"collection": _STR, "sound_ids": _IDS},
                                          "required": ["collection", "sound_ids"]})(collect),
    ]


def _activity(name: str, a: dict) -> str:
    """One line telling the user what Claude is doing."""
    what = name.rsplit("__", 1)[-1]
    if what == "search_sounds":
        return "Searching: " + " · ".join([str(a[k]) for k in ("query", "meaning") if a.get(k)]
                                           + (["not like " + ", ".join(_not_like(a))] if _not_like(a) else [])
                                           + ([f"more like {len(_ids(a, 'more_like'))} you liked"] if _ids(a, "more_like") else [])
                                           + ([f"less like {len(_ids(a, 'less_like'))} you turned down"] if _ids(a, "less_like") else []))
    if what == "find_by_sound":
        t = _traits(a)
        kept = [f"with {x}" for x in t["has"]] + [f"no {x}" for x in t["without"]] + [t[k] for k in ("distance", "room", "place") if t[k]]
        return "Searching by sound: " + "; ".join(str(x) for x in (a.get("sounds") or [])[:3]) + (f" ({', '.join(kept)})" if kept else "")
    if what in ("sounds_inside", "look_at_sound"):
        which = f"#{a['sound_id']}" if a.get("sound_id") is not None else os.path.basename(str(a.get("path") or "a file"))
        return ("Listening inside " if what == "sounds_inside" else "Looking at a picture of ") + which
    return {"similar_sounds": f"Finding sounds like #{a.get('sound_id')}", "sound_details": "Reading details",
            "library_overview": "Looking over the libraries", "clean_parts": f"Going through #{a.get('sound_id')} for clean parts",
            "mark_not_this": "Noting what was not right", "layer_sounds": "Putting sounds in the Layers tray", "my_activity": "Checking what you used and marked",
            "choose_file": "Waiting for you to choose a file",
            "sounds_like_file": "Listening to the file and finding sounds like it", "spot_video": "Spotting the video", "open_in_soundcraft": "Opening the session in SoundCraft", "show_sounds": "Putting picks in the list", "show_all_matches": "Putting every match in the list",
            "add_to_collection": f"Adding to {a.get('collection')}"}.get(what, what)


# ---------------------------------------------------------------- saved chats

def _chats() -> sqlite3.Connection:
    config.HOME.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(CHATS_DB, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript("""
        CREATE TABLE IF NOT EXISTS chats (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, created REAL NOT NULL,
                                          updated REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY,
            chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            role TEXT NOT NULL, text TEXT NOT NULL, picks TEXT NOT NULL DEFAULT '[]', error TEXT, created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS messages_chat ON messages (chat_id, id);
        CREATE TABLE IF NOT EXISTS activity (id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, kind TEXT NOT NULL,
                                             created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS activity_file ON activity (file_id, kind);
        CREATE TABLE IF NOT EXISTS judged (id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, verdict TEXT NOT NULL,
            wanted TEXT NOT NULL DEFAULT '' COLLATE NOCASE, chat_id INTEGER, created REAL NOT NULL,
            UNIQUE (file_id, wanted));
    """)
    return c


def turned_down() -> dict[int, list[str]]:
    """Every sound the user marked "not this", with what each was not right for (the words of the search or the
    title of the list it was in; "" when there was neither)."""
    out: dict[int, list[str]] = {}
    try:
        with closing(_chats()) as c:
            for r in c.execute("SELECT file_id, wanted FROM judged WHERE verdict = 'no' ORDER BY created"):
                out.setdefault(r["file_id"], []).append(r["wanted"])
    except sqlite3.Error:
        pass   # a search must not fail for want of these
    return out


def turned_down_for(*wanted: str) -> list[int]:
    """The sounds turned down for exactly this: a search with these words, or a list with this title."""
    said = [" ".join(w.split()) for w in wanted if w and w.strip()]
    if not said:
        return []
    try:
        with closing(_chats()) as c:
            return [r[0] for r in c.execute(f"SELECT DISTINCT file_id FROM judged WHERE verdict = 'no' AND wanted IN "
                                            f"({','.join('?' * len(said))}) ORDER BY created", said)]
    except sqlite3.Error:
        return []


def _marked_since(chat_id: int) -> str:
    """What the user starred and turned down since the assistant's last reply in this chat, as a note for it."""
    with closing(_chats()) as c:
        since = c.execute("SELECT MAX(created) FROM messages WHERE chat_id = ? AND role = 'claude'", (chat_id,)).fetchone()[0]
        if since is None:
            return ""
        no = [(r["file_id"], r["wanted"]) for r in c.execute(
            "SELECT file_id, wanted FROM judged WHERE verdict = 'no' AND created > ? ORDER BY created", (since,))]
        did = {k: [r[0] for r in c.execute("SELECT file_id FROM activity WHERE kind = ? AND created > ? GROUP BY file_id "
                                           "ORDER BY MIN(created)", (k, since))] for k in ("played", "dragged")}
    from . import api
    with api.conn() as c:
        yes = [r[0] for r in c.execute("SELECT file_id FROM collection_items WHERE collection_id = ? AND added_at > "
                                       "datetime(?, 'unixepoch') ORDER BY added_at", (search.FAVORITES_ID, since))]
    did["played"] = [i for i in did["played"] if i not in did["dragged"]]
    rows = {r["id"]: r for r in _rows([*yes, *(i for i, _ in no), *did["dragged"], *did["played"]][:80])}
    name = lambda i: f"#{i} {rows[i]['name']}"
    notes = []
    if yes := [i for i in yes if i in rows][:20]:
        notes.append("starred as a favorite: " + "; ".join(map(name, yes)))
    if no := [(i, w) for i, w in no if i in rows][:20]:
        notes.append("marked as not this: " + "; ".join(name(i) + (f" (in: {w})" if w else "") for i, w in no))
    for kind, words in (("dragged", "dragged into their DAW: "), ("played", "listened to: ")):
        if ids := [i for i in did[kind] if i in rows][:20]:
            notes.append(words + "; ".join(map(name, ids)))
    return f"[Since your last reply the user {'. And '.join(notes)}]" if notes else ""


def _new_chat(first_message: str) -> int:
    title = (first_message.splitlines() or [""])[0][:80] or "Chat"
    now = time.time()
    with closing(_chats()) as c, c:
        return c.execute("INSERT INTO chats (title, created, updated) VALUES (?,?,?)", (title, now, now)).lastrowid


def _save(chat_id: int, role: str, text: str, picks: list | None = None, error: str | None = None):
    now = time.time()
    with closing(_chats()) as c, c:
        c.execute("INSERT INTO messages (chat_id, role, text, picks, error, created) VALUES (?,?,?,?,?,?)",
                  (chat_id, role, text, json.dumps(picks or []), error, now))
        c.execute("UPDATE chats SET updated = ? WHERE id = ?", (now, chat_id))


def _messages(chat_id: int) -> list[dict]:
    with closing(_chats()) as c:
        return [{"role": r["role"], "text": r["text"], "picks": json.loads(r["picks"]), "error": r["error"]}
                for r in c.execute("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))]


def _dragged() -> set[int]:
    with closing(_chats()) as c:
        return {r[0] for r in c.execute("SELECT DISTINCT file_id FROM activity WHERE kind = 'dragged'")}


def _snippet(text: str, word: str, around: int = 45) -> str:
    at = text.lower().find(word.lower())
    if at < 0:
        return ""
    a, b = max(0, at - around), min(len(text), at + len(word) + around)
    if a:
        a = text.find(" ", a, at) + 1 or a   # start on a whole word
    return ("…" if a else "") + " ".join(text[a:b].split()) + ("…" if b < len(text) else "")


def _history(chat_id: int) -> str:
    """What was said so far in a saved chat, for Claude to read when the chat is picked up again."""
    lines = []
    for m in _messages(chat_id)[-40:]:
        text = m["text"] if len(m["text"]) <= 3000 else m["text"][:3000] + "..."
        shown = "".join(f"\n(You put a list in the app, {p['title']!r}: {', '.join(f'#{i}' for i in p['ids'][:40])})"
                        for p in m["picks"])
        lines.append(f"{'User' if m['role'] == 'user' else 'You'}: {text}{shown}")
    if not lines:
        return ""
    return "[This chat is being picked up again. What was said before:\n\n" + "\n\n".join(lines) + "]\n\n"


# ---------------------------------------------------------------- one conversation

class Conversation:
    """One Claude session. A single task owns the SDK client from connect to disconnect (the SDK requires that);
    requests hand it a message and read the events it sends back."""

    def __init__(self, chat_id: int, history: str = ""):
        self.chat_id = chat_id
        self.history = history                        # earlier turns of a saved chat; goes in front of the first message
        self.reply: dict | None = None                # Claude's answer in the turn in progress, saved when it ends
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.out: asyncio.Queue[dict] | None = None   # events of the turn in progress; None between turns
        self.client = None
        self.stopped = False
        self.task = asyncio.create_task(self._run())

    @property
    def alive(self) -> bool:
        return not self.task.done()

    def ask(self, prompt: str) -> asyncio.Queue:
        self.out, self.stopped = asyncio.Queue(), False
        self.reply = {"text": "", "picks": [], "error": None}
        self.inbox.put_nowait(self.history + prompt)
        self.history = ""
        return self.out

    def _emit(self, event: dict):
        if self.out is None:
            return
        self.out.put_nowait(event)
        if event["type"] == "text":
            self.reply["text"] += event["text"]
        elif event["type"] == "show":
            self.reply["picks"].append({k: event[k] for k in ("ids", "title", "soundcraft", "starts", "grouped") if k in event})
        elif event["type"] == "error":
            self.reply["error"] = event["message"]

    def _end(self, event: dict):
        """Finish the turn. The answer is saved here, not by the request, so it is kept if the window goes away."""
        self._emit(event)
        reply, self.reply, self.out = self.reply, None, None
        if reply and (reply["text"] or reply["picks"] or reply["error"]):
            try:
                _save(self.chat_id, "claude", reply["text"], reply["picks"], reply["error"])
            except sqlite3.Error:
                pass

    def _options(self):
        from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server
        tools = _tools(self._emit, self.chat_id)
        config.HOME.mkdir(parents=True, exist_ok=True)
        return ClaudeAgentOptions(
            model=MODEL, system_prompt=SYSTEM, cwd=str(config.HOME), include_partial_messages=True,
            tools=[],                                   # none of Claude Code's own tools (files, shell, web)
            mcp_servers={"sfx": create_sdk_mcp_server("sfx", tools=tools)},
            allowed_tools=[f"mcp__sfx__{t.name}" for t in tools],
            permission_mode="dontAsk",                  # anything not listed above is refused, not asked about
            setting_sources=[],                         # ignore the user's Claude Code settings, memory and plugins
            strict_mcp_config=True,                     # and any MCP servers or connectors configured elsewhere
            extra_args={"no-session-persistence": None},
            env={"MCP_TOOL_TIMEOUT": "7200000"},        # spotting a long video is one tool call that runs for minutes
        )

    async def _run(self):
        from claude_agent_sdk import ClaudeSDKClient
        try:
            async with ClaudeSDKClient(self._options()) as client:
                self.client = client
                while True:
                    await self._turn(client, await self.inbox.get())
        except asyncio.CancelledError:
            self._end({"type": "done"})
            raise
        except Exception as e:  # the SDK raises its own errors for a missing program, a dead process, bad output
            self._end({"type": "error", "message": _explain(str(e) or type(e).__name__)})
        finally:
            self.client = None

    async def _turn(self, client, prompt: str):
        from claude_agent_sdk import AssistantMessage, ResultMessage, StreamEvent, TextBlock, ToolUseBlock
        await client.query(prompt)
        streamed = wrote = False
        async for msg in client.receive_response():
            if isinstance(msg, StreamEvent):
                ev = msg.event
                if ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "text" and wrote:
                    self._emit({"type": "text", "text": "\n\n"})
                elif ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                    self._emit({"type": "text", "text": ev["delta"]["text"]})
                    streamed = wrote = True
            elif isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock) and not streamed and block.text:
                        self._emit({"type": "text", "text": ("\n\n" if wrote else "") + block.text})
                        wrote = True
                    elif isinstance(block, ToolUseBlock):
                        self._emit({"type": "tool", "label": _activity(block.name, block.input)})
                streamed = False
            elif isinstance(msg, ResultMessage):
                if msg.is_error and not self.stopped:
                    said = msg.result or msg.subtype
                    self._end({"type": "error", "message": _explain("" if wrote else said)})
                else:
                    self._end({"type": "done"})

    async def stop(self):
        if _spot_stop is not None:
            _spot_stop.set()
        if self.out is not None and self.client is not None:
            self.stopped = True
            await self.client.interrupt()

    def close(self):
        if _spot_stop is not None:
            _spot_stop.set()
        self.task.cancel()


def _explain(message: str) -> str:
    low = message.lower()
    if "log in" in low or "login" in low or "authenticat" in low or "api key" in low:
        return (f"{message} Claude is not signed in on this computer. Click Sign in to Claude below, sign in with "
                "your Claude account in the browser, then ask again.").strip()
    return message


def cli_path() -> str:
    """The Claude Code program that came with the SDK package (used to sign in and to check the sign-in)."""
    # Found without importing the package: that pulls in some 250 modules, which a start-up has no use for.
    from importlib.util import find_spec
    spec = find_spec("claude_agent_sdk")
    found = sorted(Path(spec.origin).parent.glob("_bundled/claude*")) if spec and spec.origin else []
    if not found:
        raise FileNotFoundError("claude-agent-sdk has no bundled Claude Code program on this computer; "
                                "install Claude Code and run `claude auth login` instead")
    return str(found[0])


# ---------------------------------------------------------------- routes

router = APIRouter()
_current: Conversation | None = None


class ChatMessage(BaseModel):
    message: str
    selected: list[int] = []
    chat_id: int | None = None   # a saved chat to continue; none starts a new one


_account_seen: tuple[float, dict] | None = None


def account_now(fresh: bool = False) -> dict:
    """Whether Claude can be reached from this computer, and how: an API key in the environment, or the Claude
    account signed in here. Says nothing about who the account belongs to. Asking Claude Code takes a
    second or more, so a "signed in" answer is reused for a minute; "not signed in" is always asked again,
    so the app notices a sign-in straight away."""
    global _account_seen
    if os.environ.get("ANTHROPIC_API_KEY"):
        return {"signed_in": True, "method": "api_key", "plan": None}
    if not fresh and _account_seen and time.monotonic() - _account_seen[0] < 60:
        return _account_seen[1]
    try:
        got = subprocess.run([cli_path(), "auth", "status"], capture_output=True, text=True, timeout=90,
                             stdin=subprocess.DEVNULL)
        info = json.loads(got.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return {"signed_in": False, "method": None, "plan": None, "problem": str(e)[:200]}
    found = {"signed_in": bool(info.get("loggedIn")), "method": info.get("authMethod"),
             "plan": info.get("subscriptionType")}
    _account_seen = (time.monotonic(), found) if found["signed_in"] else None
    return found


NOT_SIGNED_IN = "Claude is not signed in on this computer. Click Sign in to Claude below, then ask again."


@router.get("/assistant/account")
def account():
    return account_now()


@router.post("/assistant/sign-in")
def sign_in():
    """Open a terminal window running Claude's own sign-in, which opens the browser. The app never sees the
    password or the token: Claude Code keeps the sign-in, the same way it does for its own use."""
    try:
        cli = cli_path()
    except FileNotFoundError as e:
        raise HTTPException(500, str(e))
    try:
        desktop.run_in_terminal(
            config.CACHE, "Sign in to Claude",
            "Signing SFX Librarian in to Claude. Your browser will open: sign in there with your Claude account.",
            cli, ["auth", "login"], "You can close this window and go back to SFX Librarian.")
    except OSError as e:
        raise HTTPException(500, str(e))
    return {"ok": True}


@router.post("/chat")
async def chat(body: ChatMessage):
    """Send a message; the reply streams back as server-sent events:
    chat (the id of the chat this is saved under), text (a piece of the answer), tool (what Claude is doing), show (ids for the main list), refresh, done, error."""
    global _current
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "message is empty")
    if _current is not None and _current.out is not None:
        raise HTTPException(409, "The assistant is still answering.")
    if not (await asyncio.to_thread(account_now))["signed_in"]:
        raise HTTPException(401, NOT_SIGNED_IN)   # say so now: without an account the question fails late, or not at all
    if body.selected:
        rows = await asyncio.to_thread(_rows, body.selected[:10])
        if rows:
            names = "; ".join(f"#{r['id']} {r['name']}" for r in rows)
            text = f"[Selected in the app: {names}]\n\n{text}"
    chat_id = body.chat_id
    if chat_id is None:
        chat_id = _new_chat(body.message.strip())
    elif not any(c["id"] == chat_id for c in chats()):
        raise HTTPException(404, "That chat no longer exists.")
    else:
        try:
            if marked := await asyncio.to_thread(_marked_since, chat_id):
                text = f"{marked}\n\n{text}"
        except sqlite3.Error:
            pass   # a note only
    if _current is None or not _current.alive or _current.chat_id != chat_id:
        if _current is not None:
            _current.close()
        _current = Conversation(chat_id, _history(chat_id))
    _save(chat_id, "user", body.message.strip())
    out = _current.ask(text)

    async def events():
        yield f"data: {json.dumps({'type': 'chat', 'id': chat_id})}\n\n"
        while True:
            event = await out.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] in ("done", "error"):
                return

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/chat/stop")
async def chat_stop():
    if _current is not None:
        await _current.stop()
    return {"ok": True}


@router.post("/chat/reset")
async def chat_reset():
    """End the conversation in progress. What was said stays saved."""
    global _current
    if _current is not None:
        _current.close()
        _current = None
    return {"ok": True}


@router.get("/chats")
def chats(q: str = ""):
    """Saved chats, most recent first. With `q`, only chats where every word occurs in the title or in something
    that was said; `hit` is then a piece of the first message that has the first word."""
    words = q.split()[:8]
    like = lambda w: "%" + w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    has = ("(c.title LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM messages x WHERE x.chat_id = c.id "
           "AND x.text LIKE ? ESCAPE '\\'))")
    with closing(_chats()) as c:
        found = [dict(r) for r in c.execute(
            "SELECT c.id, c.title, c.updated, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS messages "
            f"FROM chats c {'WHERE ' + ' AND '.join([has] * len(words)) if words else ''} ORDER BY c.updated DESC",
            [like(w) for w in words for _ in (0, 1)])]
        for chat in found if words else ():
            row = c.execute("SELECT text FROM messages WHERE chat_id = ? AND text LIKE ? ESCAPE '\\' ORDER BY id LIMIT 1",
                            (chat["id"], like(words[0]))).fetchone()
            chat["hit"] = _snippet(row["text"], words[0]) if row else ""
    return found


class Rename(BaseModel):
    title: str


@router.patch("/chats/{chat_id}")
def chat_rename(chat_id: int, body: Rename):
    title = " ".join(body.title.split())[:80]
    if not title:
        raise HTTPException(400, "A chat needs a title.")
    with closing(_chats()) as c, c:
        if not c.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id)).rowcount:
            raise HTTPException(404, "That chat no longer exists.")
    return {"ok": True, "title": title}


class Judged(BaseModel):
    file_id: int
    no: bool                    # True: mark as "not this"; False: take every such mark off this sound
    wanted: str = ""            # what it is not right for: the words of the search, or the title of the list
    chat_id: int | None = None


@router.post("/judged")
def judge(body: Judged):
    """Mark a sound as not the one wanted, or take the mark off. The assistant reads these (my_activity, and a note
    with the user's next message), and a search with the same words puts the sound last and leans away from
    sounds like it."""
    wanted = " ".join(body.wanted.split())[:200]
    with closing(_chats()) as c, c:
        if body.no:
            c.execute("INSERT INTO judged (file_id, verdict, wanted, chat_id, created) VALUES (?, 'no', ?, ?, ?) "
                      "ON CONFLICT (file_id, wanted) DO UPDATE SET created = excluded.created, chat_id = excluded.chat_id",
                      (body.file_id, wanted, body.chat_id, time.time()))
        else:
            c.execute("DELETE FROM judged WHERE file_id = ?", (body.file_id,))
    return {"ok": True}


@router.get("/judged")
def judged():
    """The sounds marked "not this", newest first: [{"file_id", "name", "wanted", "created"}]."""
    with closing(_chats()) as c:
        marks = c.execute("SELECT file_id, wanted, created FROM judged WHERE verdict = 'no' ORDER BY created DESC").fetchall()
    rows = {r["id"]: r for r in _rows(list({m["file_id"] for m in marks}))}
    return {"judged": [{"file_id": m["file_id"], "name": rows[m["file_id"]]["name"], "wanted": m["wanted"],
                        "created": m["created"]} for m in marks if m["file_id"] in rows]}


class Activity(BaseModel):
    ids: list[int]
    kind: str


@router.post("/activity")
def activity(body: Activity):
    """The app reports what the user did with sounds (played = listened for a couple of seconds, dragged = dropped
    into another program), so the assistant can see which sounds they end up using."""
    if body.kind not in ("played", "dragged"):
        raise HTTPException(400, "kind must be played or dragged")
    now = time.time()
    with closing(_chats()) as c, c:
        c.executemany("INSERT INTO activity (file_id, kind, created) VALUES (?,?,?)",
                      [(i, body.kind, now) for i in body.ids[:500]])
    return {"ok": True}


@router.get("/chats/{chat_id}")
def chat_get(chat_id: int):
    with closing(_chats()) as c:
        row = c.execute("SELECT id, title, updated FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if not row:
        raise HTTPException(404, "That chat no longer exists.")
    return {**dict(row), "messages": _messages(chat_id)}


@router.delete("/chats/{chat_id}")
def chat_delete(chat_id: int):
    global _current
    if _current is not None and _current.chat_id == chat_id:
        _current.close()
        _current = None
    with closing(_chats()) as c, c:
        c.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    return {"ok": True}
