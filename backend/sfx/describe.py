"""The vision step of spotting: still frames per shot go to Claude, which lists what needs sound.

The frames, and the screenplay and shot list when given, go to Anthropic. It runs only when a video is
spotted without a cue file. Two ways to reach Claude: the Anthropic API (needs an API key or `ant auth login`),
or the Claude Code sign-in the in-app assistant uses (the claude.ai subscription), through the Agent SDK.
"""
from __future__ import annotations

import base64
import json

DEFAULT_MODEL = "claude-opus-5-5"
KINDS = ["ambience", "hard_effect", "foley"]

SYSTEM = """You are spotting sound effects for a film edit. The sound editor has a picture-locked cut \
and a large library of commercial sound effects. For each shot you are shown a few still frames in \
order, with the shot's start and end time in seconds from the start of the video. From them, list the \
sound effects the shot needs. The editor will audition candidates for each cue in their DAW and place \
the keepers by hand, so a cue is a prompt to go looking for a sound, not a final decision.

What to list:
- ambience: the background of the location (room tone, city street, forest at night, rain). One \
ambience cue should run for as long as the location does, across shots. When consecutive shots stay \
in the same place, give one cue from the first shot's start to the last shot's end, not one per shot.
- hard_effect: a distinct sound with a visible or implied source (door slam, car pass, gunshot, \
phone ring, glass break).
- foley: sounds of people moving and handling things (footsteps on a surface, cloth, setting down a cup).
Leave out dialogue, voices and music; other people handle those. Leave out sounds nobody would \
notice missing. A quiet two-second insert may need nothing beyond the ambience that already covers it.

You only see a few frames per shot, so you cannot know exactly when something happens. Estimate \
the in and out times from where the frames fall, keep them inside the shots you were shown, and say \
in the note when the timing is a guess or when a sound is implied but not visible.

Each cue is searched in the library two ways, so write both fields for the search, not for a reader:
- keywords: 1 to 3 plain words that would literally appear in a sound library's file name or \
description, most important first, e.g. "door wood slam", "footsteps gravel", "rain window", \
"traffic city". Generic nouns and materials; no adjectives of mood, no character names.
- description: one short sentence describing how it sounds, as a library would caption the \
recording, e.g. "Heavy wooden door slams shut in a large reverberant hall". This is matched by an \
audio-text model against the sounds themselves, so describe the sound, not the story.
title is a few words for the editor's marker list, e.g. "Door slam, hallway"."""

SCHEMA = {
    "type": "object",
    "properties": {
        "cues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shot": {"type": "integer", "description": "number of the shot where the cue starts"},
                    "kind": {"type": "string", "enum": KINDS},
                    "start": {"type": "number", "description": "seconds from the start of the video"},
                    "end": {"type": "number", "description": "seconds from the start of the video"},
                    "title": {"type": "string"},
                    "keywords": {"type": "string"},
                    "description": {"type": "string"},
                    "note": {"type": "string", "description": "timing caveats or context for the editor; may be empty"},
                },
                "required": ["shot", "kind", "start", "end", "title", "keywords", "description", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["cues"],
    "additionalProperties": False,
}


class DescribeError(Exception):
    pass


def batches(shots: list[dict], max_images: int = 24, max_shots: int = 10) -> list[list[dict]]:
    """Consecutive shots grouped into requests, so the model sees neighbouring shots together."""
    out, cur, images = [], [], 0
    for s in shots:
        n = len(s["frames"])
        if cur and (images + n > max_images or len(cur) >= max_shots):
            out.append(cur)
            cur, images = [], 0
        cur.append(s)
        images += n
    if cur:
        out.append(cur)
    return out


def _on_subscription(system: str, content: list[dict], model: str) -> tuple[list[dict], dict]:
    """One describe request on the subscription. Returns (cues, usage)."""
    got, usage = ask_subscription(system, content, model, SCHEMA)
    if not isinstance(got.get("cues"), list):
        raise DescribeError("Claude did not return a cue list")
    return got["cues"], usage


def ask_subscription(system: str, content: list[dict] | str, model: str, schema: dict) -> tuple[dict, dict]:
    """One request through the Agent SDK, signed in the way the in-app assistant is, answered as JSON that
    follows `schema`. Returns (answer, usage). Raises DescribeError."""
    import asyncio

    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    from . import config

    async def prompt():
        yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}

    async def ask():
        config.HOME.mkdir(parents=True, exist_ok=True)
        options = ClaudeAgentOptions(
            model=model, system_prompt=system, cwd=str(config.HOME), tools=[], permission_mode="dontAsk",
            setting_sources=[], strict_mcp_config=True, output_format={"type": "json_schema", "schema": schema},
            extra_args={"no-session-persistence": None})
        result = None
        async for msg in query(prompt=prompt(), options=options):
            if isinstance(msg, ResultMessage):
                result = msg
        return result

    try:
        result = asyncio.run(ask())
    except Exception as e:   # the SDK's own errors: no Claude Code program, the process died, unreadable output
        raise DescribeError(str(e) or type(e).__name__) from e
    if result is None:
        raise DescribeError("Claude gave no answer")
    if result.is_error:
        raise DescribeError(str(result.result or result.subtype))
    got = result.structured_output
    if got is None and result.result:
        try:
            got = json.loads(result.result)
        except ValueError:
            got = None
    if not isinstance(got, dict):
        raise DescribeError("Claude did not return the answer in the form asked for")
    return got, result.usage or {}


def _system(screenplay: str | None, shot_list: str | None) -> list[dict]:
    text = SYSTEM
    if screenplay:
        text += ("\n\nThe screenplay follows. Use it to recognise scenes, locations and off-screen sounds; "
                 "the frames decide what is actually in the cut.\n<screenplay>\n" + screenplay + "\n</screenplay>")
    if shot_list:
        text += ("\n\nThe production's shot list follows. Its shot numbers are the production's own and do "
                 "not match the shot numbers given with the frames.\n<shot_list>\n" + shot_list + "\n</shot_list>")
    # The same instructions and script go out with every request; cache them so later requests are cheaper.
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _content(batch: list[dict], carried: str | None) -> list[dict]:
    content = []
    if carried:
        content.append({"type": "text", "text":
                        f"The shots just before these ended with this ambience already cued: {carried}. If the "
                        "location continues, repeat that cue with the same keywords starting at the first shot "
                        "below, and the pieces will be joined."})
    for s in batch:
        times = ", ".join(f"{f['time']:.2f}" for f in s["frames"])
        content.append({"type": "text", "text":
                        f"Shot {s['shot']}: {s['start']:.2f} to {s['end']:.2f} s "
                        f"({s['end'] - s['start']:.2f} s long). Frames at {times} s:"})
        for f in s["frames"]:
            with open(f["path"], "rb") as fh:
                data = base64.standard_b64encode(fh.read()).decode("ascii")
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    content.append({"type": "text", "text": "List the sound effect cues for these shots."})
    return content


def describe(shots: list[dict], screenplay: str | None = None, shot_list: str | None = None,
             model: str = DEFAULT_MODEL, progress=None, done: dict | None = None, save=None,
             via: str = "api") -> tuple[list[dict], dict]:
    """Returns (cues, token usage). Raises DescribeError with a message meant for the terminal.
    `via` is "api" (the Anthropic API) or "subscription" (the Claude Code sign-in, through the Agent SDK).
    `done` maps a request's first shot number to the cues already received for it in an earlier,
    interrupted run; `save(done)` is called after every request so the next run can skip it."""
    if via == "api":
        import anthropic

        try:
            client = anthropic.Anthropic()
        except anthropic.AnthropicError as e:
            raise DescribeError(f"no Anthropic credentials found ({e})") from e
    system = _system(screenplay, shot_list)
    groups = batches(shots)
    cues: list[dict] = []
    done = {} if done is None else done
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    carried = None
    for n, batch in enumerate(groups, 1):
        if progress:
            progress(n, len(groups))
        first, last = batch[0]["shot"], batch[-1]["shot"]
        lo, hi = batch[0]["start"], batch[-1]["end"]
        if str(first) in done:
            got = done[str(first)]
            cues.extend(got)
            carried = _carry(got, hi)
            continue
        if via != "api":
            got, used = _on_subscription(system[0]["text"], _content(batch, carried), model)
            for key in usage:
                usage[key] += used.get(key, 0) or 0
        else:
            try:
                # If the model declines a request, the API re-runs it on a fallback model inside the same call.
                response = client.beta.messages.create(
                    model=model, max_tokens=16000, system=system,
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                    output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                    messages=[{"role": "user", "content": _content(batch, carried)}])
            except TypeError as e:   # the SDK raises this when it finds no key or sign-in to use
                if "authentication" not in str(e).lower():
                    raise
                raise DescribeError("no Anthropic credentials found") from e
            except anthropic.AuthenticationError as e:
                raise DescribeError("the Anthropic API rejected the credentials") from e
            except anthropic.RateLimitError as e:
                raise DescribeError("rate limited by the Anthropic API; run the same command again later, "
                                    "it resumes where it stopped") from e
            except anthropic.APIStatusError as e:
                raise DescribeError(f"the Anthropic API returned an error ({e.status_code}): {e.message}") from e
            except anthropic.APIConnectionError as e:
                raise DescribeError("could not reach the Anthropic API") from e
            except anthropic.AnthropicError as e:   # includes "no credentials" raised when the request is built
                raise DescribeError(str(e)) from e
            for key in usage:
                usage[key] += getattr(response.usage, key, 0) or 0
            if response.stop_reason == "refusal":
                raise DescribeError(f"the model declined to describe shots {first}-{last}")
            if response.stop_reason == "max_tokens":
                raise DescribeError(f"the reply for shots {first}-{last} was cut off; try fewer frames per shot")
            text = next((b.text for b in response.content if b.type == "text"), None)
            if text is None:
                raise DescribeError(f"empty reply for shots {first}-{last}")
            got = json.loads(text)["cues"]
        for c in got:
            c["start"] = round(min(max(float(c["start"]), lo), hi), 3)
            c["end"] = round(min(max(float(c["end"]), c["start"]), hi), 3)
            c["shot"] = min(max(int(c["shot"]), first), last)
        cues.extend(got)
        done[str(first)] = got
        if save:
            save(done)
        carried = _carry(got, hi)
    return merge_ambiences(cues), usage


def _carry(got: list[dict], end: float) -> str | None:
    """The ambience still running at the end of a request, to tell the next request about."""
    amb = [c for c in got if c["kind"] == "ambience" and c["end"] >= end - 0.5]
    return f"\"{amb[-1]['title']}\" (keywords: {amb[-1]['keywords']})" if amb else None


def merge_ambiences(cues: list[dict]) -> list[dict]:
    """Join ambience cues with the same keywords that meet end to start (one location split across requests)."""
    cues = sorted(cues, key=lambda c: (c["start"], c["kind"] != "ambience"))
    out: list[dict] = []
    open_amb: dict[str, dict] = {}
    for c in cues:
        key = " ".join(c["keywords"].lower().split())
        prev = open_amb.get(key) if c["kind"] == "ambience" else None
        if prev is not None and c["start"] <= prev["end"] + 0.5:
            prev["end"] = max(prev["end"], c["end"])
            continue
        out.append(c)
        if c["kind"] == "ambience":
            open_amb[key] = c
    return out
