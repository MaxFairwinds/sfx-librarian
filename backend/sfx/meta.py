"""Read technical info and descriptive metadata for one audio file."""
from __future__ import annotations

import hashlib
import os
import re

import soundfile as sf

from . import riff, ucs

_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}
_SAMPLE = 256 * 1024


def content_hash(path: str, size: int) -> str:
    """Identity hash used for dedupe and to recognise moved files: the file size
    plus its first 256 KB. Hashing whole files would mean reading the entire
    library on the first scan; on a spinning disk every extra read per file
    costs ~20 ms, so this deliberately touches only the block the header
    parsers read anyway."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(_SAMPLE))
    return h.hexdigest()


def _first(*vals: str | None) -> str | None:
    for v in vals:
        if v and v.strip():
            return v.strip()
    return None


def _flac_tags(path: str) -> dict[str, str]:
    try:
        import mutagen

        m = mutagen.File(path)
        if not m or not m.tags:
            return {}
        out = {}
        for k, v in m.tags.items():
            if isinstance(v, list):
                v = "; ".join(str(x) for x in v)
            out[str(k).lower()] = str(v).strip()
        return out
    except Exception:
        return {}


def camel_split(text: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)


def probe(path: str, size: int) -> dict:
    """Everything the index stores about a file. Never raises: a file that
    cannot be read is still indexed by name, with `error` set."""
    name = os.path.basename(path)
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    rec: dict = {"path": path, "name": name, "ext": ext, "size": size, "error": None}
    try:
        rec["hash"] = content_hash(path, size)
    except OSError as e:
        rec["hash"] = None
        rec["error"] = f"read: {e}"
    try:
        info = sf.info(path)
        rec.update(duration=info.duration, sample_rate=info.samplerate, channels=info.channels,
                   bit_depth=_BITS.get(info.subtype))
    except Exception as e:
        rec.update(duration=None, sample_rate=None, channels=None, bit_depth=None)
        rec["error"] = f"decode: {str(e)[:200]}"

    ix: dict[str, str] = {}
    bext: dict[str, str] = {}
    info_tags: dict[str, str] = {}
    tags: dict[str, str] = {}
    try:
        if ext in (".wav", ".bwf"):
            m = riff.read_wav_metadata(path)
            ix, bext, info_tags = m["ixml"], m["bext"], m["info"]
        elif ext in (".flac", ".mp3", ".ogg"):
            tags = _flac_tags(path)
    except Exception:
        pass

    fn = ucs.parse_filename(stem)
    cat_id = _first(ix.get("USER.CATID"), ix.get("CATID"), tags.get("catid"), fn.get("cat_id"))
    cat_from_id = ucs.split_catid(cat_id) if cat_id else None
    category = _first(ix.get("USER.CATEGORY"), ix.get("CATEGORY"), tags.get("genre") if tags.get("catid") else None,
                      fn.get("category"), cat_from_id[0] if cat_from_id else None, info_tags.get("genre"),
                      tags.get("genre"))
    description = _first(ix.get("USER.DESCRIPTION"), ix.get("DESCRIPTION"), ix.get("BWF_DESCRIPTION"),
                         bext.get("description"), info_tags.get("comment"), tags.get("description"),
                         tags.get("comment"))
    rec["meta"] = {
        "cat_id": cat_id,
        "category": category.upper() if category else None,
        "subcategory": _first(ix.get("USER.SUBCATEGORY"), ix.get("SUBCATEGORY"), tags.get("subcategory")),
        "fx_name": _first(ix.get("USER.FXNAME"), ix.get("FXNAME"), tags.get("fxname"), fn.get("fx_name")),
        "description": description,
        "keywords": _first(ix.get("USER.KEYWORDS"), ix.get("KEYWORDS"), info_tags.get("keywords"),
                           tags.get("keywords")),
        "creator": _first(ix.get("USER.CREATORID"), ix.get("USER.DESIGNER"), fn.get("creator"),
                          info_tags.get("artist"), tags.get("artist")),
        "library": _first(ix.get("USER.LIBRARY"), ix.get("LIBRARY"), info_tags.get("product"),
                          tags.get("organization"), tags.get("album")),
    }
    return rec
