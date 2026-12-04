"""Write the index's metadata back into audio files so other tools see it.

This is the only code that modifies library files, so it is deliberately
conservative:
  * WAV: the new file is written beside the original, the audio and format
    chunks are compared byte-for-byte against the original, and only then is
    the original replaced (atomically). Any doubt raises Skip and the original
    is left untouched.
  * FLAC: tags are updated through mutagen, which leaves the audio frames alone;
    the stream's own audio checksum is compared before and after.
  * Fields are only added or updated, never removed. Other chunks and tags are kept.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import struct
import xml.etree.ElementTree as ET

from . import riff

FIELDS = ("cat_id", "category", "subcategory", "fx_name", "description", "keywords", "library")
_IXML_TAG = {"cat_id": "CATID", "category": "CATEGORY", "subcategory": "SUBCATEGORY", "fx_name": "FXNAME",
             "description": "DESCRIPTION", "keywords": "KEYWORDS", "library": "LIBRARY"}
_FLAC_TAG = {"cat_id": "CATID", "category": "GENRE", "subcategory": "SUBCATEGORY", "fx_name": "FXNAME",
             "description": "DESCRIPTION", "keywords": "KEYWORDS", "library": "ORGANIZATION"}


class Skip(Exception):
    """The file was left untouched, for the stated reason."""


def _clean(fields: dict) -> dict[str, str]:
    return {k: str(v).strip() for k, v in fields.items() if k in FIELDS and v is not None and str(v).strip()}


# --- WAV ---------------------------------------------------------------------

def _scan_chunks(f) -> list[tuple[bytes, int, int]]:
    """[(id, body_offset, size)] of a plain RIFF/WAVE file."""
    head = f.read(12)
    if len(head) < 12 or head[8:12] != b"WAVE":
        raise Skip("not a WAV file")
    if head[:4] != b"RIFF":
        raise Skip("RF64/BW64 files are not supported for write-back")
    end = f.seek(0, os.SEEK_END)
    pos, out = 12, []
    while pos + 8 <= end:
        f.seek(pos)
        cid, size = struct.unpack("<4sI", f.read(8))
        if pos + 8 + size > end:
            if cid == b"data":
                size = end - pos - 8  # a truncated final data chunk is common and harmless
            else:
                raise Skip(f"damaged chunk {cid!r}")
        out.append((cid, pos + 8, size))
        pos += 8 + size + (size & 1)
    if not any(c[0] == b"data" for c in out) or not any(c[0] == b"fmt " for c in out):
        raise Skip("no audio data found")
    return out


def _fit_utf8(text: str, limit: int) -> bytes:
    raw = text.encode("utf-8")[:limit]
    return raw.decode("utf-8", "ignore").encode("utf-8")  # do not cut a character in half


def _new_bext(body: bytes, description: str) -> bytes:
    return _fit_utf8(description, 256).ljust(256, b"\x00") + body[256:]


def _new_ixml(body: bytes | None, fields: dict[str, str]) -> bytes:
    if body is None:
        root = ET.Element("BWFXML")
        ET.SubElement(root, "IXML_VERSION").text = "1.61"
    else:
        text = riff._xml_text(body)
        start = text.find("<BWFXML")
        if start < 0:
            raise Skip("existing iXML is not in a form that can be updated safely")
        try:
            root = ET.fromstring(text[start:])
        except ET.ParseError:
            raise Skip("existing iXML is malformed; not rewriting it")
    user = root.find("USER")
    if user is None:
        user = ET.SubElement(root, "USER")
    for key, value in fields.items():
        node = user.find(_IXML_TAG[key])
        if node is None:
            node = ET.SubElement(user, _IXML_TAG[key])
        node.text = value
    if "description" in fields:
        node = root.find("BEXT/BWF_DESCRIPTION")
        if node is not None:
            node.text = fields["description"]
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")


def _digest(f, offset: int, size: int) -> str:
    h = hashlib.blake2b(digest_size=16)
    f.seek(offset)
    left = size
    while left > 0:
        block = f.read(min(1 << 20, left))
        if not block:
            break
        h.update(block)
        left -= len(block)
    return h.hexdigest()


def _audio_digests(f, chunks) -> dict[bytes, str]:
    return {cid: _digest(f, off, size) for cid, off, size in chunks if cid in (b"data", b"fmt ")}


def write_wav(path: str, fields: dict, dry_run: bool = False) -> bool:
    fields = _clean(fields)
    current = riff.read_wav_metadata(path)
    ix = current["ixml"]
    todo = {k: v for k, v in fields.items() if ix.get(f"USER.{_IXML_TAG[k]}") != v}
    bext_stale = "description" in fields and bool(current["bext"]) and \
        current["bext"].get("description", "") != _fit_utf8(fields["description"], 256).decode("utf-8")
    if not todo and not bext_stale:
        return False
    if dry_run:
        return True
    tmp = path + ".sfx-writing"
    try:
        with open(path, "rb") as src:
            chunks = _scan_chunks(src)
            replaced: dict[int, bytes] = {}
            seen_ixml = False
            for i, (cid, off, size) in enumerate(chunks):
                if cid == b"bext" and "description" in fields and size >= 256 and b"bext" not in [chunks[j][0] for j in replaced]:
                    src.seek(off)
                    replaced[i] = _new_bext(src.read(size), fields["description"])
                elif cid == b"iXML" and not seen_ixml:
                    seen_ixml = True
                    src.seek(off)
                    replaced[i] = _new_ixml(src.read(size), fields)
            extra = None if seen_ixml else _new_ixml(None, fields)
            total = 4 + sum(8 + (len(replaced[i]) if i in replaced else size) + ((len(replaced[i]) if i in replaced else size) & 1)
                            for i, (_c, _o, size) in enumerate(chunks))
            if extra is not None:
                total += 8 + len(extra) + (len(extra) & 1)
            if total > 0xFFFFFFFF:
                raise Skip("file would exceed the 4 GB WAV limit")
            with open(tmp, "wb") as dst:
                dst.write(b"RIFF" + struct.pack("<I", total) + b"WAVE")
                for i, (cid, off, size) in enumerate(chunks):
                    if i in replaced:
                        body = replaced[i]
                        dst.write(cid + struct.pack("<I", len(body)) + body + (b"\x00" if len(body) & 1 else b""))
                        continue
                    dst.write(cid + struct.pack("<I", size))
                    src.seek(off)
                    left = size
                    while left > 0:
                        block = src.read(min(1 << 20, left))
                        if not block:
                            raise Skip("could not read the whole file")
                        dst.write(block)
                        left -= len(block)
                    if size & 1:
                        dst.write(b"\x00")
                if extra is not None:
                    dst.write(b"iXML" + struct.pack("<I", len(extra)) + extra + (b"\x00" if len(extra) & 1 else b""))
                dst.flush()
                os.fsync(dst.fileno())
            before = _audio_digests(src, chunks)
        with open(tmp, "rb") as check:
            after = _audio_digests(check, _scan_chunks(check))
        if before != after:
            raise Skip("verification failed: audio in the rewritten copy does not match the original")
        back = riff.read_wav_metadata(tmp)["ixml"]
        if any(back.get(f"USER.{_IXML_TAG[k]}") != v for k, v in fields.items()):
            raise Skip("verification failed: tags did not read back")
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
        return True
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# --- FLAC --------------------------------------------------------------------

def write_flac(path: str, fields: dict, dry_run: bool = False) -> bool:
    from mutagen.flac import FLAC

    fields = _clean(fields)
    try:
        f = FLAC(path)
    except Exception as e:
        raise Skip(f"cannot read FLAC tags: {e}")
    todo = {}
    for key, value in fields.items():
        tag = _FLAC_TAG[key]
        if (f.get(tag) or [None])[0] != value:
            todo[tag] = value
    if not todo:
        return False
    if dry_run:
        return True
    audio_md5, samples = f.info.md5_signature, f.info.total_samples
    for tag, value in todo.items():
        f[tag] = [value]
    f.save()
    after = FLAC(path)
    if after.info.md5_signature != audio_md5 or after.info.total_samples != samples:
        raise RuntimeError("FLAC audio signature changed after writing tags")  # should be impossible
    return True


def write(path: str, fields: dict, dry_run: bool = False) -> bool:
    """Write fields into the file. True if it changed (or would change, for a dry run)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".bwf"):
        return write_wav(path, fields, dry_run)
    if ext == ".flac":
        return write_flac(path, fields, dry_run)
    raise Skip(f"write-back is not supported for {ext} files")
