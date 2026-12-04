"""Tolerant reader for the metadata chunks of WAV / RF64 / BW64 files.

Vendors write these chunks with mixed encodings and odd padding, so every
decode here is lossy-tolerant and no chunk is trusted to be well formed.
"""
from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET

_MAX_CHUNK = 4 * 1024 * 1024  # never read a metadata chunk bigger than this
_WANTED = {b"bext", b"iXML", b"LIST"}


def _text(raw: bytes) -> str:
    raw = raw.split(b"\x00", 1)[0]
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    return ""


def _xml_text(raw: bytes) -> str:
    raw = raw.rstrip(b"\x00 \r\n\t")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    for enc in ("utf-8", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def read_chunks(path: str) -> dict[bytes, bytes]:
    """Return the raw bytes of the bext, iXML and LIST/INFO chunks."""
    out: dict[bytes, bytes] = {}
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64", b"BW64") or head[8:12] != b"WAVE":
            return out
        rf64 = head[:4] != b"RIFF"
        data_size64 = None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"ds64" and size >= 24:
                body = f.read(size)
                data_size64 = struct.unpack("<Q", body[8:16])[0]
                if size & 1:
                    f.seek(1, 1)
                continue
            if cid == b"data" and rf64 and size == 0xFFFFFFFF and data_size64 is not None:
                size = data_size64
            if cid in _WANTED and size <= _MAX_CHUNK:
                body = f.read(size)
                if cid == b"LIST":
                    if body[:4] == b"INFO":
                        out[b"INFO"] = body[4:]
                else:
                    out.setdefault(cid, body)
                if size & 1:
                    f.seek(1, 1)
            else:
                f.seek(size + (size & 1), 1)
    return out


def parse_bext(body: bytes) -> dict[str, str]:
    if len(body) < 256:
        return {}
    d = {"description": _text(body[:256])}
    if len(body) >= 320:
        d["originator"] = _text(body[256:288])
        d["originator_ref"] = _text(body[288:320])
    return {k: v for k, v in d.items() if v}


_INFO_KEYS = {
    b"INAM": "title", b"ICMT": "comment", b"IKEY": "keywords", b"IART": "artist",
    b"IGNR": "genre", b"IPRD": "product", b"ISBJ": "subject", b"ICOP": "copyright",
    b"ISRC": "source",
}


def parse_info(body: bytes) -> dict[str, str]:
    d: dict[str, str] = {}
    pos = 0
    while pos + 8 <= len(body):
        cid, size = body[pos:pos + 4], struct.unpack("<I", body[pos + 4:pos + 8])[0]
        val = body[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)
        key = _INFO_KEYS.get(cid)
        if key and (t := _text(val)):
            d[key] = t
    return d


def parse_ixml(body: bytes) -> dict[str, str]:
    """Flatten iXML into {TAG: text}; sub-blocks become BLOCK.TAG (e.g. USER.CATID)."""
    text = _xml_text(body)
    start = text.find("<")
    if start < 0:
        return {}
    text = text[start:]
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        # Broken XML is common; fall back to pulling simple leaf tags out by regex.
        return {m.group(1).upper(): m.group(2).strip()
                for m in re.finditer(r"<([A-Za-z_][\w.-]*)>([^<>]+)</\1>", text) if m.group(2).strip()}
    out: dict[str, str] = {}

    def walk(node: ET.Element, prefix: str) -> None:
        for child in node:
            tag = child.tag.split("}")[-1].upper()
            key = f"{prefix}{tag}"
            if len(child):
                walk(child, f"{tag}.")
            elif child.text and child.text.strip():
                out.setdefault(key, child.text.strip())
                out.setdefault(tag, child.text.strip())

    walk(root, "")
    return out


def read_wav_metadata(path: str) -> dict[str, dict[str, str]]:
    chunks = read_chunks(path)
    return {
        "bext": parse_bext(chunks.get(b"bext", b"")),
        "info": parse_info(chunks.get(b"INFO", b"")),
        "ixml": parse_ixml(chunks[b"iXML"]) if b"iXML" in chunks else {},
    }
