from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("SFX_HOME", REPO / "data"))
DB_PATH = HOME / "index.db"
CACHE = HOME / "cache"
UI_DIST = REPO / "app" / "dist"
HOST = "127.0.0.1"
PORT = int(os.environ.get("SFX_PORT", "47810"))

AUDIO_EXTS = {".wav", ".bwf", ".flac", ".aif", ".aiff", ".w64", ".mp3", ".ogg"}
# Formats Logic imports directly; anything else is converted to WAV before a drag.
LOGIC_NATIVE_EXTS = {".wav", ".bwf", ".aif", ".aiff"}
