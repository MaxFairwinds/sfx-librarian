from __future__ import annotations

import sqlite3

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    vendor TEXT,
    license_type TEXT,
    commercial_use INTEGER,          -- 1 yes (the default), 0 no
    access_ends TEXT,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS roots (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    source_id INTEGER NOT NULL REFERENCES sources(id)
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    ext TEXT NOT NULL,
    root_id INTEGER REFERENCES roots(id),
    source_id INTEGER REFERENCES sources(id),
    hash TEXT,
    size INTEGER,
    mtime REAL,
    duration REAL,
    sample_rate INTEGER,
    bit_depth INTEGER,
    channels INTEGER,
    dup_of INTEGER REFERENCES files(id),
    missing INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    added_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS files_hash ON files(hash);
CREATE INDEX IF NOT EXISTS files_root ON files(root_id);
CREATE INDEX IF NOT EXISTS files_source ON files(source_id);
CREATE TABLE IF NOT EXISTS metadata (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    cat_id TEXT,
    category TEXT COLLATE NOCASE,
    subcategory TEXT COLLATE NOCASE,
    fx_name TEXT,
    description TEXT,
    keywords TEXT,
    creator TEXT,
    library TEXT,
    user_edited INTEGER NOT NULL DEFAULT 0,
    auto_description INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS metadata_category ON metadata(category);
CREATE TABLE IF NOT EXISTS features (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    loudness REAL,                   -- level of the audible part, dB below full scale
    peak REAL,                       -- highest sample, dB below full scale
    brightness REAL,                 -- spectral centroid, Hz
    onset_count INTEGER,             -- not used
    noisiness REAL,                  -- spectral flatness, 0 (a few frequencies) to 1 (noise)
    pitch REAL,                      -- Hz, when the sound has one steady pitch
    tonal REAL,                      -- how periodic the sound is, 0 to 1
    attack REAL                      -- ms from 10% to 90% of the first peak
);
CREATE TABLE IF NOT EXISTS suggestions (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    category TEXT, subcategory TEXT, description TEXT, keywords TEXT,
    basis TEXT NOT NULL,             -- 'name' (read from the file and folder names) or 'sound' (from sound-alikes)
    score REAL,                      -- how well the description matches the audio (CLAP), about 0.35 for a true one
    state TEXT NOT NULL DEFAULT 'new',   -- new, applied, rejected
    applied TEXT                     -- which fields were filled in when it was applied, comma-separated
);
CREATE TABLE IF NOT EXISTS embeddings (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    seg_start REAL NOT NULL,         -- -1 = whole-file vector, otherwise the window's start in seconds
    model TEXT NOT NULL,
    vec BLOB NOT NULL,               -- float32, unit length
    PRIMARY KEY (file_id, seg_start, model)
);
CREATE TABLE IF NOT EXISTS embed_errors (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    error TEXT,
    PRIMARY KEY (file_id, model)
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS peaks (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    n INTEGER NOT NULL,
    data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS collection_items (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    added_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (collection_id, file_id)
);
CREATE INDEX IF NOT EXISTS collection_items_file ON collection_items(file_id);
CREATE TABLE IF NOT EXISTS usage (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    project TEXT NOT NULL,
    date TEXT NOT NULL DEFAULT (date('now')),
    PRIMARY KEY (file_id, project)
);
CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    name, fx_name, description, keywords, category, library, folders,
    tokenize = 'porter unicode61 remove_diacritics 2',
    prefix = '2 3 4'
);
INSERT OR IGNORE INTO collections (id, name) VALUES (1, 'Favorites');
"""

FAVORITES_ID = 1


def connect() -> sqlite3.Connection:
    config.HOME.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def write(conn: sqlite3.Connection, work, tries: int = 40) -> None:
    """Run `work()` (a few statements) and commit, waiting out another program that is writing to the index.
    The embed, analyze and suggest jobs and the app can all be writing at once."""
    for attempt in range(tries):
        try:
            work()
            conn.commit()
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == tries - 1:
                raise
            conn.rollback()


def init() -> None:
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        have = {r[1] for r in conn.execute("PRAGMA table_info(features)")}
        for col in ("noisiness", "pitch", "tonal", "attack"):   # columns added after the table first shipped
            if col not in have:
                conn.execute(f"ALTER TABLE features ADD COLUMN {col} REAL")
        # Owner's standing decision (Dec 2026): every library counts as cleared for commercial use,
        # including ones added later or indexed on another Mac. An explicit "No" set in the app is kept.
        conn.execute("UPDATE sources SET commercial_use = 1 WHERE commercial_use IS NULL")
        conn.commit()
    finally:
        conn.close()
