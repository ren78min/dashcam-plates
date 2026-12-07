"""SQLite storage. One DB per output directory; safe to re-run (incremental)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id           INTEGER PRIMARY KEY,
    path         TEXT UNIQUE NOT NULL,
    size         INTEGER,
    mtime        REAL,
    status       TEXT,            -- 'done' | 'error'
    error        TEXT,
    duration     REAL,
    frames       INTEGER,
    gps_points   INTEGER,
    sightings    INTEGER,
    start_local  TEXT,
    proc_seconds REAL,
    processed_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS gps (
    video_id INTEGER, vt REAL, epoch REAL, local TEXT,
    lat REAL, lon REAL, speed REAL
);
CREATE INDEX IF NOT EXISTS gps_v ON gps(video_id);
CREATE TABLE IF NOT EXISTS sightings (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER,
    plate      TEXT,
    conf       REAL,
    n_reads    INTEGER,
    agree      REAL,
    variants   TEXT,
    format_ok  INTEGER,
    region     TEXT,
    vt_start   REAL,
    vt_end     REAL,
    epoch      REAL,
    local      TEXT,
    lat        REAL,
    lon        REAL,
    speed      REAL,
    crop       TEXT
);
CREATE INDEX IF NOT EXISTS s_plate ON sightings(plate);
CREATE INDEX IF NOT EXISTS s_v ON sightings(video_id);
"""


def connect(out_dir: Path) -> sqlite3.Connection:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out_dir / "plates.db")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def is_done(con: sqlite3.Connection, path: Path) -> bool:
    st = path.stat()
    row = con.execute("SELECT size, mtime, status FROM videos WHERE path=?",
                      (str(path.resolve()),)).fetchone()
    return bool(row and row["status"] == "done" and row["size"] == st.st_size
                and abs(row["mtime"] - st.st_mtime) < 1)


def clear_video(con: sqlite3.Connection, path: Path) -> int:
    """Remove previous results for a video, return (new or existing) video id."""
    p = str(path.resolve())
    st = path.stat()
    row = con.execute("SELECT id FROM videos WHERE path=?", (p,)).fetchone()
    if row:
        vid = row["id"]
        con.execute("DELETE FROM gps WHERE video_id=?", (vid,))
        con.execute("DELETE FROM sightings WHERE video_id=?", (vid,))
        con.execute("UPDATE videos SET size=?, mtime=?, status=NULL, error=NULL WHERE id=?",
                    (st.st_size, st.st_mtime, vid))
    else:
        vid = con.execute("INSERT INTO videos(path, size, mtime) VALUES (?,?,?)",
                          (p, st.st_size, st.st_mtime)).lastrowid
    return vid
