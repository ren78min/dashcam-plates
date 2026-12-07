"""SQLite storage. One DB per output directory; safe to re-run (incremental)."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)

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

# Columns added after v0.1 — migrated in place so existing databases keep their results.
MIGRATIONS = {
    "videos": {"name": "TEXT"},
    "sightings": {"best_vt": "REAL", "box": "TEXT", "shot": "TEXT", "shot_tried": "INTEGER"},
}


def connect(out_dir: Path) -> sqlite3.Connection:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out_dir / "plates.db")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    for table, cols in MIGRATIONS.items():
        have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, typ in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    # back-fill file names for rows created by v0.1
    for r in con.execute("SELECT id, path FROM videos WHERE name IS NULL").fetchall():
        con.execute("UPDATE videos SET name=? WHERE id=?", (Path(r["path"]).name, r["id"]))
    con.execute("CREATE INDEX IF NOT EXISTS v_name ON videos(name, size)")
    con.commit()
    return con


def _find(con: sqlite3.Connection, path: Path):
    """Find a video row by absolute path, else by file name + size (file was moved/copied)."""
    p = str(path.resolve())
    row = con.execute("SELECT * FROM videos WHERE path=?", (p,)).fetchone()
    if row:
        return row
    size = path.stat().st_size
    return con.execute("SELECT * FROM videos WHERE name=? AND size=? ORDER BY status='done' DESC",
                       (path.name, size)).fetchone()


def is_done(con: sqlite3.Connection, path: Path) -> bool:
    """A video counts as analysed when a finished row has the same file name and size.

    The path and modification time are deliberately NOT required to match, so moving,
    renaming the folder, re-mounting a disk or copying the files elsewhere never triggers
    a re-scan. (Dashcam file names contain the timestamp, so name + size is unique.)
    """
    row = _find(con, path)
    if not row or row["status"] != "done" or row["size"] != path.stat().st_size:
        return False
    p = str(path.resolve())
    if row["path"] != p:  # remember the new location (used to re-open the video for screenshots)
        clash = con.execute("SELECT id FROM videos WHERE path=?", (p,)).fetchone()
        if not clash:
            con.execute("UPDATE videos SET path=? WHERE id=?", (p, row["id"]))
            con.commit()
            log.debug("%s moved, path updated", path.name)
    return True


def clear_video(con: sqlite3.Connection, path: Path) -> int:
    """Remove previous results for a video, return (new or existing) video id."""
    p = str(path.resolve())
    st = path.stat()
    row = _find(con, path)
    if row:
        vid = row["id"]
        con.execute("DELETE FROM gps WHERE video_id=?", (vid,))
        con.execute("DELETE FROM sightings WHERE video_id=?", (vid,))
        con.execute("UPDATE videos SET path=?, name=?, size=?, mtime=?, status=NULL, error=NULL "
                    "WHERE id=?", (p, path.name, st.st_size, st.st_mtime, vid))
    else:
        vid = con.execute("INSERT INTO videos(path, name, size, mtime) VALUES (?,?,?,?)",
                          (p, path.name, st.st_size, st.st_mtime)).lastrowid
    return vid
