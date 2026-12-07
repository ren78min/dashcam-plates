"""Process one video: decode -> GPS overlay + plates -> tracks -> sightings in SQLite."""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

import cv2

from .config import Config
from .db import clear_video
from .normalize import format_score
from .overlay import OverlayReader
from .plates import PlateReader, crop_with_margin
from .tracker import PlateTracker, accept, vote
from .video import iter_frames, probe, start_time_from_filename

log = logging.getLogger(__name__)


def process_video(path: Path, cfg: Config, reader: PlateReader,
                  con: sqlite3.Connection, out_dir: Path) -> dict:
    t0 = time.time()
    info = probe(path)
    log.info("▶ %s  (%dx%d %s, %.0fs)", path.name, info.width, info.height,
             info.codec, info.duration)
    vid = clear_video(con, path)
    con.commit()

    overlay = OverlayReader(cfg)
    tracker = PlateTracker(cfg)
    # Keep the frame of each track's best read so we can save an evidence crop.
    best_frames: dict[int, tuple[float, object]] = {}  # track_id -> (score, crop)
    n_frames = n_reads = 0
    last_log = time.time()

    for vt, frame in iter_frames(info, cfg.sample_fps, cfg.hwaccel):
        n_frames += 1
        overlay.offer(vt, frame)
        reads = reader.read(vt, frame)
        n_reads += len(reads)
        tracker.update(vt, reads)
        if cfg.save_crops:
            for t in tracker.active:
                r = t.last
                if r.vt == vt:
                    s = r.width * (0.5 + r.conf)
                    if t.id not in best_frames or s > best_frames[t.id][0]:
                        best_frames[t.id] = (s, crop_with_margin(frame, r.box))
        if time.time() - last_log > 15:
            log.info("   %s: %.0f/%.0fs decoded, %d plate reads so far",
                     path.name, vt, info.duration, n_reads)
            last_log = time.time()

    if n_frames == 0:
        raise RuntimeError("no frames decoded")

    gps = overlay.finish()
    tracks = tracker.finish()

    crop_dir = out_dir / "crops" / path.stem
    rows = []
    rejected = 0
    for t in tracks:
        v = vote(t, cfg)
        if not accept(v, cfg):
            rejected += 1
            log.debug("   rejected track %d: %s", t.id, v)
            continue
        mid = (t.reads[0].vt + t.reads[-1].vt) / 2
        lat, lon, speed = gps.at(mid)
        epoch, local = gps.local_time(mid)
        if local is None:  # no overlay -> fall back to filename timestamp
            st = start_time_from_filename(path)
            if st:
                from datetime import timedelta
                local = (st + timedelta(seconds=round(mid))).strftime("%Y-%m-%d %H:%M:%S") + " (file)"
        regions = [r.region for r in t.reads if r.region]
        region = max(set(regions), key=regions.count) if regions else None
        crop_rel = None
        if cfg.save_crops and t.id in best_frames:
            crop_dir.mkdir(parents=True, exist_ok=True)
            fn = crop_dir / f"{int(mid):05d}s_{v.plate}_{t.id}.jpg"
            cv2.imwrite(str(fn), best_frames[t.id][1])
            crop_rel = str(fn.relative_to(out_dir))
        rows.append((vid, v.plate, v.conf, v.n_reads, v.agree, v.variants,
                     format_score(v.plate), region, t.reads[0].vt, t.reads[-1].vt,
                     epoch, local, lat, lon, speed, crop_rel))
        log.info("   🚗 %-8s conf=%.2f reads=%-3d @%5.1fs  %s  %s",
                 v.plate, v.conf, v.n_reads, mid, local or "?",
                 f"{lat:.5f},{lon:.5f}" if lat is not None else "no-gps")

    con.executemany(
        "INSERT INTO sightings(video_id, plate, conf, n_reads, agree, variants, format_ok, "
        "region, vt_start, vt_end, epoch, local, lat, lon, speed, crop) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.executemany(
        "INSERT INTO gps(video_id, vt, epoch, local, lat, lon, speed) VALUES (?,?,?,?,?,?,?)",
        [(vid, s.vt, s.epoch, s.local, s.lat, s.lon, s.speed) for s in gps.samples])
    dt = time.time() - t0
    con.execute(
        "UPDATE videos SET status='done', duration=?, frames=?, gps_points=?, sightings=?, "
        "start_local=?, proc_seconds=?, processed_at=datetime('now') WHERE id=?",
        (info.duration, n_frames, len(gps.samples), len(rows),
         gps.samples[0].local if gps.samples else None, dt, vid))
    con.commit()
    log.info("✔ %s: %d frames, %d reads, %d tracks -> %d sightings (%d rejected), "
             "%d GPS points, %.1fs (%.1fx realtime)",
             path.name, n_frames, n_reads, len(tracks), len(rows), rejected,
             len(gps.samples), dt, info.duration / dt if dt else 0)
    return {"sightings": len(rows), "seconds": dt}
