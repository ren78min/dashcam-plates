"""Per-encounter screenshots: pick the clearest frame of a plate and save it for the web report."""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .plates import PlateRead, PlateReader

log = logging.getLogger(__name__)


def sharpness(frame: np.ndarray, box) -> float:
    """Laplacian variance of the plate area, normalised to a fixed height (motion-blur detector)."""
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (max(8, int(g.shape[1] * 48 / max(g.shape[0], 1))), 48))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def clarity(frame: np.ndarray, r: PlateRead) -> float:
    """Higher = better screenshot: big plate, confident OCR, not blurred."""
    s = sharpness(frame, r.box)
    return min(r.width, 260) * (0.3 + r.conf) * (0.4 + min(s / 400.0, 1.0))


def render_shot(frame: np.ndarray, box, width: int) -> np.ndarray:
    """Downscaled frame with the plate boxed, plus a magnified plate inset in the corner."""
    h, w = frame.shape[:2]
    img = frame.copy()
    x1, y1, x2, y2 = box
    pad = max(4, (x2 - x1) // 6)
    cv2.rectangle(img, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), (0, 220, 255), 3)
    # magnified inset (top-right)
    mx, my = int((x2 - x1) * 0.25), int((y2 - y1) * 0.35)
    crop = frame[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]
    if crop.size:
        iw = int(w * 0.24)
        ih = int(crop.shape[0] * iw / crop.shape[1])
        if ih > 0 and ih < h // 2:
            inset = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_CUBIC)
            ox, oy = w - iw - 16, 16
            img[oy:oy + ih, ox:ox + iw] = inset
            cv2.rectangle(img, (ox, oy), (ox + iw, oy + ih), (0, 220, 255), 3)
    if width and w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return img


def save_shot(out_dir: Path, video: Path, vt: float, plate: str, img: np.ndarray, tag) -> str:
    d = out_dir / "shots" / video.stem
    d.mkdir(parents=True, exist_ok=True)
    fn = d / f"{int(vt):05d}s_{plate}_{tag}.jpg"
    cv2.imwrite(str(fn), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(fn.relative_to(out_dir))


# ---------------------------------------------------------------------------------------
# Back-fill for sightings recorded before screenshots existed (v0.1 databases)
# ---------------------------------------------------------------------------------------

def _frames_window(path: Path, w: int, h: int, t0: float, t1: float, fps: float, hw: list[str]):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *hw, "-ss", f"{max(0, t0):.2f}",
           "-i", str(path), "-t", f"{max(0.5, t1 - t0):.2f}", "-vf", f"fps={fps}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n, size = 0, w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield max(0, t0) + n / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            n += 1
    finally:
        p.stdout.close()
        p.wait()


def _similar(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return sum(x == y for x, y in zip(a, b)) / max(len(a), len(b))


def backfill_shots(con: sqlite3.Connection, out_dir: Path, cfg: Config,
                   reader: PlateReader | None) -> int:
    """Create screenshots for sightings that have none, by re-reading only their time window."""
    from .video import probe

    rows = con.execute(
        "SELECT s.id, s.plate, s.vt_start, s.vt_end, v.path FROM sightings s "
        "JOIN videos v ON v.id = s.video_id WHERE v.status='done' AND s.shot IS NULL "
        "AND COALESCE(s.shot_tried, 0) = 0 ORDER BY v.path, s.vt_start").fetchall()
    if not rows:
        return 0
    missing = [r for r in rows if not Path(r["path"]).exists()]
    if missing:
        log.warning("Screenshots: %d sightings belong to videos that are no longer at their "
                    "recorded path (scan their folder again to update it)", len(missing))
    rows = [r for r in rows if Path(r["path"]).exists()]
    if not rows:
        return 0
    if reader is None:
        reader = PlateReader(cfg)
    log.info("Screenshots: creating %d missing screenshots from earlier scans ...", len(rows))
    from .video import _hw_args
    hw = _hw_args(cfg.hwaccel)
    infos: dict[str, object] = {}
    done = 0
    t_start = last = time.time()
    for i, r in enumerate(rows, 1):
        path = Path(r["path"])
        info = infos.get(r["path"]) or infos.setdefault(r["path"], probe(path))
        t0 = r["vt_start"] - 0.3
        t1 = min(r["vt_end"] + 0.3, t0 + cfg.shot_backfill_window_s)
        best = None
        frames = list(_frames_window(path, info.width, info.height, t0, t1, 3.0, hw))
        if not frames and hw:  # hardware decoding unavailable -> CPU from now on
            hw = []
            frames = list(_frames_window(path, info.width, info.height, t0, t1, 3.0, hw))
        for vt, frame in frames:
            for pr in reader.read(vt, frame):
                sim = _similar(pr.text, r["plate"])
                if sim < 0.6:
                    continue
                score = clarity(frame, pr) * sim
                if best is None or score > best[0]:
                    best = (score, vt, pr.box, frame.copy())
        if best:
            _, vt, box, frame = best
            shot = save_shot(out_dir, path, vt, r["plate"],
                             render_shot(frame, box, cfg.shot_width), r["id"])
            con.execute("UPDATE sightings SET shot=?, best_vt=?, box=?, shot_tried=1 WHERE id=?",
                        (shot, vt, ",".join(map(str, box)), r["id"]))
            done += 1
        else:
            con.execute("UPDATE sightings SET shot_tried=1 WHERE id=?", (r["id"],))
        if time.time() - last > 15 or i == len(rows):
            con.commit()
            el = time.time() - t_start
            log.info("   screenshots %d/%d (%.0fs elapsed, ~%.0fs left)", i, len(rows), el,
                     el / i * (len(rows) - i))
            last = time.time()
    con.commit()
    log.info("Screenshots: %d created, %d not found again (the web page shows the plate crop instead)",
             done, len(rows) - done)
    return done
