"""Read the burned-in GPS/time overlay and build a clean, interpolatable track.

Expected overlay text (the dashcam app's format):
    2026-11-24 08:19:02 EST  45.53217°N 73.55253°W  35 km/h
"""

from __future__ import annotations

import bisect
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytesseract

from .config import Config

log = logging.getLogger(__name__)

# Tolerant of OCR noise: degree sign may read as ° o º * or vanish; spacing may vary.
_OVERLAY_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})\s*(?P<time>\d{2}:\d{2}:\d{2})\s*(?P<tz>[A-Z]{2,5})?\s*"
    r"(?P<lat>\d{1,2}\.\d{3,7})\s*[°ºo*]?\s*(?P<ns>[NS])\s*"
    r"(?P<lon>\d{1,3}\.\d{3,7})\s*[°ºo*]?\s*(?P<ew>[EW])"
    r"(?:\s*(?P<speed>\d{1,3})\s*km\s*/?\s*h)?"
)

TZ_OFFSETS = {  # common North-American abbreviations; extend as needed
    "UTC": 0, "GMT": 0,
    "NST": -3.5, "NDT": -2.5, "AST": -4, "ADT": -3, "EST": -5, "EDT": -4,
    "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
}


@dataclass
class GpsSample:
    vt: float             # video time (s)
    epoch: float          # absolute time (unix seconds) if tz known, else naive-as-UTC
    local: str            # local time string as shown in overlay, e.g. "2026-11-24 08:19:02 EST"
    lat: float
    lon: float
    speed: float | None


def parse_overlay(text: str) -> dict | None:
    m = _OVERLAY_RE.search(text.replace("\n", " "))
    if not m:
        return None
    try:
        dt = datetime.strptime(f"{m['date']} {m['time']}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    lat = float(m["lat"]) * (-1 if m["ns"] == "S" else 1)
    lon = float(m["lon"]) * (-1 if m["ew"] == "W" else 1)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    tz = m["tz"] or ""
    off = TZ_OFFSETS.get(tz)
    aware = dt.replace(tzinfo=timezone(timedelta(hours=off))) if off is not None \
        else dt.replace(tzinfo=timezone.utc)
    return {
        "epoch": aware.timestamp(),
        "local": f"{m['date']} {m['time']}" + (f" {tz}" if tz else ""),
        "lat": lat, "lon": lon,
        "speed": float(m["speed"]) if m["speed"] else None,
    }


def crop_overlay(frame: np.ndarray, cfg: Config) -> np.ndarray:
    h, w = frame.shape[:2]
    roi = frame[int(h * cfg.overlay_y0):int(h * cfg.overlay_y1),
                int(w * cfg.overlay_x0):int(w * cfg.overlay_x1)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # white text on dark bar -> black text on white for tesseract
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def ocr_overlay(img: np.ndarray) -> str:
    return pytesseract.image_to_string(img, config="--psm 7")


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class OverlayReader:
    """Collects overlay crops during decoding and OCRs them in a thread pool."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pool = ThreadPoolExecutor(max_workers=max(1, cfg.overlay_workers))
        self.futures: list[tuple[float, object]] = []
        self._next_vt = 0.0

    def offer(self, vt: float, frame: np.ndarray) -> None:
        if vt + 1e-6 >= self._next_vt:
            self._next_vt = vt + self.cfg.overlay_interval_s
            img = crop_overlay(frame, self.cfg)
            self.futures.append((vt, self.pool.submit(ocr_overlay, img)))

    def finish(self) -> "GpsTrack":
        raw: list[GpsSample] = []
        bad = 0
        for vt, fut in self.futures:
            try:
                text = fut.result()
            except Exception as e:  # tesseract crash etc.
                log.debug("overlay OCR failed at %.1fs: %s", vt, e)
                bad += 1
                continue
            p = parse_overlay(text)
            if p is None:
                bad += 1
                log.debug("unparsable overlay at %.1fs: %r", vt, text.strip())
                continue
            raw.append(GpsSample(vt=vt, **p))
        self.pool.shutdown()
        track = GpsTrack.build(raw, self.cfg.max_plausible_kmh)
        log.info("GPS overlay: %d read, %d unreadable, %d rejected as implausible",
                 len(raw), bad, len(raw) - len(track.samples))
        return track


class GpsTrack:
    def __init__(self, samples: list[GpsSample], time_offset: float | None):
        self.samples = samples
        self._vts = [s.vt for s in samples]
        self.time_offset = time_offset   # epoch = vt + time_offset

    @classmethod
    def build(cls, raw: list[GpsSample], max_kmh: float) -> "GpsTrack":
        if not raw:
            return cls([], None)
        # Absolute-time offset = median(epoch - vt): robust to a few misread timestamps.
        offs = sorted(s.epoch - s.vt for s in raw)
        offset = offs[len(offs) // 2]
        # Drop samples whose timestamp disagrees with the video clock by > 3 s.
        cand = [s for s in raw if abs((s.epoch - s.vt) - offset) <= 3.0]
        # Drop position outliers: implausible speed relative to BOTH neighbours.
        keep: list[GpsSample] = []
        for i, s in enumerate(cand):
            def ok(o: GpsSample) -> bool:
                dt = max(abs(o.vt - s.vt), 1.0)
                return haversine_m(s.lat, s.lon, o.lat, o.lon) / dt * 3.6 <= max_kmh
            nbrs = [cand[j] for j in (i - 1, i + 1) if 0 <= j < len(cand)]
            if not nbrs or any(ok(o) for o in nbrs):
                keep.append(s)
        return cls(keep, offset)

    def at(self, vt: float) -> tuple[float | None, float | None, float | None]:
        """Interpolated (lat, lon, speed) at video time vt."""
        if not self.samples:
            return None, None, None
        i = bisect.bisect_left(self._vts, vt)
        if i <= 0:
            s = self.samples[0]
            return s.lat, s.lon, s.speed
        if i >= len(self.samples):
            s = self.samples[-1]
            return s.lat, s.lon, s.speed
        a, b = self.samples[i - 1], self.samples[i]
        f = (vt - a.vt) / (b.vt - a.vt) if b.vt > a.vt else 0.0
        sp = None
        if a.speed is not None and b.speed is not None:
            sp = a.speed + f * (b.speed - a.speed)
        return a.lat + f * (b.lat - a.lat), a.lon + f * (b.lon - a.lon), sp

    def local_time(self, vt: float) -> tuple[float | None, str | None]:
        """(epoch, local-time string with tz abbreviation) at video time vt."""
        if self.time_offset is None or not self.samples:
            return None, None
        ref = self.samples[0]
        epoch = vt + self.time_offset
        # Re-use the overlay's own local representation by shifting the first sample.
        base = datetime.strptime(ref.local[:19], "%Y-%m-%d %H:%M:%S")
        shifted = base + timedelta(seconds=round(epoch - ref.epoch))
        tz = ref.local[20:]
        return epoch, shifted.strftime("%Y-%m-%d %H:%M:%S") + (f" {tz}" if tz else "")
