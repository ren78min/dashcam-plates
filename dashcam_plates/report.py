"""Turn sightings in SQLite into encounters and places for the web report."""

from __future__ import annotations

import logging
from datetime import datetime
import sqlite3
from collections import defaultdict
from pathlib import Path

from .config import Config
from .normalize import CONFUSABLE, lookalike
from .overlay import haversine_m

log = logging.getLogger(__name__)

_CANON = {c: sorted(s)[0] for s in CONFUSABLE for c in s}


def _canon(p: str) -> str:
    return "".join(_CANON.get(c, c) for c in p)


def lookalike_index(plates: list[str]) -> dict[str, list[str]]:
    """plate -> other plates that are probably OCR variants of it (symmetric-delete index)."""
    idx: dict[str, set[str]] = defaultdict(set)
    keys = {}
    for p in plates:
        ks = {"c:" + _canon(p)} | {"d:" + p[:i] + p[i + 1:] for i in range(len(p))} | {"d:" + p}
        keys[p] = ks
        for k in ks:
            idx[k].add(p)
    out = {}
    for p in plates:
        cands = set().union(*(idx[k] for k in keys[p])) - {p}
        sims = sorted(c for c in cands if lookalike(p, c))
        if sims:
            out[p] = sims
    return out


def _cluster_places(points: list[tuple[float, float]], radius: float) -> tuple[list[int], list[dict]]:
    """Greedy radius clustering. Returns (place index per point, places)."""
    places: list[dict] = []
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    cell = radius / 111_000 * 2  # degrees, generous
    labels = []
    for lat, lon in points:
        gk = (int(lat // cell), int(lon // cell))
        best, bd = None, radius
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pi in grid[(gk[0] + dx, gk[1] + dy)]:
                    p = places[pi]
                    d = haversine_m(lat, lon, p["lat"], p["lon"])
                    if d <= bd:
                        best, bd = pi, d
        if best is None:
            best = len(places)
            places.append({"lat": lat, "lon": lon, "n": 0, "slat": 0.0, "slon": 0.0})
            grid[gk].append(best)
        p = places[best]
        p["n"] += 1
        p["slat"] += lat
        p["slon"] += lon
        p["lat"], p["lon"] = p["slat"] / p["n"], p["slon"] / p["n"]
        labels.append(best)
    return labels, places


def open_for_write(path: Path, **kw):
    """Open for writing; if the file is locked (e.g. open in a Windows program under WSL),
    write a time-stamped copy next to it instead of failing."""
    try:
        return path, open(path, "w", **kw)
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        log.warning("%s is locked — writing %s instead", path.name, alt.name)
        return alt, open(alt, "w", **kw)


def build_reports(con: sqlite3.Connection, out_dir: Path, cfg: Config) -> dict:
    """Group sightings into encounters and places, then write the web report."""
    rows = con.execute(
        "SELECT s.*, v.path AS video FROM sightings s JOIN videos v ON v.id = s.video_id "
        "WHERE v.status='done' ORDER BY s.plate, COALESCE(s.epoch, 0), s.vt_start").fetchall()

    # ---- 1. merge sightings of the same plate within N minutes into one encounter ----
    encounters: list[dict] = []
    gap = cfg.encounter_merge_min * 60
    for r in rows:
        last = encounters[-1] if encounters else None
        if (last and last["plate"] == r["plate"] and r["epoch"] is not None
                and last["epoch_end"] is not None and r["epoch"] - last["epoch_end"] <= gap):
            last["epoch_end"] = r["epoch"]
            last["sightings"].append(r)
            continue
        encounters.append({"plate": r["plate"], "epoch": r["epoch"], "epoch_end": r["epoch"],
                           "sightings": [r]})
    for e in encounters:
        best = max(e["sightings"], key=lambda s: s["conf"])
        e["best"] = best
        e["conf"] = max(s["conf"] for s in e["sightings"])
        e["reads"] = sum(s["n_reads"] for s in e["sightings"])
        e["local"] = e["sightings"][0]["local"]
        with_shot = [s for s in e["sightings"] if s["shot"]]
        e["shot"] = max(with_shot, key=lambda s: s["conf"])["shot"] if with_shot else None
        e["crop"] = (e["best"]["crop"] or next((s["crop"] for s in e["sightings"] if s["crop"]), None))
        first_geo = next((s for s in e["sightings"] if s["lat"] is not None), None)
        e["lat"] = first_geo["lat"] if first_geo else None
        e["lon"] = first_geo["lon"] if first_geo else None

    # ---- 2. places ----
    geo = [e for e in encounters if e["lat"] is not None]
    labels, places = _cluster_places([(e["lat"], e["lon"]) for e in geo], cfg.place_radius_m)
    for e, l in zip(geo, labels):
        e["place"] = f"P{l + 1:04d}"
    for e in encounters:
        e.setdefault("place", "")

    plates = sorted({e["plate"] for e in encounters})
    similar = lookalike_index(plates)

    by_plate: dict[str, list[dict]] = defaultdict(list)
    for e in encounters:
        by_plate[e["plate"]].append(e)
    for es in by_plate.values():
        es.sort(key=lambda e: e["epoch"] or 0)

    stats = {"sightings": len(rows), "encounters": len(encounters), "plates": len(by_plate),
             "repeat_plates": sum(len(es) >= 2 for es in by_plate.values()), "places": len(places)}
    from .html_report import write_html
    write_html(out_dir, encounters, by_plate, similar, stats,
               con.execute("SELECT COUNT(*) FROM videos WHERE status='done'").fetchone()[0])
    log.info("Report written to %s: %s", out_dir, stats)
    return stats

