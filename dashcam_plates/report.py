"""Turn sightings in SQLite into encounter / vehicle / place CSV files."""

from __future__ import annotations

import csv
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
    """Open for writing; if the file is locked (e.g. open in Excel on Windows/WSL),
    write a time-stamped copy next to it instead of failing."""
    try:
        return path, open(path, "w", **kw)
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        log.warning("%s is locked (open in Excel?) — writing %s instead", path.name, alt.name)
        return alt, open(alt, "w", **kw)


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    _, fh = open_for_write(path, newline="", encoding="utf-8-sig")  # BOM -> Excel shows UTF-8
    with fh as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build_reports(con: sqlite3.Connection, out_dir: Path, cfg: Config) -> dict:
    """Build encounters from the DB and write the web report (and CSVs if cfg.write_csv)."""
    def write(path: Path, header: list[str], rows: list[list]) -> None:
        if cfg.write_csv:
            _write(path, header, rows)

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

    # ---- 3. encounters.csv ----
    enc_rows = []
    for e in sorted(encounters, key=lambda e: (e["epoch"] or 0, e["plate"])):
        b, f0 = e["best"], e["sightings"][0]   # first sighting = when/where; best = evidence
        enc_rows.append([
            e["plate"], e["local"], _f(e["lat"], 6), _f(e["lon"], 6), e["place"],
            _f(f0["speed"], 0), Path(f0["video"]).name, _f(f0["vt_start"], 1),
            _f(e["conf"], 3), e["reads"], len(e["sightings"]), b["variants"],
            b["format_ok"], b["region"] or "", " ".join(similar.get(e["plate"], [])),
            e["shot"] or "", b["crop"] or "", _maps(e["lat"], e["lon"]),
        ])
    write(out_dir / "encounters.csv",
           ["plate", "time", "lat", "lon", "place_id", "speed_kmh", "video", "video_time_s",
            "confidence", "reads", "sightings", "ocr_variants", "format_ok", "region",
            "possible_same_as", "screenshot", "crop", "map"], enc_rows)

    # ---- 4. vehicles.csv (one row per plate) + repeat_vehicles.csv ----
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for e in encounters:
        by_plate[e["plate"]].append(e)
    veh_rows = []
    for p, es in by_plate.items():
        es.sort(key=lambda e: e["epoch"] or 0)
        days = {(e["local"] or "")[:10] for e in es if e["local"]}
        plcs = [e["place"] for e in es if e["place"]]
        veh_rows.append([
            p, len(es), len(days), len(set(plcs)), es[0]["local"] or "", es[-1]["local"] or "",
            _f(max(e["conf"] for e in es), 3),
            " ; ".join(f"{e['local']} @{e['place'] or '?'}" for e in es),
            " ".join(similar.get(p, [])),
        ])
    veh_rows.sort(key=lambda r: (-r[1], -r[3], r[0]))
    vhdr = ["plate", "encounters", "distinct_days", "distinct_places", "first_seen",
            "last_seen", "max_confidence", "history", "possible_same_as"]
    write(out_dir / "vehicles.csv", vhdr, veh_rows)
    repeat = [r for r in veh_rows if r[1] >= 2]
    write(out_dir / "repeat_vehicles.csv", vhdr, repeat)

    # ---- 5. places.csv ----
    pl_plates: dict[str, set] = defaultdict(set)
    pl_count: dict[str, int] = defaultdict(int)
    for e in geo:
        pl_plates[e["place"]].add(e["plate"])
        pl_count[e["place"]] += 1
    write(out_dir / "places.csv",
           ["place_id", "lat", "lon", "encounters", "distinct_plates", "map"],
           [[f"P{i + 1:04d}", _f(p["lat"], 6), _f(p["lon"], 6), pl_count[f"P{i + 1:04d}"],
             len(pl_plates[f"P{i + 1:04d}"]), _maps(p["lat"], p["lon"])]
            for i, p in enumerate(places)])

    stats = {"sightings": len(rows), "encounters": len(encounters), "plates": len(by_plate),
             "repeat_plates": len(repeat), "places": len(places)}
    from .html_report import write_html
    write_html(out_dir, encounters, by_plate, similar, stats,
               con.execute("SELECT COUNT(*) FROM videos WHERE status='done'").fetchone()[0])
    log.info("Reports written to %s%s: %s", out_dir, " (incl. CSV)" if cfg.write_csv else "", stats)
    return stats


def _f(x, nd):
    return "" if x is None else (f"{x:.{nd}f}" if nd else f"{x:.0f}")


def _maps(lat, lon) -> str:
    return "" if lat is None else f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"
