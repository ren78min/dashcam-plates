import csv
from pathlib import Path

from dashcam_plates.config import Config
from dashcam_plates.db import connect
from dashcam_plates.normalize import format_score, lookalike
from dashcam_plates.overlay import GpsSample, GpsTrack, parse_overlay
from dashcam_plates.plates import PlateRead
from dashcam_plates.report import build_reports, lookalike_index
from dashcam_plates.tracker import PlateTracker, accept, vote


def test_parse_overlay():
    p = parse_overlay("2026-11-24 08:19:02 EST  45.53217°N 73.55253°W  35 km/h\n")
    assert p["lat"] == 45.53217 and p["lon"] == -73.55253 and p["speed"] == 35
    assert p["local"] == "2026-11-24 08:19:02 EST"
    assert p["epoch"] == 1795526342  # 13:19:02 UTC
    # OCR noise: degree sign lost / misread
    assert parse_overlay("2026-11-24 08:19:02 EST 45.53217 N 73.55253oW 0 km/h")["lon"] < 0
    assert parse_overlay("garbage") is None


def test_gps_track_rejects_outlier_and_interpolates():
    base = 1795526342.0
    raw = [GpsSample(i, base + i, "2026-11-24 08:19:02 EST", 45.5 + i * 1e-4, -73.5, 30)
           for i in range(5)]
    raw[2] = GpsSample(2, base + 2, raw[2].local, 47.0, -73.5, 30)  # 160 km jump
    t = GpsTrack.build(raw, 250)
    assert len(t.samples) == 4
    lat, lon, sp = t.at(2.0)
    assert abs(lat - (45.5 + 2e-4)) < 1e-9 and sp == 30
    assert t.local_time(3)[1] == "2026-11-24 08:19:05 EST"


def _r(vt, x, text, c=0.95):
    return PlateRead(vt, (x, 500, x + 60, 530), 0.9, text, [c] * len(text), "Canada")


def test_tracker_and_vote():
    cfg = Config()
    tr = PlateTracker(cfg)
    texts = ["P36VPP", "P36VPP", "P35VPP", "P36VPP"]
    for i, t in enumerate(texts):
        # car A drifts right; car B far away with different plate
        tr.update(i * 0.2, [_r(i * 0.2, 800 + i * 5, t), _r(i * 0.2, 200, "M96ZPD")])
    tracks = tr.finish()
    assert len(tracks) == 2
    votes = sorted(vote(t, cfg).plate for t in tracks)
    assert votes == ["M96ZPD", "P36VPP"]
    assert all(accept(vote(t, cfg), cfg) for t in tracks)


def test_tracker_separates_confident_different_plates():
    cfg = Config()
    tr = PlateTracker(cfg)
    tr.update(0.0, [_r(0.0, 500, "E74RLH")])
    tr.update(0.2, [_r(0.2, 520, "M96ZPD")])  # close by, but clearly another plate
    assert len(tr.finish()) == 2


def test_formats_and_lookalikes():
    assert format_score("P36VPP") == 2 and format_score("152HZG") == 2
    assert format_score("ABCDEFG") == 0
    assert lookalike("J52HZG", "152HZG")          # 1 <-> J
    assert lookalike("CBA63C", "C8A63C")          # B <-> 8
    assert lookalike("AMP11W", "AMP1W")           # deletion
    assert not lookalike("P36VPP", "M96ZPD")
    idx = lookalike_index(["J52HZG", "152HZG", "P36VPP"])
    assert idx["J52HZG"] == ["152HZG"] and "P36VPP" not in idx


def test_reports_repeat_vehicles(tmp_path: Path):
    cfg = Config(out_dir=str(tmp_path), write_csv=True)
    con = connect(tmp_path)
    for vid, day in ((1, "2026-11-24"), (2, "2026-11-25")):
        con.execute("INSERT INTO videos(id, path, status) VALUES (?,?, 'done')", (vid, f"/v/{vid}.mp4"))
    rows = [  # video, plate, epoch, local, lat, lon
        (1, "P36VPP", 1000.0, "2026-11-24 08:00:00 EST", 45.5300, -73.5450),
        (1, "P36VPP", 1060.0, "2026-11-24 08:01:00 EST", 45.5301, -73.5451),  # same encounter
        (1, "ABC123", 1100.0, "2026-11-24 08:01:40 EST", 45.5400, -73.5600),
        (2, "P36VPP", 90000.0, "2026-11-25 08:00:00 EST", 45.5300, -73.5450),  # next day, same place
    ]
    for v, p, ep, loc, la, lo in rows:
        con.execute("INSERT INTO sightings(video_id, plate, conf, n_reads, variants, format_ok, "
                    "vt_start, epoch, local, lat, lon) VALUES (?,?,0.99,5,?,2,0,?,?,?,?)",
                    (v, p, p + ":5", ep, loc, la, lo))
    con.commit()
    stats = build_reports(con, tmp_path, cfg)
    assert stats["encounters"] == 3 and stats["repeat_plates"] == 1
    rep = list(csv.DictReader(open(tmp_path / "repeat_vehicles.csv", encoding="utf-8-sig")))
    assert rep[0]["plate"] == "P36VPP" and rep[0]["encounters"] == "2"
    assert rep[0]["distinct_days"] == "2" and rep[0]["distinct_places"] == "1"


def test_skip_moved_video_and_migrate_old_db(tmp_path: Path):
    import sqlite3
    from dashcam_plates.db import clear_video, is_done

    # a v0.1-style database (no 'name' / 'shot' columns)
    old = sqlite3.connect(tmp_path / "plates.db")
    old.executescript("CREATE TABLE videos (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, "
                      "size INTEGER, mtime REAL, status TEXT, error TEXT, duration REAL, "
                      "frames INTEGER, gps_points INTEGER, sightings INTEGER, start_local TEXT, "
                      "proc_seconds REAL, processed_at TEXT);")
    a = tmp_path / "a" / "DASH_20261124_081832.mp4"
    a.parent.mkdir()
    a.write_bytes(b"x" * 100)
    old.execute("INSERT INTO videos(path, size, mtime, status) VALUES (?,?,?, 'done')",
                (str(a.resolve()), 100, 0.0))  # mtime differs on purpose
    old.commit()
    old.close()

    con = connect(tmp_path)                       # migrates
    cols = {r["name"] for r in con.execute("PRAGMA table_info(sightings)")}
    assert {"shot", "best_vt", "box"} <= cols
    assert is_done(con, a)                        # mtime change alone doesn't trigger a re-scan

    b = tmp_path / "b" / a.name                   # same file copied elsewhere
    b.parent.mkdir()
    b.write_bytes(a.read_bytes())
    a.unlink()
    assert is_done(con, b)
    assert con.execute("SELECT path FROM videos").fetchone()[0] == str(b.resolve())

    c = tmp_path / "c" / a.name                   # same name, different content -> new video
    c.parent.mkdir()
    c.write_bytes(b"y" * 50)
    assert not is_done(con, c)
    assert clear_video(con, c) != 1


def test_html_report(tmp_path: Path):
    test_reports_repeat_vehicles(tmp_path)
    page = (tmp_path / "encounters.html").read_text(encoding="utf-8")
    assert "P36VPP" in page and "不同日子" in page and "ABC123" in page


def test_locked_csv_falls_back(tmp_path: Path, monkeypatch):
    import builtins
    real = builtins.open

    def fake(path, mode="r", *a, **k):
        if "w" in mode and str(path).endswith("encounters.csv"):
            raise PermissionError(13, "Permission denied")
        return real(path, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", fake)
    test_reports_repeat_vehicles(tmp_path)          # must not raise
    monkeypatch.setattr(builtins, "open", real)
    assert list(tmp_path.glob("encounters_*.csv"))
    assert (tmp_path / "vehicles.csv").exists() and (tmp_path / "encounters.html").exists()


def test_no_csv_by_default(tmp_path: Path):
    con = connect(tmp_path)
    con.execute("INSERT INTO videos(id, path, status) VALUES (1, '/v/1.mp4', 'done')")
    con.execute("INSERT INTO sightings(video_id, plate, conf, n_reads, variants, format_ok, "
                "vt_start, epoch, local, lat, lon) VALUES (1,'P36VPP',0.99,5,'P36VPP:5',2,0,1000,"
                "'2026-11-24 08:00:00 EST',45.53,-73.545)")
    con.commit()
    build_reports(con, tmp_path, Config(out_dir=str(tmp_path)))
    assert (tmp_path / "encounters.html").exists() and not list(tmp_path.glob("*.csv"))
