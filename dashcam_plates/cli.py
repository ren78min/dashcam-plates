"""Command line interface.

    dashcam-plates scan  VIDEO_DIR_OR_FILE [...] [-o OUT] [--config cfg.toml]
    dashcam-plates report [-o OUT]
    dashcam-plates doctor
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import Config

log = logging.getLogger("dashcam_plates")


def setup_logging(out_dir: Path, verbose: bool) -> Path:
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    # console: our own messages, plus warnings/errors from libraries (they still go to the file)
    ch.addFilter(lambda r: r.name.startswith("dashcam_plates") or r.levelno >= logging.WARNING)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers[:] = [fh, ch]
    # third-party chatter -> file only
    for noisy in ("open_image_models", "fast_plate_ocr", "fast_alpr", "PIL", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_file


def find_videos(inputs: list[str], exts: list[str]) -> list[Path]:
    exts = {e.lower() for e in exts}
    vids: list[Path] = []
    for i in inputs:
        p = Path(i).expanduser()
        if p.is_file():
            vids.append(p)
        elif p.is_dir():
            vids += [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts]
        else:
            log.warning("Not found: %s", p)
    return sorted(set(vids))


def cmd_scan(args, cfg: Config) -> int:
    from .db import connect, is_done
    from .pipeline import process_video
    from .plates import PlateReader

    out = Path(cfg.out_dir)
    con = connect(out)
    videos = find_videos(args.inputs, cfg.video_extensions)
    todo = [v for v in videos if args.force or not is_done(con, v)]
    log.info("dashcam-plates %s | %d videos found, %d to process, %d already done",
             __version__, len(videos), len(todo), len(videos) - len(todo))
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        log.info("Nothing new to scan.")
        _finish(con, out, cfg, None, args.no_shots)
        return 0

    reader = PlateReader(cfg)
    t0 = time.time()
    ok = failed = 0
    for i, v in enumerate(todo, 1):
        log.info("[%d/%d]", i, len(todo))
        try:
            process_video(v, cfg, reader, con, out)
            ok += 1
        except KeyboardInterrupt:
            log.warning("Interrupted — finished videos are saved; re-run to continue.")
            break
        except Exception as e:  # keep going with the next file
            failed += 1
            log.exception("✘ %s failed: %s", v.name, e)
            con.execute("UPDATE videos SET status='error', error=? WHERE path=?",
                        (str(e)[:500], str(v.resolve())))
            con.commit()
    log.info("Done: %d ok, %d failed in %.1f min", ok, failed, (time.time() - t0) / 60)
    _finish(con, out, cfg, reader, args.no_shots)
    return 1 if failed and not ok else 0


def _finish(con, out: Path, cfg: Config, reader, no_shots: bool) -> None:
    """Screenshots for older sightings (if any), then CSV + web report."""
    from .report import build_reports
    from .shots import backfill_shots

    if not no_shots:
        try:
            backfill_shots(con, out, cfg, reader)
        except KeyboardInterrupt:
            log.warning("Screenshot back-fill interrupted — it continues on the next run.")
    build_reports(con, out, cfg)
    htmls = sorted(out.glob("encounters*.html"), key=lambda p: p.stat().st_mtime)
    log.info("➜ Open the report: %s", (htmls[-1] if htmls else out / "encounters.html").as_uri())


def cmd_report(args, cfg: Config) -> int:
    from .db import connect

    _finish(connect(Path(cfg.out_dir)), Path(cfg.out_dir), cfg, None, not args.shots)
    return 0


def cmd_doctor(args, cfg: Config) -> int:
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'OK' if good else '!!'}] {name}  {detail}")

    print(f"dashcam-plates {__version__}, Python {sys.version.split()[0]}")
    ff = shutil.which("ffmpeg")
    check("ffmpeg", ff, ff or "install ffmpeg")
    if ff:
        from .video import available_hwaccels
        hw = available_hwaccels()
        check("ffmpeg hwaccels", True, ", ".join(sorted(hw)) or "(none — CPU decode)")
    tess = shutil.which("tesseract")
    ver = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split("\n")[0] if tess else ""
    check("tesseract", tess, ver or "sudo apt install tesseract-ocr")
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        check("onnxruntime", True, f"{ort.__version__} providers={prov}")
        check("CUDA provider", "CUDAExecutionProvider" in prov,
              "" if "CUDAExecutionProvider" in prov else
              "pip uninstall onnxruntime && pip install onnxruntime-gpu (GPU inference)")
    except Exception as e:
        check("onnxruntime", False, str(e))
    try:
        import numpy as np
        from .plates import PlateReader
        r = PlateReader(cfg)
        t = time.time()
        for _ in range(5):
            r.read(0, np.zeros((1080, 1920, 3), np.uint8))
        check("plate models load + run", True, f"{(time.time() - t) / 5 * 1000:.0f} ms/frame (empty frame)")
    except Exception as e:
        check("plate models load + run", False, str(e))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dashcam-plates",
                                 description="Find license plates + GPS in dashcam videos.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("-o", "--out", help="output directory (default ~/dashcam_out)")
        p.add_argument("-c", "--config", help="TOML config file")
        p.add_argument("-v", "--verbose", action="store_true", help="debug output on console")
        p.add_argument("--csv", action="store_true",
                       help="also export CSV files (encounters/vehicles/places)")

    s = sub.add_parser("scan", help="analyse videos (incremental) and write CSV reports")
    s.add_argument("inputs", nargs="+", help="video files or directories (searched recursively)")
    s.add_argument("--fps", type=float, help="frames per second to analyse (default 5)")
    s.add_argument("--device", choices=["auto", "cuda", "cpu"])
    s.add_argument("--hwaccel", help="ffmpeg hwaccel: auto|cuda|vaapi|none")
    s.add_argument("--force", action="store_true", help="re-process videos already done")
    s.add_argument("--limit", type=int, help="process at most N videos")
    s.add_argument("--no-shots", action="store_true",
                   help="don't create missing screenshots for sightings from older versions")
    common(s)
    r = sub.add_parser("report", help="rebuild CSV + web reports from the database")
    r.add_argument("--shots", action="store_true",
                   help="also create missing screenshots (re-reads short video windows)")
    common(r)
    d = sub.add_parser("doctor", help="check ffmpeg / tesseract / GPU setup")
    common(d)

    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    if args.out:
        cfg.out_dir = args.out
    cfg.out_dir = str(Path(cfg.out_dir).expanduser().resolve())
    if getattr(args, "csv", False):
        cfg.write_csv = True
    for k in ("fps", "device", "hwaccel"):
        v = getattr(args, k, None)
        if v is not None:
            setattr(cfg, "sample_fps" if k == "fps" else k, v)

    if args.cmd == "doctor":
        logging.basicConfig(level=logging.WARNING)
        return cmd_doctor(args, cfg)
    log_file = setup_logging(Path(cfg.out_dir), args.verbose)
    log.info("Log file: %s", log_file)
    return {"scan": cmd_scan, "report": cmd_report}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
