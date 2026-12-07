"""Video decoding via an ffmpeg subprocess (GPU-accelerated when available)."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np

log = logging.getLogger(__name__)

_FILENAME_TS = re.compile(r"(\d{8})[_-]?(\d{6})")


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    duration: float
    codec: str


def probe(path: Path) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,codec_name:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    s = d["streams"][0]
    return VideoInfo(path, int(s["width"]), int(s["height"]),
                     float(d["format"].get("duration", 0) or 0), s.get("codec_name", "?"))


def start_time_from_filename(path: Path) -> datetime | None:
    """DASH_20261124_081832.mp4 -> naive local datetime (fallback when no GPS overlay)."""
    m = _FILENAME_TS.search(path.stem)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


_hwaccels: set[str] | None = None


def available_hwaccels() -> set[str]:
    global _hwaccels
    if _hwaccels is None:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"],
                                 capture_output=True, text=True).stdout
            _hwaccels = {l.strip() for l in out.splitlines()[1:] if l.strip()}
        except FileNotFoundError:
            _hwaccels = set()
    return _hwaccels


def _hw_args(mode: str) -> list[str]:
    if mode == "none":
        return []
    if mode == "auto":
        for cand in ("cuda", "vaapi"):
            if cand in available_hwaccels():
                return ["-hwaccel", cand]
        return []
    return ["-hwaccel", mode]


def iter_frames(info: VideoInfo, fps: float, hwaccel: str = "auto") -> Iterator[tuple[float, np.ndarray]]:
    """Yield (video_time_seconds, BGR frame) sampled at `fps`.

    Tries hardware decoding first and silently falls back to software decoding
    if ffmpeg fails before producing any frame.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH")
    modes = [hwaccel] if hwaccel == "none" else [hwaccel, "none"]
    frame_bytes = info.width * info.height * 3
    for mode in modes:
        hw = _hw_args(mode)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *hw, "-i", str(info.path),
               "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        log.debug("ffmpeg: %s", " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                bufsize=frame_bytes * 2)
        n = 0
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(info.height, info.width, 3)
                yield n / fps, frame
                n += 1
        finally:
            proc.stdout.close()
            err = proc.stderr.read().decode(errors="replace").strip()
            proc.stderr.close()
            rc = proc.wait()
        if n == 0 and hw:
            log.warning("Hardware decode (%s) failed for %s, falling back to CPU: %s",
                        " ".join(hw), info.path.name, err[-300:])
            continue
        if rc != 0 and err:
            log.warning("ffmpeg reported errors for %s (decoded %d frames): %s",
                        info.path.name, n, err[-300:])
        if n:
            log.debug("decoded %d frames from %s using %s", n, info.path.name,
                      " ".join(hw) or "CPU")
        return
