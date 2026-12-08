"""Configuration: defaults, optionally overridden by a TOML file and CLI flags."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@dataclass
class Config:
    # --- input / output ---
    video_extensions: list[str] = field(default_factory=lambda: [".mp4", ".mov", ".mkv", ".ts"])
    out_dir: str = "~/dashcam_out"   # fixed default, so every run finds the same database

    # --- decoding ---
    sample_fps: float = 5.0          # frames per second analysed for plates
    hwaccel: str = "auto"            # "auto" | "cuda" | "vaapi" | "none"

    # --- GPS overlay (fractions of frame size; default = bottom-left bar of the app) ---
    overlay_y0: float = 0.945
    overlay_y1: float = 1.0
    overlay_x0: float = 0.0
    overlay_x1: float = 0.68
    overlay_interval_s: float = 1.0  # read overlay once per N seconds of video
    overlay_workers: int = 4         # parallel tesseract processes
    max_plausible_kmh: float = 250.0  # GPS jumps faster than this are OCR errors

    # --- plate area of interest (exclude overlay bar and car hood) ---
    roi_y1: float = 0.90             # analyse rows [0, roi_y1*height)

    # --- models ---
    detector_model: str = "yolo-v9-t-640-license-plate-end2end"
    detector_conf: float = 0.35
    ocr_model: str = "cct-s-v2-global-model"
    device: str = "auto"             # "auto" | "cuda" | "cpu"

    # --- tracking / voting ---
    track_max_gap_s: float = 1.2     # a plate unseen longer than this ends its track
    track_max_dist: float = 4.0      # max centre jump, in plate widths, between samples
    min_plate_len: int = 4
    max_plate_len: int = 8
    min_reads: int = 2               # tracks with fewer reads need high confidence ...
    single_read_min_conf: float = 0.90  # ... at least this much
    min_track_conf: float = 0.70

    # --- encounters / statistics ---
    encounter_merge_min: float = 10.0  # same plate within N minutes = one encounter
    place_radius_m: float = 150.0      # encounters closer than this share a "place"
    save_crops: bool = True
    write_csv: bool = False            # also export encounters/vehicles/places CSV files
    shot_width: int = 1280             # width of the saved per-encounter screenshot (px)
    shot_backfill_window_s: float = 15.0  # max video seconds re-decoded per old sighting

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if path:
            with open(path, "rb") as f:
                data = tomllib.load(f)
            known = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k not in known:
                    raise ValueError(f"Unknown config key in {path}: {k}")
                setattr(cfg, k, v)
        return cfg
