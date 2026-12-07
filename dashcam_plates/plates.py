"""Plate detection + OCR on a frame, running locally via ONNX Runtime (GPU if available)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

from .config import Config
from .normalize import clean_text

log = logging.getLogger(__name__)


@dataclass
class PlateRead:
    vt: float
    box: tuple[int, int, int, int]     # x1, y1, x2, y2 in full-frame pixels
    det_conf: float
    text: str                          # cleaned, uppercase alphanumerics
    char_conf: list[float]             # one per character of `text`
    region: str | None

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    @property
    def conf(self) -> float:
        return float(np.mean(self.char_conf)) if self.char_conf else 0.0


def choose_providers(device: str) -> list[str]:
    avail = ort.get_available_providers()
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
        # CUDA/cuDNN installed via pip (onnxruntime-gpu[cuda,cudnn]) must be preloaded.
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as e:  # system CUDA may still work
                log.debug("ort.preload_dlls() failed: %s", e)
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        log.warning("device=cuda requested but onnxruntime has no CUDA provider "
                    "(available: %s). Install onnxruntime-gpu. Using CPU.", avail)
    return ["CPUExecutionProvider"]


class PlateReader:
    def __init__(self, cfg: Config):
        from fast_alpr import ALPR  # heavy import, keep lazy

        self.cfg = cfg
        providers = choose_providers(cfg.device)
        log.info("Plate models: detector=%s ocr=%s providers=%s",
                 cfg.detector_model, cfg.ocr_model, providers)
        alpr = ALPR(
            detector_model=cfg.detector_model,
            detector_conf_thresh=cfg.detector_conf,
            detector_providers=providers,
            ocr_model=cfg.ocr_model,
            ocr_providers=providers,
        )
        self.detector = alpr.detector
        self.ocr = alpr.ocr

    def read(self, vt: float, frame: np.ndarray) -> list[PlateRead]:
        h, w = frame.shape[:2]
        roi = frame[: int(h * self.cfg.roi_y1)]
        out: list[PlateRead] = []
        for det in self.detector.predict(roi):
            bb = det.bounding_box
            x1, y1, x2, y2 = max(0, bb.x1), max(0, bb.y1), min(w, bb.x2), min(roi.shape[0], bb.y2)
            if x2 - x1 < 8 or y2 - y1 < 4:
                continue
            crop = roi[y1:y2, x1:x2]
            res = self.ocr.predict(crop)
            if res is None:
                continue
            text, conf = clean_text(res.text, res.confidence)
            if not text:
                continue
            out.append(PlateRead(vt, (x1, y1, x2, y2), float(det.confidence),
                                 text, conf, res.region))
        return out


def crop_with_margin(frame: np.ndarray, box, margin: float = 0.6) -> np.ndarray:
    x1, y1, x2, y2 = box
    mw, mh = int((x2 - x1) * margin), int((y2 - y1) * margin)
    h, w = frame.shape[:2]
    return frame[max(0, y1 - mh):min(h, y2 + mh), max(0, x1 - mw):min(w, x2 + mw)].copy()
