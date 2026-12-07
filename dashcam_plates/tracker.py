"""Link per-frame plate reads into tracks and vote a single plate string per track."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .config import Config
from .normalize import format_score
from .plates import PlateRead


@dataclass
class Track:
    id: int
    reads: list[PlateRead] = field(default_factory=list)

    @property
    def last(self) -> PlateRead:
        return self.reads[-1]

    def best_read(self) -> PlateRead:
        # Largest, most confident view -> best evidence crop.
        return max(self.reads, key=lambda r: r.width * (0.5 + r.conf))


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if not inter:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua


def _text_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    same = sum(x == y for x, y in zip(a, b))
    return same / max(len(a), len(b))


class PlateTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.active: list[Track] = []
        self.done: list[Track] = []
        self._next_id = 1

    def update(self, vt: float, reads: list[PlateRead]) -> None:
        # retire stale tracks
        still = []
        for t in self.active:
            (self.done if vt - t.last.vt > self.cfg.track_max_gap_s else still).append(t)
        self.active = still

        # score all (track, read) pairs, assign greedily by best score
        pairs = []
        for ti, t in enumerate(self.active):
            lr = t.last
            for ri, r in enumerate(reads):
                dist = math.dist(lr.center, r.center) / max(lr.width, r.width, 1)
                iou = _iou(lr.box, r.box)
                if iou <= 0 and dist > self.cfg.track_max_dist:
                    continue
                sim = _text_sim(lr.text, r.text)
                # Two confident reads that disagree on most characters are different cars.
                if sim < 0.5 and lr.conf > 0.85 and r.conf > 0.85:
                    continue
                score = iou + 0.5 * sim - 0.1 * dist
                pairs.append((score, ti, ri))
        pairs.sort(reverse=True)
        used_t, used_r = set(), set()
        for score, ti, ri in pairs:
            if ti in used_t or ri in used_r:
                continue
            self.active[ti].reads.append(reads[ri])
            used_t.add(ti)
            used_r.add(ri)
        for ri, r in enumerate(reads):
            if ri not in used_r:
                self.active.append(Track(self._next_id, [r]))
                self._next_id += 1

    def finish(self) -> list[Track]:
        self.done.extend(self.active)
        self.active = []
        return sorted(self.done, key=lambda t: t.reads[0].vt)


@dataclass
class Vote:
    plate: str
    conf: float              # 0..1
    n_reads: int
    agree: float             # fraction of reads whose text equals the vote
    variants: str            # e.g. "P36VPP:5|P36VRP:1"


def vote(track: Track, cfg: Config) -> Vote | None:
    reads = [r for r in track.reads if cfg.min_plate_len <= len(r.text) <= cfg.max_plate_len]
    if not reads:
        return None
    # 1) pick the length with most confidence mass (weight bigger views more)
    w = lambda r: r.conf * (1 + min(r.width, 200) / 100)
    by_len: dict[int, float] = defaultdict(float)
    for r in reads:
        by_len[len(r.text)] += w(r)
    L = max(by_len, key=by_len.get)
    same_len = [r for r in reads if len(r.text) == L]
    # 2) per-position weighted vote
    chars, probs = [], []
    for i in range(L):
        score: dict[str, float] = defaultdict(float)
        for r in same_len:
            score[r.text[i]] += r.char_conf[i] * (1 + min(r.width, 200) / 100)
        ch = max(score, key=score.get)
        chars.append(ch)
        probs.append(score[ch] / sum(score.values()) *
                     max(r.char_conf[i] for r in same_len if r.text[i] == ch))
    plate = "".join(chars)
    counts = Counter(r.text for r in reads)
    conf = sum(probs) / len(probs)
    # small bonus for a known plate format, penalty for implausible strings
    fs = format_score(plate)
    conf *= {2: 1.0, 1: 0.95, 0: 0.8}[fs]
    return Vote(plate=plate, conf=round(conf, 4), n_reads=len(reads),
                agree=round(counts.get(plate, 0) / len(reads), 3),
                variants="|".join(f"{t}:{c}" for t, c in counts.most_common(5)))


def accept(v: Vote | None, cfg: Config) -> bool:
    if v is None or v.conf < cfg.min_track_conf:
        return False
    if v.n_reads < cfg.min_reads and v.conf < cfg.single_read_min_conf:
        return False
    return True
