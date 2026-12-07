"""Plate text cleaning, format checks, and fuzzy matching of OCR look-alikes."""

from __future__ import annotations

import re

# Characters OCR commonly confuses. Used only for *flagging* possible duplicates,
# never to silently rewrite a read.
CONFUSABLE = [set("O0QD"), set("I1LTJ"), set("B8"), set("S5"), set("Z2"), set("G6"), set("A4")]

# Common North-American passenger formats (spaces/dashes removed). A read that fails these
# is still kept, but flagged `format_ok = 0` in the output.
PLATE_PATTERNS = [
    r"[A-Z]{3}\d{3}",        # QC ABC123, many US states
    r"\d{3}[A-Z]{3}",        # QC 123ABC
    r"[A-Z]\d{2}[A-Z]{3}",   # QC A12BCD
    r"[A-Z]{3}\d[A-Z]{2}",   # QC ABC1DE
    r"[A-Z]{4}\d{3}",        # ON ABCD123
    r"[A-Z]{3}\d{4}",        # NY / various ABC1234
    r"\d[A-Z]{3}\d{3}",      # CA 1ABC234
    r"[A-Z]{2}\d{5}",
    r"F[A-Z]{2}\d{4}",       # QC commercial / misc
    r"[A-Z0-9]{5,8}",        # fallback: anything plausible with letters AND digits (checked below)
]
_PATTERNS = [re.compile(f"^{p}$") for p in PLATE_PATTERNS]
_SPECIFIC = _PATTERNS[:-1]


def clean_text(text: str, conf: float | list[float]) -> tuple[str, list[float]]:
    """Keep uppercase alphanumerics; align per-character confidences."""
    chars, confs = [], []
    if not isinstance(conf, list):
        conf = [float(conf)] * len(text)
    for i, ch in enumerate(text):
        ch = ch.upper()
        if ch.isascii() and ch.isalnum():
            chars.append(ch)
            confs.append(float(conf[i]) if i < len(conf) else 0.0)
    return "".join(chars), confs


def format_score(plate: str) -> int:
    """2 = matches a known format, 1 = plausible (letters+digits, 5-8 chars), 0 = unlikely."""
    if any(p.match(plate) for p in _SPECIFIC):
        return 2
    if _PATTERNS[-1].match(plate) and re.search(r"\d", plate) and re.search(r"[A-Z]", plate):
        return 1
    return 0


def _same_class(a: str, b: str) -> bool:
    return a == b or any(a in s and b in s for s in CONFUSABLE)


def lookalike(a: str, b: str) -> bool:
    """True if a and b differ only by confusable characters, or by one char edit."""
    if a == b:
        return False
    if len(a) == len(b):
        diffs = [(x, y) for x, y in zip(a, b) if x != y]
        if all(_same_class(x, y) for x, y in diffs):
            return True
        return len(diffs) == 1
    if abs(len(a) - len(b)) == 1:  # one insertion/deletion
        s, l = (a, b) if len(a) < len(b) else (b, a)
        return any(l[:i] + l[i + 1:] == s for i in range(len(l)))
    return False
