"""Indian number-plate syntax validation and position-aware OCR correction.

A plate is only "valid" if it matches the standard national layout
(SS RR L DDDD), the Delhi single-digit-RTO layout (DL R L DDDD) or the
Bharat BH-series layout (YY BH DDDD LL). Everything else is kept as raw text
and marked invalid, so a bad OCR read is never presented as a real plate.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB",
})

_CHAR_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0", "C": "0",
    "I": "1", "L": "1", "T": "1", "J": "1",
    "Z": "2", "E": "3", "A": "4", "S": "5",
    "G": "6", "b": "6", "B": "8", "P": "9",
}

_DIGIT_TO_CHAR = {
    "0": "O", "1": "I", "2": "Z", "3": "B", "4": "A",
    "5": "S", "6": "G", "7": "T", "8": "B", "9": "P",
}

_STD_PATTERN = re.compile(r"^([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})$")
_DL_PATTERN = re.compile(r"^(DL)(\d{1,2})([A-Z]{1,3})(\d{4})$")
_BH_PATTERN = re.compile(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$")


def _to_letter(ch: str) -> str:
    return _DIGIT_TO_CHAR.get(ch, ch)


def _to_digit(ch: str) -> str:
    return _CHAR_TO_DIGIT.get(ch, ch)


def normalize_plate_text(raw: str) -> str:
    """Uppercase and keep only A-Z / 0-9."""
    return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())


def _strip_ind_prefix(text: str) -> str:
    """Drop the 'IND' hologram text HSRP plates carry on the left edge."""
    if len(text) >= 11 and text.startswith("IND"):
        return text[3:]
    for prefix_len in (3, 2, 1):
        if len(text) - prefix_len >= 8:
            candidate = text[prefix_len:]
            if candidate[:2] in INDIAN_STATE_CODES and text[:prefix_len] in {
                "INO", "1ND", "IND", "ND", "IN", "ID", "MD", "I", "1", "D", "O",
            }:
                return candidate
    return text


def _try_standard(s: str) -> Optional[str]:
    """Map a cleaned string to SS RR L{1,3} DDDD, preferring the fewest substitutions."""
    n = len(s)
    if n < 8 or n > 11:
        return None

    best_candidate: Optional[str] = None
    best_edits = 999

    for rto_len in (2, 1):
        series_len = n - 2 - rto_len - 4
        if not 1 <= series_len <= 3:
            continue
        st_raw = s[:2]
        rto_raw = s[2:2 + rto_len]
        ser_raw = s[2 + rto_len:2 + rto_len + series_len]
        num_raw = s[2 + rto_len + series_len:]

        st = "".join(_to_letter(c) for c in st_raw)
        if st not in INDIAN_STATE_CODES:
            continue
        if rto_len == 1 and st != "DL":
            continue

        rto = "".join(_to_digit(c) for c in rto_raw)
        ser = "".join(_to_letter(c) for c in ser_raw)
        num = "".join(_to_digit(c) for c in num_raw)
        if not (rto.isdigit() and ser.isalpha() and num.isdigit()):
            continue

        candidate = f"{st}{rto}{ser}{num}"
        if rto_len == 2 and not _STD_PATTERN.match(candidate):
            continue
        if rto_len == 1 and not _DL_PATTERN.match(candidate):
            continue

        edits = sum(1 for a, b in zip(s, candidate) if a != b)
        if edits < best_edits or (edits == best_edits and rto_len == 2):
            best_candidate = candidate
            best_edits = edits

    return best_candidate


def _try_bh(s: str) -> Optional[str]:
    """Map a cleaned string to BH series: YY BH DDDD L{1,2}."""
    n = len(s)
    if n not in (9, 10):
        return None
    yy = "".join(_to_digit(c) for c in s[:2])
    bh = "".join(_to_letter(c) for c in s[2:4])
    num = "".join(_to_digit(c) for c in s[4:8])
    ser = "".join(_to_letter(c) for c in s[8:])
    if yy.isdigit() and bh == "BH" and num.isdigit() and ser.isalpha():
        candidate = f"{yy}{bh}{num}{ser}"
        if _BH_PATTERN.match(candidate):
            return candidate
    return None


def validate_and_correct_indian_plate(raw_text: str) -> Tuple[str, bool]:
    """Return (plate_text, is_valid_indian_format)."""
    cleaned = normalize_plate_text(raw_text)
    if not cleaned:
        return "", False

    candidates = [cleaned]
    stripped = _strip_ind_prefix(cleaned)
    if stripped != cleaned:
        candidates.insert(0, stripped)
    for base in list(candidates):
        if len(base) >= 10:
            candidates.append(base[1:])
            candidates.append(base[:-1])

    for cand in candidates:
        standard = _try_standard(cand)
        if standard is not None:
            return standard, True
        bh = _try_bh(cand)
        if bh is not None:
            return bh, True

    return stripped, False
