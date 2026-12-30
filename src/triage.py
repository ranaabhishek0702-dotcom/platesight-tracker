"""Confidence triage for plate events.

Three states, applied identically to live runs, seeded rows and the API:

  accepted  the text passed the Indian format check AND OCR confidence is high enough
  review    text was read, but the format failed or the confidence is too low to trust
  missed    a plate was detected and tracked, but OCR returned nothing

The thresholds are deliberately conservative: a wrong plate number on a screen is worse
than an honest "needs review". Tune with env vars, no code change needed.
"""

from __future__ import annotations

import os

# 0.75 sits between the reads we trust (86-93% OCR on the Kolkata footage) and the
# degraded ones (54% and 78% on re-encoded clips, which both came out as wrong plates).
ACCEPT_CONF = float(os.environ.get("TRIAGE_ACCEPT_CONF", "0.75"))

ACCEPTED = "accepted"
REVIEW = "review"
MISSED = "missed"
STATES = (ACCEPTED, REVIEW, MISSED)

LABELS = {
    ACCEPTED: "accepted",
    REVIEW: "needs review",
    MISSED: "missed",
}


def triage(text: str, is_valid: bool, ocr_conf: float, accept_conf: float | None = None) -> str:
    """Classify one plate read."""
    if not (text or "").strip():
        return MISSED
    threshold = ACCEPT_CONF if accept_conf is None else accept_conf
    if is_valid and ocr_conf >= threshold:
        return ACCEPTED
    return REVIEW
