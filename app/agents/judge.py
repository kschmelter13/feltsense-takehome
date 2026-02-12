"""
Judge Agent — core two-pass pipeline.

Pass 1: Extract structured signals (FeatureVector) from content.
Pass 2: Reason over signals to produce a judgment (JudgeResult).

This module is the single entry point for judging content.
"""

from __future__ import annotations

import logging
import sys

from app.schemas import JudgeResult
from app.services.gemini import extract_features, run_judgment

logger = logging.getLogger(__name__)


def _status(msg: str) -> None:
    """Print a progress message to stderr (always visible, won't pollute JSON output)."""
    print(msg, file=sys.stderr, flush=True)


def judge(
    *,
    text: str | None = None,
    video_path: str | None = None,
) -> JudgeResult:
    """
    Judge a piece of content (text or video).

    Exactly one of `text` or `video_path` must be provided.
    Returns a structured JudgeResult with AI prediction,
    virality score, distribution analysis, and supporting signals.
    """
    content_label = f"video ({video_path})" if video_path else f"text ({len(text)} chars)"
    logger.info("=== Judging %s ===", content_label)

    # Pass 1 — Feature extraction
    _status("⏳ Pass 1/2 — Extracting features...")
    features = extract_features(text=text, video_path=video_path)
    _status(f"✔  Pass 1 complete — {len(features.signals)} signals extracted")

    # Pass 2 — Judgment
    _status("⏳ Pass 2/2 — Running judgment...")
    result = run_judgment(features)
    _status(f"✔  Pass 2 complete — {result.ai_prediction.prediction} "
            f"({result.ai_prediction.confidence:.0%} confidence)")

    return result
