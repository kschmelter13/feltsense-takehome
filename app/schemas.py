"""
Pydantic schemas for the Judge Agent pipeline.

Two schema families:
  - FeatureVector (Pass 1 output): structured signals extracted from content
  - JudgeResult  (Pass 2 output): final judgments with reasoning
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pass 1 — Feature Extraction
# ---------------------------------------------------------------------------

class Signal(BaseModel):
    """A single observable signal extracted from the content."""
    name: str = Field(description="Short label, e.g. 'high polish', 'structured hook'")
    evidence: str = Field(description="Quote, timestamp, or concrete observation supporting this signal")
    strength: float = Field(ge=0.0, le=1.0, description="How strong this signal is (0.0–1.0)")


class FeatureVector(BaseModel):
    """Structured output from Pass 1 — all signals the model observed."""
    content_type: Literal["text", "video"]
    signals: list[Signal] = Field(min_length=1, description="Observable signals with evidence")
    summary: str = Field(description="Brief summary of the content (2-3 sentences)")
    raw_observations: str = Field(description="Free-form model notes and observations")


# ---------------------------------------------------------------------------
# Pass 2 — Judgment
# ---------------------------------------------------------------------------

class AIPrediction(BaseModel):
    """Prediction of whether content is AI-generated or human-generated."""
    prediction: Literal["likely_ai", "likely_human", "uncertain"]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the prediction (0.0–1.0)")
    reasoning: str = Field(description="Explanation referencing specific signals")


class ViralityScore(BaseModel):
    """Estimated likelihood the content would perform well socially."""
    score: int = Field(ge=0, le=100, description="Virality score (0–100)")
    reasoning: str = Field(description="Explanation of scoring factors")


class Audience(BaseModel):
    """A single target audience/community."""
    group: str = Field(description="Name of the audience or community")
    why: str = Field(description="Why this content would resonate with them")


class DistributionAnalysis(BaseModel):
    """Analysis of which audiences/communities the content would resonate with."""
    audiences: list[Audience] = Field(min_length=1, max_length=6, description="3-6 target audiences")
    reasoning: str = Field(description="Overall distribution rationale")


class JudgeResult(BaseModel):
    """Final output of the Judge Agent — the complete judgment."""
    ai_prediction: AIPrediction
    virality: ViralityScore
    distribution: DistributionAnalysis
    signals: list[Signal] = Field(description="Signals carried from feature extraction for transparency")
    content_type: Literal["text", "video"]
    model_used: str = Field(description="Model identifier used for this judgment")
