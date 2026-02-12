"""
Google Gemini client wrapper for the Judge Agent.

Provides two core operations:
  - extract_features()  → Pass 1: content → FeatureVector
  - run_judgment()      → Pass 2: FeatureVector → JudgeResult

Uses Gemini's native structured output (response_json_schema) to guarantee
type-safe responses that match our Pydantic schemas.
"""

from __future__ import annotations

import logging
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app import config
from app.schemas import (
    AIPrediction,
    DistributionAnalysis,
    FeatureVector,
    JudgeResult,
    Signal,
    ViralityScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client initialization
# ---------------------------------------------------------------------------

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Lazy-initialize and return the Gemini client."""
    global _client
    if _client is None:
        api_key = config.GEMINI_API_KEY
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Add it to your .env.local file."
            )
        _client = genai.Client(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# Response schemas (what the LLM returns — subsets of our full schemas)
# ---------------------------------------------------------------------------

class FeatureExtractionResponse(BaseModel):
    """LLM response schema for Pass 1 — no content_type (we inject that)."""
    signals: list[Signal] = Field(description="3-8 observable signals with concrete evidence")
    summary: str = Field(description="Brief 2-3 sentence summary of the content")
    raw_observations: str = Field(description="Additional notes or observations")


class JudgmentResponse(BaseModel):
    """LLM response schema for Pass 2 — no metadata fields (we inject those)."""
    ai_prediction: AIPrediction
    virality: ViralityScore
    distribution: DistributionAnalysis


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

FEATURE_EXTRACTION_SYSTEM_PROMPT = """\
You are an expert content analyst. Your job is to examine the provided content \
and extract observable signals relevant to two questions:
1. Is this content AI-generated or human-generated?
2. How likely is this content to go viral on social media?

Focus on observable cues such as:
- Tone, structure, and pacing
- Editing style and visual polish (for video)
- Novelty, hooks, and emotional charge
- Repetition patterns, unnatural phrasing, or synthetic indicators
- Format fit for social platforms

Be thorough but concise. Cite specific evidence, not vague impressions.
Include 3-8 signals, each with concrete evidence.\
"""

JUDGMENT_SYSTEM_PROMPT = """\
You are a judge agent that produces structured verdicts on content. You are given \
a set of extracted signals (with evidence and strength scores) from a piece of content.

Based on these signals, produce:
1. AI vs Human prediction with confidence and reasoning referencing specific signals.
2. Virality score (0-100) considering hooks, novelty, emotional charge, and shareability.
3. Distribution analysis identifying 3-6 specific audiences with explanations.

Your reasoning must reference the provided signals. Do not invent new evidence — \
only reason over what was extracted.\
"""


# ---------------------------------------------------------------------------
# Pass 1 — Feature Extraction
# ---------------------------------------------------------------------------

def extract_features(
    *,
    text: str | None = None,
    video_path: str | None = None,
) -> FeatureVector:
    """
    Pass 1: Send content to Gemini and extract a structured FeatureVector.

    Exactly one of `text` or `video_path` must be provided.
    """
    if text and video_path:
        raise ValueError("Provide either text or video_path, not both.")
    if not text and not video_path:
        raise ValueError("Must provide either text or video_path.")

    content_type = "video" if video_path else "text"

    # Build the content parts
    parts: list[types.Part] = []

    if video_path:
        parts.extend(_build_video_parts(video_path))
        parts.append(types.Part(text="Analyze this video content. Extract all observable signals."))
    else:
        parts.append(types.Part(text=f"Analyze this text content:\n\n{text}"))

    logger.info("[pass1] Extracting features from %s content...", content_type)

    response = _generate_structured(
        system_prompt=FEATURE_EXTRACTION_SYSTEM_PROMPT,
        parts=parts,
        response_schema=FeatureExtractionResponse,
    )

    # Parse with Pydantic's native JSON validation
    extraction = FeatureExtractionResponse.model_validate_json(response.text)

    logger.info("[pass1] Extracted %d signals", len(extraction.signals))

    # Build full FeatureVector with injected content_type
    return FeatureVector(
        content_type=content_type,
        signals=extraction.signals,
        summary=extraction.summary,
        raw_observations=extraction.raw_observations,
    )


# ---------------------------------------------------------------------------
# Pass 2 — Judgment
# ---------------------------------------------------------------------------

def run_judgment(feature_vector: FeatureVector) -> JudgeResult:
    """
    Pass 2: Reason over the extracted signals to produce a final JudgeResult.
    """
    # Serialize the feature vector for the model
    fv_json = feature_vector.model_dump_json(indent=2)

    prompt = (
        f"Here are the extracted signals and observations from a piece of "
        f"{feature_vector.content_type} content:\n\n"
        f"{fv_json}\n\n"
        f"Based on these signals, produce your judgment."
    )

    logger.info("[pass2] Running judgment over %d signals...", len(feature_vector.signals))

    response = _generate_structured(
        system_prompt=JUDGMENT_SYSTEM_PROMPT,
        parts=[types.Part(text=prompt)],
        response_schema=JudgmentResponse,
    )

    # Parse with Pydantic's native JSON validation
    judgment = JudgmentResponse.model_validate_json(response.text)

    # Build full JudgeResult with injected metadata
    return JudgeResult(
        ai_prediction=judgment.ai_prediction,
        virality=judgment.virality,
        distribution=judgment.distribution,
        signals=feature_vector.signals,
        content_type=feature_vector.content_type,
        model_used=config.MODEL_NAME,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_video_parts(video_path: str) -> list[types.Part]:
    """Build Gemini content parts for a video file."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    file_size = path.stat().st_size
    mime_type = "video/mp4"

    if file_size <= config.INLINE_VIDEO_MAX_BYTES:
        # Inline upload for small files
        logger.info("[video] Sending inline (%d bytes)", file_size)
        video_bytes = path.read_bytes()
        return [
            types.Part(
                inline_data=types.Blob(data=video_bytes, mime_type=mime_type)
            )
        ]
    else:
        # Files API for large files
        logger.info("[video] Uploading via Files API (%d bytes)", file_size)
        client = get_client()
        uploaded = client.files.upload(file=str(path))
        return [types.Part(file_data=types.FileData(file_uri=uploaded.uri))]

def _generate_structured(
    system_prompt: str,
    parts: list[types.Part],
    response_schema: type[BaseModel],
) -> types.GenerateContentResponse:
    """Call Gemini with structured output using a Pydantic schema."""
    client = get_client()
    return client.models.generate_content(
        model=config.MODEL_NAME,
        contents=types.Content(parts=parts),
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=config.TEMPERATURE,
            max_output_tokens=config.MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
            response_json_schema=response_schema.model_json_schema(),
        ),
    )