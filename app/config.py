"""
Judge Agent configuration.

Model settings are hardcoded here — no env-based model config.
Only the API key comes from the environment.
"""

import os
from dotenv import load_dotenv

load_dotenv()           # .env
load_dotenv(".env.local", override=True)  # .env.local takes precedence

# --- API Key (from environment) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --- Model Config (hardcoded) ---
MODEL_NAME = "gemini-2.0-flash-lite"
TEMPERATURE = 0.5
MAX_OUTPUT_TOKENS = 4096

# --- Video Config ---
# Max file size for inline upload (bytes). Above this, use Files API.
INLINE_VIDEO_MAX_BYTES = 100 * 1024 * 1024  # 100 MB
