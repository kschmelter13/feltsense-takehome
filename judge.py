#!/usr/bin/env python3
"""
Judge Agent CLI — evaluate content files from the input/ folder.

Usage:
    python judge.py sample.txt          # judge a text file
    python judge.py sample.mp4          # judge a video file
    python judge.py sample.txt -v       # verbose logging
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from app.agents.judge import judge

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

# Supported file types
SUPPORTED_EXTENSIONS = {".txt", ".mp4"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Judge Agent: evaluate content files from the input/ folder.",
    )
    parser.add_argument(
        "filename",
        type=str,
        help="Name of the file inside the input/ folder (e.g. sample.txt, clip.mp4).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging.",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
    )

    # Resolve the file path
    file_path = INPUT_DIR / args.filename
    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        print(f"Place your files in the '{INPUT_DIR}/' folder and try again.", file=sys.stderr)
        sys.exit(1)

    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        print(f"Error: Unsupported file type '{suffix}'.", file=sys.stderr)
        print(f"Supported: {sorted(SUPPORTED_EXTENSIONS)}", file=sys.stderr)
        sys.exit(1)

    if suffix == ".mp4":
        result = judge(video_path=str(file_path))
    else:
        text = file_path.read_text(encoding="utf-8")
        result = judge(text=text)

    # Write JSON result to output/ folder
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = f"{file_path.stem}_{timestamp}.json"
    output_path = OUTPUT_DIR / output_name
    output_json = json.dumps(result.model_dump(), indent=2)
    output_path.write_text(output_json, encoding="utf-8")
    print(f"Result saved to {output_path}")
    print(output_json)


if __name__ == "__main__":
    main()
