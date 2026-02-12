# Judge Agent

A two-pass judge agent that evaluates `.txt` and `.mp4` content using Google Gemini. Pass 1 extracts structured signals (tone, hooks, synthetic indicators, etc.) from the content. Pass 2 reasons over those signals to produce an AI-generation prediction, virality score, and audience distribution analysis. All outputs are type-safe JSON enforced by Pydantic schemas and Gemini's native structured output.

## How to Run

**1. Create a virtual environment:**

```bash
python -m venv venv
```

**2. Activate it:**

```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Mac/Linux
source venv/bin/activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Configure your API key:**

Create a `.env.local` file in the project root:

```
GEMINI_API_KEY=your_key_here
```

Get a key at https://aistudio.google.com/apikey. **Note:** I initially hit rate limits on the free tier immediately (seemed weird). Adding a credit card for the paid plan resolved the issue.

**5. Run the agent:**

Place your files in the `input/` folder, then:

```bash
python judge.py sample_human.txt       # judge a text file
python judge.py sample_ai.mp4          # judge a video file
python judge.py sample_human.txt -v    # verbose logging
```

Results are saved as timestamped JSON in `output/`.

## Assumptions

- **Started with GPT-4o, switched to Gemini** — my initial assumption was to use OpenAI's GPT-4o, but video support would have required complex preprocessing (frame extraction via OpenCV, audio transcription via Whisper, multiple API calls per video). Gemini supports native video understanding, which eliminated that entire pipeline and let me focus on the agent logic instead of preprocessing infrastructure.
- **Two-pass pipeline for inspectability** — I chose to split the work into feature extraction (Pass 1) and judgment (Pass 2) rather than a single LLM call. This assumes that making the intermediate signals visible and auditable is more valuable than minimizing API calls.
- **Structured output over free-form** — I assumed the outputs should be machine-readable and deterministic, not free-text summaries. This led to using Pydantic schemas enforced at the API level via Gemini's `response_json_schema`.
- **Scoped to `.txt` and `.mp4`** — I assumed these two formats are sufficient to demonstrate the agent across text and video. Extending to other formats would be straightforward.

## What I'd Improve With More Time

- **Confidence calibration** — run the agent against labeled datasets to measure actual detection accuracy and calibrate confidence scores.
- **Web UI** — a dashboard showing file outputs, agent heuristics, pipeline status updates, and formatted agent output for easier inspection.
- **Frame-by-frame vs native video** — compare Gemini's native video understanding against a frame extraction + image understanding pipeline to evaluate which produces stronger signals for AI detection.
- **Error handling** — add retries and graceful handling for API rate limits and network failures.