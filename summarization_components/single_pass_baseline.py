"""Single-pass emotion-aware dialogue summarization baseline.

Run:
    python -m summarization_components.single_pass_baseline \
        --input-dir /path/to/transcript_json_emotion_pred \
        --output-dir /path/to/single_pass_outputs \
        --model llama3:8b

Each input is a JSON object keyed by utterance index, with speaker, utterance,
and emotion labels. The entire dialogue is provided in one model call.
"""
import argparse
import json
import os
from pathlib import Path
import time

import requests


EMOTIONS = ("anger", "happiness", "excited", "sadness",
            "frustration", "surprise", "neutral")
SYSTEM_MESSAGE = (
    "You are an expert in dialogue summarization. Generate an informative "
    "summary that preserves key content, actions, and speakers' emotions. "
    "Use only these emotion labels: " + ", ".join(EMOTIONS) + "."
)
USER_INSTRUCTIONS = """You are given a full dialogue transcript in JSON format. Each
utterance includes its speaker and an associated emotion label.

Task:
Write ONE overall summary of the entire conversation directly from this
transcript, without intermediate topic or participant summaries.

Requirements:
- Preserve the main discussion points, key events, and actions.
- Follow the chronological trajectory of the conversation.
- Describe who does what and how speakers' emotions evolve over time.
- Attribute actions and emotions to the correct speakers.
- Keep the summary informative and concise.
- Use only these emotion labels: anger, happiness, excited, sadness,
  frustration, surprise, neutral.
- Do not invent details not supported by the transcript.

Output only plain text, in exactly this format:
Summary: <summary for the entire conversation>

Full dialogue transcript:
"""


def ordered_transcript(obj):
    """Preserve chronological ordering for index-keyed JSON transcripts."""
    if isinstance(obj, dict):
        try:
            return {k: obj[k] for k in sorted(obj, key=lambda x: int(x))}
        except (ValueError, TypeError):
            return obj
    if isinstance(obj, list):
        return obj
    raise TypeError("Transcript must be a JSON object or list")


def generate_summary(transcript, *, model, url, num_ctx=32768, timeout=600):
    message = USER_INSTRUCTIONS + json.dumps(
        ordered_transcript(transcript), ensure_ascii=False
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": message},
        ],
        "stream": False,
        "options": {"num_ctx": num_ctx, "temperature": 0},
    }
    start = time.perf_counter()
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    output = data.get("message", {}).get("content", "").strip()
    if not output:
        raise ValueError("Ollama returned an empty summary")
    return output, {
        "model": model,
        "num_ctx": num_ctx,
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "total_duration_ns": data.get("total_duration"),
        "load_duration_ns": data.get("load_duration"),
        "prompt_eval_duration_ns": data.get("prompt_eval_duration"),
        "eval_duration_ns": data.get("eval_duration"),
        "wall_time_seconds": round(time.perf_counter() - start, 3),
        "prompt_characters": len(SYSTEM_MESSAGE) + len(message),
        "summary_characters": len(output),
        "summary_words": len(output.split()),
        "input_utterances": len(transcript),
        "temperature": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:11434/api/chat")
    parser.add_argument("--num-ctx", type=int, default=32768)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json transcripts found in {input_dir}")
    for path in files:
        summary_path = output_dir / (path.stem + ".txt")
        metadata_path = output_dir / (path.stem + ".metadata.json")
        if summary_path.exists() and not args.overwrite:
            print(f"SKIP {path.name}: already summarized")
            continue
        try:
            with path.open(encoding="utf-8") as file:
                transcript = json.load(file)
            summary, metadata = generate_summary(
                transcript, model=args.model, url=args.url,
                num_ctx=args.num_ctx, timeout=args.timeout
            )
            metadata["source_file"] = path.name
            summary_path.write_text(summary + "\n", encoding="utf-8")
            metadata_path.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8"
            )
            print(f"OK {path.name} ({metadata['eval_count']} output tokens)")
        except (OSError, ValueError, TypeError, requests.RequestException) as exc:
            print(f"ERROR {path.name}: {exc}")
            raise


if __name__ == "__main__":
    main()
