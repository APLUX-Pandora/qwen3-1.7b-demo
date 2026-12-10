"""Streaming text chat over the local OpenAI-compatible HTTP API with --thinking switch.

Tip: start the server with `sh openai/start.sh --async-init` for faster multi-shard loading.

Usage:
  python openai/examples/python/01_text_chat.py             # non-thinking streaming chat
  python openai/examples/python/01_text_chat.py --thinking  # reasoning mode
"""

import argparse
import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."
THINKING_PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode.")
    args = parser.parse_args()

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    if args.thinking:
        stream = client.chat.completions.create(
            model="Qwen3-1.7B",
            messages=[{"role": "user", "content": THINKING_PROMPT}],
            stream=True,
            temperature=0.6,
            top_p=0.95,
            reasoning_effort="medium",
            extra_body={"top_k": 20},
        )
        in_thinking = False
        in_answer = False
        for chunk in stream:
            if not chunk.choices:
                continue
            delta_obj = chunk.choices[0].delta
            r_delta = getattr(delta_obj, "reasoning_content", None)
            if r_delta:
                if not in_thinking:
                    print("=== Thinking ===")
                    in_thinking = True
                print(r_delta, end="", flush=True)
            if delta_obj.content:
                if not in_answer:
                    if in_thinking:
                        print()
                    print("=== Answer ===")
                    in_answer = True
                print(delta_obj.content, end="", flush=True)
        print()
    else:
        stream = client.chat.completions.create(
            model="Qwen3-1.7B",
            messages=[{"role": "user", "content": PROMPT}],
            stream=True,
            temperature=0.7,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                print(delta, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
