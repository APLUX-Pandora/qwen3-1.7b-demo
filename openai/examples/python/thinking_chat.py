"""Reasoning mode over the OpenAI-compatible HTTP API with official thinking parameters."""

import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    resp = client.chat.completions.create(
        model="Qwen3-1.7B",
        messages=[{"role": "user", "content": PROMPT}],
        temperature=0.6,
        top_p=0.95,
        reasoning_effort="medium",
        extra_body={"top_k": 20},
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    print("=== Thinking ===")
    print(reasoning)
    print("=== Answer ===")
    print(msg.content)


if __name__ == "__main__":
    main()
