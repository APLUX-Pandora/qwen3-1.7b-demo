"""Streaming chat completion over the local OpenAI-compatible HTTP API."""

import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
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
