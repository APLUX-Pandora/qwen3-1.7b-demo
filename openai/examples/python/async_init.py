"""Send a request to the local OpenAI server started with `sh openai/start.sh --async-init`."""

import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
PROMPT = "Explain in two sentences why asynchronous model loading helps edge applications."


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    resp = client.chat.completions.create(
        model="Qwen3-1.7B",
        messages=[{"role": "user", "content": PROMPT}],
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20},
    )
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
