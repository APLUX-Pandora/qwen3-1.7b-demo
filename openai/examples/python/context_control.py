"""Explicit KV-cache reset via pandora-openai edge extension while keeping UI history."""

import json
import os
import urllib.request

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")


def http_json(method: str, path: str) -> dict:
    headers = {}
    if API_KEY and API_KEY != "local":
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(f"{BASE_URL}{path}", headers=headers, method=method)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    conv = client.conversations.create()
    try:
        r1 = client.responses.create(
            model="Qwen3-1.7B",
            conversation=conv.id,
            input="Remember this code: DELTA-99. Reply OK.",
            temperature=0.7,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        print("Turn 1:", r1.output_text)
        ctx_before = http_json("GET", f"/edge_extension/conversations/{conv.id}/context")
        print("Context before reset:", ctx_before)

        reset_res = http_json("POST", f"/edge_extension/conversations/{conv.id}/reset")
        print("Reset response:", reset_res)

        ctx_after = http_json("GET", f"/edge_extension/conversations/{conv.id}/context")
        print("Context after reset:", ctx_after)

        items = client.conversations.items.list(conv.id)
        print("Display items preserved:", len(items.data))

        r2 = client.responses.create(
            model="Qwen3-1.7B",
            conversation=conv.id,
            instructions="You are a concise assistant who always replies in one sentence.",
            input="Say hello after the context reset.",
            temperature=0.7,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        print("After reset reply:", r2.output_text)
        print("After reset cached_tokens:", r2.usage.input_tokens_details.cached_tokens)
    finally:
        client.conversations.delete(conv.id)


if __name__ == "__main__":
    main()
