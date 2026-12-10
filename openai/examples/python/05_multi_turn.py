"""Persistent multi-turn conversation, /context inspection, and explicit /reset.

Usage:
  python openai/examples/python/05_multi_turn.py               # create, chat 2 turns, demo /reset, print id
  python openai/examples/python/05_multi_turn.py <conv_id>     # resume saved conversation (even after restart)
  python openai/examples/python/05_multi_turn.py --delete <id> # delete saved conversation
"""

import argparse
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


def demo_reset(client: OpenAI) -> None:
    """Demonstrate /context and /reset on an independent temporary conversation."""
    temp = client.conversations.create()
    try:
        r1 = client.responses.create(
            model="Qwen3-1.7B",
            conversation=temp.id,
            input="Remember this code: DELTA-99. Reply OK.",
            temperature=0.7,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        print("Reset demo Turn 1:", r1.output_text)
        ctx_before = http_json("GET", f"/edge_extension/conversations/{temp.id}/context")
        print("Context before reset:", ctx_before)

        reset_res = http_json("POST", f"/edge_extension/conversations/{temp.id}/reset")
        print("Reset response:", reset_res)

        ctx_after = http_json("GET", f"/edge_extension/conversations/{temp.id}/context")
        print("Context after reset:", ctx_after)

        items = client.conversations.items.list(temp.id)
        print("Display items preserved:", len(items.data))

        r2 = client.responses.create(
            model="Qwen3-1.7B",
            conversation=temp.id,
            instructions="You are a concise assistant who always replies in one sentence.",
            input="Say hello after the context reset.",
            temperature=0.7,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        print("After reset reply:", r2.output_text)
        print("After reset cached_tokens:", r2.usage.input_tokens_details.cached_tokens)
    finally:
        client.conversations.delete(temp.id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("conversation_id", nargs="?", default=None)
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    if args.delete:
        if not args.conversation_id:
            parser.error("--delete requires a conversation_id")
        client.conversations.delete(args.conversation_id)
        print("Deleted:", args.conversation_id)
        return

    if args.conversation_id:
        resp = client.responses.create(
            model="Qwen3-1.7B",
            conversation=args.conversation_id,
            input="Repeat the project code I told you earlier.",
            temperature=0.7,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        print("Resumed reply:", resp.output_text)
        print("cached_tokens:", resp.usage.input_tokens_details.cached_tokens)
        return

    # 1. Persistent conversation kept alive for resume / --delete
    conv = client.conversations.create()
    print("conversation_id:", conv.id)
    r1 = client.responses.create(
        model="Qwen3-1.7B",
        conversation=conv.id,
        input="Remember this project code: ORION-42. Reply OK.",
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20},
    )
    print("Turn 1:", r1.output_text)
    r2 = client.responses.create(
        model="Qwen3-1.7B",
        conversation=conv.id,
        input="What project code did I ask you to remember?",
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20},
    )
    print("Turn 2:", r2.output_text)
    print("Turn 2 cached_tokens:", r2.usage.input_tokens_details.cached_tokens)

    # 2. Separate temporary conversation for /context + /reset demonstration
    demo_reset(client)


if __name__ == "__main__":
    main()
