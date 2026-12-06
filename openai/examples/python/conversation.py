"""Persistent multi-turn conversation using /v1/responses and /v1/conversations.

Usage:
  python3 openai/examples/python/conversation.py                 # create, chat 2 turns, print id
  python3 openai/examples/python/conversation.py <conv_id>       # resume after restart
  python3 openai/examples/python/conversation.py --delete <id>   # delete conversation
"""

import argparse
import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")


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


if __name__ == "__main__":
    main()
