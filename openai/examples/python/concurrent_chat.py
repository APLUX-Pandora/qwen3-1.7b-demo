"""Concurrent multi-client streaming and isolated conversations over HTTP."""

from concurrent.futures import ThreadPoolExecutor
import os
import threading

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
SESSIONS = [
    (
        "Alice",
        "My favorite color is cobalt blue. Reply in one short sentence.",
        "What did I say my favorite color is?",
    ),
    (
        "Bob",
        "My favorite city is Kyoto. Reply in one short sentence.",
        "What did I say my favorite city is?",
    ),
]


def _stream_turn(
    client: OpenAI,
    conv_id: str,
    name: str,
    turn: int,
    prompt: str,
    print_lock: threading.Lock,
) -> tuple[str, int]:
    chunks = 0
    parts: list[str] = []
    stream = client.responses.create(
        model="Qwen3-1.7B",
        conversation=conv_id,
        input=prompt,
        stream=True,
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20, "seed": 42},
    )
    for event in stream:
        if getattr(event, "type", None) == "response.output_text.delta":
            delta = getattr(event, "delta", "")
            if delta:
                chunks += 1
                parts.append(delta)
                if chunks == 1:
                    with print_lock:
                        print(f"[{name}] Turn {turn} streaming started...", flush=True)
    return "".join(parts), chunks


def run_client(
    name: str, p1: str, p2: str, print_lock: threading.Lock
) -> tuple[str, str, int, str, int]:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    conv = client.conversations.create()
    try:
        a1, c1 = _stream_turn(client, conv.id, name, 1, p1, print_lock)
        a2, c2 = _stream_turn(client, conv.id, name, 2, p2, print_lock)
        return name, a1, c1, a2, c2
    finally:
        client.conversations.delete(conv.id)


def main() -> None:
    print_lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_client, *s, print_lock) for s in SESSIONS]
        for fut in futs:
            name, a1, c1, a2, c2 = fut.result()
            print(f"[{name}] Turn 1 ({c1} chunks): {a1}")
            print(f"[{name}] Turn 2 ({c2} chunks): {a2}")


if __name__ == "__main__":
    main()
