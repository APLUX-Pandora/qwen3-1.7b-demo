"""Single-instance multi-stream concurrent chat with isolated DynamicCache sessions.

Usage:
  python examples/python/03_concurrency.py
"""

import threading
from concurrent.futures import ThreadPoolExecutor

from pandora_qwen3_1_7b import DynamicCache, LanguageModel

MODEL_FILE = "models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu"
PROMPTS = [
    ("Alice", "My favorite color is cobalt blue. Reply in one short sentence."),
    ("Bob", "My favorite city is Kyoto. Reply in one short sentence."),
]
FOLLOWUPS = [
    ("Alice", "What did I say my favorite color is?"),
    ("Bob", "What did I say my favorite city is?"),
]


def _stream_turn(
    model: LanguageModel,
    cache: DynamicCache,
    name: str,
    turn: int,
    prompt: str,
    print_lock: threading.Lock,
) -> tuple[str, int]:
    chunks = 0
    parts: list[str] = []
    with model.generate_stream(
        [{"role": "user", "content": prompt}],
        past_key_values=cache,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        seed=42,
    ) as stream:
        for update in stream:
            if update.delta:
                chunks += 1
                parts.append(update.delta)
                if chunks == 1:
                    with print_lock:
                        print(f"[{name}] Turn {turn} streaming started...", flush=True)
        text = stream.result.text if stream.result is not None else "".join(parts)
    return text, chunks


def run_session(
    model: LanguageModel,
    name: str,
    p1: str,
    p2: str,
    print_lock: threading.Lock,
) -> tuple[str, str, int, str, int]:
    with DynamicCache() as cache:
        a1, c1 = _stream_turn(model, cache, name, 1, p1, print_lock)
        a2, c2 = _stream_turn(model, cache, name, 2, p2, print_lock)
        return name, a1, c1, a2, c2


def main() -> None:
    print_lock = threading.Lock()
    with LanguageModel.from_pretrained(MODEL_FILE, max_concurrency=2) as model:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(
                    run_session,
                    model,
                    PROMPTS[i][0],
                    PROMPTS[i][1],
                    FOLLOWUPS[i][1],
                    print_lock,
                )
                for i in range(2)
            ]
            for fut in futs:
                name, a1, c1, a2, c2 = fut.result()
                print(f"[{name}] Turn 1 ({c1} chunks): {a1}")
                print(f"[{name}] Turn 2 ({c2} chunks): {a2}")


if __name__ == "__main__":
    main()
