"""Streaming text chat with optional thinking mode and opt-in async_init.

Usage:
  python examples/python/01_text_chat.py               # non-thinking streaming chat
  python examples/python/01_text_chat.py --thinking    # reasoning mode (thinking=True)
  python examples/python/01_text_chat.py --async-init  # faster multi-shard loading
"""

import argparse
import time

from pandora_qwen3_1_7b import LanguageModel

MODEL_DIR = "models"
PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."
THINKING_PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode.")
    parser.add_argument(
        "--async-init",
        action="store_true",
        help="Enable opt-in asynchronous multi-shard initialization (default: False).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    # Pass async_init=True to accelerate multi-shard model loading (default: False).
    with LanguageModel.from_pretrained(MODEL_DIR, async_init=args.async_init) as model:
        load_ms = (time.perf_counter() - t0) * 1000.0
        if args.async_init:
            print(f"async_init: {model.capabilities['async_init']} (load_ms: {load_ms:.1f})")

        if args.thinking:
            messages = [{"role": "user", "content": THINKING_PROMPT}]
            in_thinking = False
            in_answer = False
            with model.generate_stream(
                messages,
                thinking=True,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
            ) as stream:
                for update in stream:
                    if update.thinking_delta:
                        if not in_thinking:
                            print("=== Thinking ===")
                            in_thinking = True
                        print(update.thinking_delta, end="", flush=True)
                    if update.delta:
                        if not in_answer:
                            if in_thinking:
                                print()
                            print("=== Answer ===")
                            in_answer = True
                        print(update.delta, end="", flush=True)
                print()
                result = stream.result
        else:
            messages = [{"role": "user", "content": PROMPT}]
            with model.generate_stream(
                messages,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            ) as stream:
                for update in stream:
                    if update.delta:
                        print(update.delta, end="", flush=True)
                print()
                result = stream.result

        print("finish_reason:", result.finish_reason)
        print("statistics:", result.statistics)


if __name__ == "__main__":
    main()
