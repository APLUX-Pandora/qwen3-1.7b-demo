"""Opt-in asynchronous multi-shard model initialization with Qwen3-1.7B."""

import time

from pandora_qwen3_1_7b import LanguageModel

MODEL_DIR = "models"
PROMPT = "Explain in two sentences why asynchronous model loading helps edge applications."


def main() -> None:
    t0 = time.perf_counter()
    with LanguageModel.from_pretrained(MODEL_DIR, async_init=True) as model:
        load_ms = (time.perf_counter() - t0) * 1000.0
        print(f"async_init: {model.capabilities['async_init']}")
        print(f"load_ms: {load_ms:.1f}")
        result = model.generate(
            [{"role": "user", "content": PROMPT}],
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
        )
        print(result.text)
        print("finish_reason:", result.finish_reason)


if __name__ == "__main__":
    main()
