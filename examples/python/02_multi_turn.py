"""Multi-turn DynamicCache reuse, context inspection via query(), and explicit reset().

Usage:
  python examples/python/02_multi_turn.py
"""

from pandora_qwen3_1_7b import DynamicCache, LanguageModel

MODEL_FILE = "models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_FILE) as model:
        history: list[dict[str, str]] = []
        with DynamicCache() as cache:
            # Turn 1 & Turn 2: reuse KV cache across turns
            for idx, user_msg in enumerate(
                [
                    "Remember this project code: ORION-42. Reply OK.",
                    "My secret number is 739. What project code did I give you?",
                ],
                start=1,
            ):
                res = model.generate(
                    [{"role": "user", "content": user_msg}],
                    past_key_values=cache,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                )
                history.append({"role": "user", "content": user_msg})
                history.append({"role": "assistant", "content": res.text})
                print(f"Turn {idx}: {res.text}")
                print(f"Turn {idx} cached_tokens: {res.statistics['cached_tokens']}")

            # Inspect token breakdown per turn
            state = cache.query()
            print("Before reset:", state)
            assert state["system_tokens"] + sum(state["turn_tokens"]) == state["logical_history_tokens"]

            # Explicitly reset KV cache and re-seed only the latest turn
            cache.reset()
            print("After reset:", cache.query())

            trimmed = history[2:] + [{"role": "user", "content": "What is my secret number?"}]
            res_after = model.generate(
                trimmed,
                past_key_values=cache,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            )
            print("After reset + re-seed:", res_after.text)
            print("Final cache query:", cache.query())


if __name__ == "__main__":
    main()
