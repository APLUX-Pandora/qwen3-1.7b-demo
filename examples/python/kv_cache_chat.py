"""Multi-turn chat with DynamicCache reuse and disk snapshot save/load."""

from pathlib import Path
import tempfile

from pandora_qwen3_1_7b import DynamicCache, LanguageModel

MODEL_DIR = "models"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        with DynamicCache() as cache:
            r1 = model.generate(
                [{"role": "user", "content": "Remember this project code: ORION-42. Reply OK."}],
                past_key_values=cache,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            )
            print("Turn 1:", r1.text)
            print("Turn 1 cached_tokens:", r1.statistics["cached_tokens"])

            r2 = model.generate(
                [{"role": "user", "content": "What project code did I just ask you to remember?"}],
                past_key_values=cache,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            )
            print("Turn 2:", r2.text)
            print("Turn 2 cached_tokens:", r2.statistics["cached_tokens"])

            with tempfile.TemporaryDirectory() as tmp:
                snap_dir = Path(tmp) / "session_snap"
                cache.save(snap_dir)
                with DynamicCache.load(snap_dir, model) as restored:
                    r3 = model.generate(
                        [{"role": "user", "content": "Repeat the project code one more time."}],
                        past_key_values=restored,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.8,
                        top_k=20,
                    )
                    print("Restored Turn 3:", r3.text)
                    print("Restored cached_tokens:", r3.statistics["cached_tokens"])


if __name__ == "__main__":
    main()
