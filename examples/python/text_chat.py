"""Basic streaming text chat with Qwen3-1.7B recommended non-thinking parameters."""

from pandora_qwen3_1_7b import LanguageModel

MODEL_DIR = "models"
PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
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
