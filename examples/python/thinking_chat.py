"""Reasoning mode with Qwen3-1.7B recommended thinking parameters."""

from pandora_qwen3_1_7b import LanguageModel

MODEL_DIR = "models"
PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        messages = [{"role": "user", "content": PROMPT}]
        result = model.generate(
            messages,
            thinking=True,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
        )
        print("=== Thinking ===")
        print(result.thinking)
        print("=== Answer ===")
        print(result.text)
        print("finish_reason:", result.finish_reason)


if __name__ == "__main__":
    main()
