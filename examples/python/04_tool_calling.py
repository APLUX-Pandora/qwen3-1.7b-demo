"""Native tool calling (2-turn DynamicCache loop) and json_schema structured output.

Usage:
  python examples/python/04_tool_calling.py
"""

from __future__ import annotations

import json

from pandora_qwen3_1_7b import DynamicCache, LanguageModel

MODEL_FILE = "models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu"

TOOL_PROMPT = (
    "What is the current weather in Tokyo? Please check using the weather tool."
)
SCHEMA_PROMPT = (
    "Extract a structured weather summary from this report: "
    "Tokyo is 22 degrees Celsius and sunny today, with no rain expected."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    }
]

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "city_weather_summary",
        "schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temperature_c": {"type": "integer"},
                "condition": {"type": "string"},
                "umbrella_needed": {"type": "boolean"},
            },
            "required": ["city", "temperature_c", "condition", "umbrella_needed"],
        },
    },
}


def mock_get_weather(city: str, unit: str = "celsius") -> dict[str, object]:
    return {
        "city": city,
        "temperature": 22 if unit == "celsius" else 72,
        "unit": unit,
        "condition": "sunny",
    }


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_FILE) as model:
        print("=== 1. Two-Turn Tool Calling (DynamicCache) ===")
        with DynamicCache() as cache:
            with model.generate_stream(
                [{"role": "user", "content": TOOL_PROMPT}],
                tools=TOOLS,
                tool_choice="auto",
                past_key_values=cache,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            ) as stream:
                deltas = []
                for update in stream:
                    if update.tool_call_deltas:
                        deltas.extend(update.tool_call_deltas)
                turn1 = stream.result

            print("Turn 1 finish_reason:", turn1.finish_reason)
            print("Turn 1 tool_calls:", turn1.tool_calls)

            tool_messages = []
            for call in turn1.tool_calls:
                args = json.loads(call["arguments"]) if call["arguments"] else {}
                output = mock_get_weather(**args)
                print("Local tool output:", json.dumps(output))
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(output),
                    }
                )

            with model.generate_stream(
                tool_messages,
                tools=TOOLS,
                past_key_values=cache,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
            ) as stream:
                print("Turn 2 answer: ", end="", flush=True)
                for update in stream:
                    if update.delta:
                        print(update.delta, end="", flush=True)
                print()
                turn2 = stream.result

            print(
                "Turn 2 cache stats:",
                {
                    "cached_tokens": turn2.statistics.get("cached_tokens"),
                    "new_prefill_tokens": turn2.statistics.get("new_prefill_tokens"),
                    "finish_reason": turn2.finish_reason,
                },
            )

        print("\n=== 2. Structured Output (json_schema) ===")
        structured = model.generate(
            [{"role": "user", "content": SCHEMA_PROMPT}],
            response_format=RESPONSE_FORMAT,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
        )
        parsed = json.loads(structured.text)
        print("Raw JSON:", structured.text)
        print("Parsed object:", parsed)
        print("finish_reason:", structured.finish_reason)


if __name__ == "__main__":
    main()
