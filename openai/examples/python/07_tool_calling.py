"""Tool calling (2-turn loop) and json_schema output over the local OpenAI API.

Usage:
  python openai/examples/python/07_tool_calling.py
"""

from __future__ import annotations

import json
import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")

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
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    print("=== 1. Two-Turn Tool Calling (/v1/chat/completions) ===")
    messages: list[dict[str, object]] = [{"role": "user", "content": TOOL_PROMPT}]
    turn1 = client.chat.completions.create(
        model="Qwen3-1.7B",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20},
    )
    choice1 = turn1.choices[0]
    calls = choice1.message.tool_calls or []
    print("Turn 1 finish_reason:", choice1.finish_reason)
    print(
        "Turn 1 tool_calls:",
        [
            {"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
            for c in calls
        ],
    )

    messages.append(
        {
            "role": "assistant",
            "content": choice1.message.content,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.function.name,
                        "arguments": c.function.arguments,
                    },
                }
                for c in calls
            ],
        }
    )
    for c in calls:
        args = json.loads(c.function.arguments) if c.function.arguments else {}
        output = mock_get_weather(**args)
        print("Local tool output:", json.dumps(output))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": c.id,
                "content": json.dumps(output),
            }
        )

    stream = client.chat.completions.create(
        model="Qwen3-1.7B",
        messages=messages,
        tools=TOOLS,
        stream=True,
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20},
    )
    print("Turn 2 answer: ", end="", flush=True)
    finish2 = None
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
        if chunk.choices[0].finish_reason:
            finish2 = chunk.choices[0].finish_reason
    print()
    print("Turn 2 finish_reason:", finish2)

    print("\n=== 2. Structured Output (json_schema) ===")
    structured = client.chat.completions.create(
        model="Qwen3-1.7B",
        messages=[{"role": "user", "content": SCHEMA_PROMPT}],
        response_format=RESPONSE_FORMAT,
        temperature=0.7,
        top_p=0.8,
        extra_body={"top_k": 20},
    )
    raw_json = structured.choices[0].message.content or ""
    parsed = json.loads(raw_json)
    print("Raw JSON:", raw_json)
    print("Parsed object:", parsed)
    print("finish_reason:", structured.choices[0].finish_reason)


if __name__ == "__main__":
    main()
