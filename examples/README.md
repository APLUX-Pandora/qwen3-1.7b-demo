# Examples

## Overview

Runnable Python scripts demonstrating Qwen3-1.7B on Qualcomm NPU (PNPU).

| Example | What it shows |
| --- | --- |
| [python/01_text_chat.py](python/01_text_chat.py) | Streaming text chat with optional `--thinking` mode and `--no-async-init` control |
| [python/02_multi_turn.py](python/02_multi_turn.py) | Multi-turn `DynamicCache` reuse, `cache.query()` token inspection, and explicit `cache.reset()` |
| [python/03_concurrency.py](python/03_concurrency.py) | Single-instance multi-stream concurrent chat (`max_concurrency=2`) with isolated `DynamicCache` sessions |
| [python/04_tool_calling.py](python/04_tool_calling.py) | Native two-turn tool calling loop (`tools` + `role="tool"`) with KV cache reuse and `response_format=json_schema` structured output |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### `01_text_chat.py`

Streaming text chat with optional `--thinking` mode and `--no-async-init` control.

```bash
python examples/python/01_text_chat.py
```

Output:

```text
On-device NPU inference improves privacy by performing computations locally, reducing data transmission and exposure to external networks. It also reduces latency by offloading processing directly from the cloud to the device, minimizing delays in real-time applications.
finish_reason: stop
statistics: {'cached_tokens': 0, 'context_tokens': 33, 'decode_tokens_per_second': 39.57, 'generated_tokens': 44, 'lm_ttft_ms': 45.88, 'new_prefill_tokens': 33, 'prefill_error_threshold': 0, 'prefill_tokens_per_second': 719.29, 'prompt_tokens': 33, 'queue_ms': 0.0, 'total_native_request_ms': 1171.61}
```

With thinking mode (`--thinking`):

```bash
python examples/python/01_text_chat.py --thinking
```

Output:

```text
=== Thinking ===
...
The average speed of the train is \boxed{80} km/h.
=== Answer ===
To determine the average speed of the train, we use the formula for average speed:
...
The average speed of the train is 80 km/h.
finish_reason: stop
```

Pass `--no-async-init` to disable parallel initialization (`async_init=False`).

### `02_multi_turn.py`

Multi-turn `DynamicCache` reuse, `cache.query()` token inspection, and explicit `cache.reset()`.

```bash
python examples/python/02_multi_turn.py
```

Output:

```text
Turn 1: OK.
Turn 1 cached_tokens: 0
Turn 2: ORION-42
Turn 2 cached_tokens: 30
Before reset: {'context_capacity': 8192, 'context_usable_tokens': 8192, 'logical_history_tokens': 62, 'remaining_tokens': 8130, 'system_tokens': 5, 'turn_tokens': [25, 32], 'turns': 2, 'valid': True}
After reset: {'context_capacity': 8192, 'context_usable_tokens': 8192, 'logical_history_tokens': 0, 'remaining_tokens': 8192, 'system_tokens': 0, 'turn_tokens': [], 'turns': 0, 'valid': True}
After reset + re-seed: I don't have access to your secret number or any personal information. If you have a question or need help with something else, feel free to ask!
Final cache query: {'context_capacity': 8192, 'context_usable_tokens': 8192, 'logical_history_tokens': 83, 'remaining_tokens': 8109, 'system_tokens': 5, 'turn_tokens': [32, 46], 'turns': 2, 'valid': True}
```

### `03_concurrency.py`

Single-instance multi-stream concurrent chat (`max_concurrency=2`) with isolated `DynamicCache` sessions.

```bash
python examples/python/03_concurrency.py
```

Output:

```text
[Alice] Turn 1 streaming started...
[Bob] Turn 1 streaming started...
[Alice] Turn 2 streaming started...
[Bob] Turn 2 streaming started...
[Alice] Turn 1 (8 chunks): My favorite color is cobalt blue.
[Alice] Turn 2 (10 chunks): You said your favorite color is cobalt blue.
[Bob] Turn 1 (6 chunks): My favorite city is Kyoto.
[Bob] Turn 2 (8 chunks): You said your favorite city is Kyoto.
```

### `04_tool_calling.py`

Native two-turn tool calling loop (`tools` + `role="tool"`) with KV cache reuse and `response_format=json_schema` structured output.

```bash
python examples/python/04_tool_calling.py
```

Output:

```text
=== 1. Two-Turn Tool Calling (DynamicCache) ===
Turn 1 finish_reason: tool_calls
Turn 1 tool_calls: [{'id': 'call_90a1b2c30001', 'name': 'get_weather', 'arguments': '{"city":"Tokyo"}'}]
Local tool output: {"city": "Tokyo", "temperature": 22, "unit": "celsius", "condition": "sunny"}
Turn 2 answer: The current weather in Tokyo is **22°C** and it's **sunny**.
Turn 2 cache stats: {'cached_tokens': 188, 'new_prefill_tokens': 44, 'finish_reason': 'stop'}

=== 2. Structured Output (json_schema) ===
Raw JSON: {
  "city": "Tokyo",
  "condition": "sunny",
  "temperature_c": 22,
  "umbrella_needed": false
}
Parsed object: {'city': 'Tokyo', 'condition': 'sunny', 'temperature_c': 22, 'umbrella_needed': False}
finish_reason: stop
```
