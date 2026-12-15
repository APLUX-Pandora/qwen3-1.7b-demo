# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/01_text_chat.py](python/01_text_chat.py) | Streaming text chat with optional `--thinking` reasoning mode and `--async-init` loading |
| [python/05_multi_turn.py](python/05_multi_turn.py) | Multi-turn `DynamicCache` reuse, `cache.query()` token breakdown, and explicit `cache.reset()` + history re-seeding |
| [python/06_concurrency.py](python/06_concurrency.py) | Single-instance multi-stream concurrency (`max_concurrency=2`) with isolated caches |
| [python/07_tool_calling.py](python/07_tool_calling.py) | Two-turn native tool calling with `DynamicCache` KV reuse and `json_schema` structured output |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### 01_text_chat.py

Streaming single-turn text chat with recommended non-thinking parameters by default. Pass `--thinking` for reasoning mode (`thinking=True` with recommended thinking parameters) or `--async-init` for opt-in asynchronous multi-shard model loading.

```bash
python examples/python/01_text_chat.py
```

Sample output:

```text
On-device NPU (Neural Processing Unit) inference improves privacy by processing data locally without sending it to the cloud, thus protecting sensitive information from being exposed. It also reduces latency by offloading computationally intensive tasks directly on the device, enabling faster real-time processing.
finish_reason: stop
statistics: {'cached_tokens': 1, 'context_tokens': 39, 'decode_tokens_per_second': 36.47, 'generated_tokens': 54, 'lm_ttft_ms': 193.61, 'new_prefill_tokens': 38, 'total_native_request_ms': 1695.78}
```

With `--thinking`:

```bash
python examples/python/01_text_chat.py --thinking
```

Sample output:

```text
=== Thinking ===
Okay, let's see. The problem says a train travels 180 km in 2 hours and 15 minutes. I need to find the average speed in km/h. Alright, average speed is total distance divided by total time, right?
...
So yes, 80 km/h. That seems right.
=== Answer ===
The average speed is calculated by dividing the total distance by the total time.

**Total Distance** = 180 km
**Total Time** = 2 hours 15 minutes = 2.25 hours

Average Speed = 180 km / 2.25 h = 80 km/h

**Answer:** The train's average speed is 80 km/h.
finish_reason: stop
statistics: {'cached_tokens': 1, 'context_tokens': 46, 'decode_tokens_per_second': 40.50, 'generated_tokens': 696, 'lm_ttft_ms': 138.21, 'new_prefill_tokens': 45, 'total_native_request_ms': 17362.58}
```

### 05_multi_turn.py

Multi-turn conversation reusing `DynamicCache`, inspecting per-turn token usage via `cache.query()`, resetting KV cache via `cache.reset()`, and re-seeding trimmed history.

```bash
python examples/python/05_multi_turn.py
```

Sample output:

```text
Turn 1: OK.
Turn 1 cached_tokens: 1
Turn 2: ORION-42
Turn 2 cached_tokens: 41
Before reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 77, 'remaining_tokens': 8081, 'system_tokens': 11, 'turn_tokens': [30, 36], 'turns': 2, 'valid': True}
After reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 0, 'remaining_tokens': 8158, 'system_tokens': 0, 'turn_tokens': [], 'turns': 0, 'valid': True}
After reset + re-seed: Your secret number is 739.
Final cache query: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 72, 'remaining_tokens': 8086, 'system_tokens': 11, 'turn_tokens': [32, 29], 'turns': 2, 'valid': True}
```

### 06_concurrency.py

Single-instance concurrency (`max_concurrency=2`) with isolated caches per worker thread.

```bash
python examples/python/06_concurrency.py
```

Sample output:

```text
[Alice] Turn 1 streaming started...
[Bob] Turn 1 streaming started...
[Alice] Turn 2 streaming started...
[Bob] Turn 2 streaming started...
[Alice] Turn 1 (22 chunks): Cobalt blue is a vibrant and calming color that brings a sense of depth and elegance to any space.
[Alice] Turn 2 (10 chunks): You said your favorite color is cobalt blue.
[Bob] Turn 1 (19 chunks): Kyoto is a city known for its beautiful temples, serene atmosphere, and rich cultural heritage.
[Bob] Turn 2 (8 chunks): You said your favorite city is Kyoto.
```

### 07_tool_calling.py

Two-turn native tool calling loop (`tool_choice="auto"` -> `role="tool"` continuation on `DynamicCache` with prefix KV cache reuse) followed by `response_format={"type": "json_schema", ...}` structured output, using recommended non-thinking sampling parameters.

```bash
python examples/python/07_tool_calling.py
```

Sample output:

```text
=== 1. Two-Turn Tool Calling (DynamicCache) ===
Turn 1 finish_reason: tool_calls
Turn 1 tool_calls: [{'arguments': '{"city":"Tokyo"}', 'id': 'call_90a1b2c30001', 'name': 'get_weather'}]
Local tool output: {"city": "Tokyo", "temperature": 22, "unit": "celsius", "condition": "sunny"}
Turn 2 answer: The current weather in Tokyo is 22°C, and it is sunny.
Turn 2 cache stats: {'cached_tokens': 203, 'new_prefill_tokens': 43, 'finish_reason': 'stop'}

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
