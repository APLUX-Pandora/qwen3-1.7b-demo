# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/text_chat.py](python/text_chat.py) | Streaming text chat with recommended non-thinking parameters |
| [python/thinking_chat.py](python/thinking_chat.py) | Reasoning mode (`thinking=True`) with recommended thinking parameters |
| [python/kv_cache_chat.py](python/kv_cache_chat.py) | Multi-turn `DynamicCache` reuse and disk snapshot save/load |
| [python/concurrent_chat.py](python/concurrent_chat.py) | Single-instance multi-stream concurrency (`max_concurrency=2`) with isolated caches |
| [python/context_control.py](python/context_control.py) | Explicit KV-cache inspection (`system_tokens`, `turn_tokens`), `cache.reset()`, and history re-seeding |
| [python/async_init.py](python/async_init.py) | Opt-in asynchronous multi-shard model loading (`async_init=True`) with load time and reply |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### text_chat.py

Streaming single-turn text chat with recommended non-thinking sampling parameters.

```bash
python examples/python/text_chat.py
```

Sample output:

```text
On-device NPU (Neural Processing Unit) inference improves privacy by processing data locally without sending it to the cloud, thus protecting sensitive information from being exposed. It also reduces latency by offloading computationally intensive tasks directly on the device, enabling faster real-time processing.
finish_reason: stop
statistics: {'cached_tokens': 1, 'context_tokens': 39, 'decode_tokens_per_second': 42.12, 'generated_tokens': 54, 'lm_ttft_ms': 60.97, 'new_prefill_tokens': 38, 'total_native_request_ms': 1437.80}
```

### thinking_chat.py

Reasoning mode (`thinking=True`) separating reasoning content from the final answer.

```bash
python examples/python/thinking_chat.py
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
```

### kv_cache_chat.py

Multi-turn conversation reusing `DynamicCache` and saving/reloading a cache snapshot.

```bash
python examples/python/kv_cache_chat.py
```

Sample output:

```text
Turn 1: OK.
Turn 1 cached_tokens: 1
Turn 2: ORION-42
Turn 2 cached_tokens: 41
Restored Turn 3: ORION-42
Restored cached_tokens: 71
```

### concurrent_chat.py

Single-instance concurrency (`max_concurrency=2`) with isolated caches per worker thread.

```bash
python examples/python/concurrent_chat.py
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

### context_control.py

Explicit KV cache inspection (`cache.query()`), immediate `cache.reset()`, and trimmed history re-seeding.

```bash
python examples/python/context_control.py
```

Sample output:

```text
Before reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 85, 'remaining_tokens': 8073, 'system_tokens': 11, 'turn_tokens': [35, 39], 'turns': 2, 'valid': True}
After reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 0, 'remaining_tokens': 8158, 'system_tokens': 0, 'turn_tokens': [], 'turns': 0, 'valid': True}
After reset + re-seed: Your secret number is 739.
Final cache query: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 75, 'remaining_tokens': 8083, 'system_tokens': 11, 'turn_tokens': [35, 29], 'turns': 2, 'valid': True}
```

### async_init.py

Opt-in asynchronous multi-shard model initialization (`async_init=True`), printing the active setting, load time, and reply.

```bash
python examples/python/async_init.py
```

Sample output:

```text
async_init: True
load_ms: 2181.0
Asynchronous model loading allows edge applications to start processing data immediately without waiting for models to load, which improves responsiveness and efficiency. This enables real-time decision-making and reduces latency in environments with limited bandwidth or power.
finish_reason: stop
```
