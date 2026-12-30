# Python API

`pandora_qwen3_1_7b` · On-device Qwen3-1.7B language model SDK for Qualcomm NPU (PNPU).

## Quick start

```python
from pandora_qwen3_1_7b import LanguageModel

with LanguageModel.from_pretrained("models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu") as model:
    result = model.generate(
        [{"role": "user", "content": "Hello!"}],
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
    )
    print(result.text)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `LanguageModel.from_pretrained` | `(model_file, *, context_length="auto", kv_cache_type="auto", runtime=None, max_concurrency=1, async_init=True, load_threads=3)` | `LanguageModel` | Load an encrypted `.pnpu` model file |
| `capabilities` | property | `dict[str, Any]` | Read-only model capabilities and defaults |
| `max_concurrency` | property | `int` | Configured maximum concurrent requests |
| `count_tokens` | `(messages, *, thinking=False, return_audio=False, past_key_values=None, max_new_tokens=None, tools=None, tool_choice=None, parallel_tool_calls=None, response_format=None)` | `TokenCount` | Measure prompt tokens (including `tools` overhead) and context fit |
| `generate` | `(messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None, top_k=None, repetition_penalty=None, presence_penalty=None, frequency_penalty=None, seed=None, prefill_error_threshold=None, thinking=False, return_audio=False, past_key_values=None, tools=None, tool_choice=None, parallel_tool_calls=None, response_format=None)` | `GenerationResult` | Run blocking text generation, tool calling, or structured output |
| `generate_stream` | `(messages, *, ...)` | context manager of `GenerationUpdate` | Stream incremental text, thinking, and tool call deltas |
| `close` | `()` | `None` | Release the model; safe to call twice |
| `DynamicCache` | `()` | `DynamicCache` | Cross-turn KV cache (`query`, `reset`, `save`, `load`, `rebuild`, `close`) |

See [Runtime](RUNTIME_API.md) for `Runtime`, `CpuOptions`, and `PnpuOptions`.

## Parameters

### Loading options (`from_pretrained`)

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_file` | `str \| Path` | required | `.pnpu` file path | Path to the encrypted `.pnpu` model file (e.g. `models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu`). Plaintext, tampered, or unencrypted files raise `InputError`. |
| `context_length` | `int \| str` | `"auto"` | `"auto"` (8192) or `512..131072` | Context window in tokens. |
| `kv_cache_type` | `str` | `"auto"` | `"auto"` (`"q8_0"`), `"q8_0"`, `"f16"` | KV cache precision (`"auto"` resolves to `"q8_0"`). |
| `runtime` | `Runtime \| None` | `None` | `Runtime` | Optional hardware settings (`PnpuOptions` or default `Runtime()`). Passing an external `Runtime` configured with incompatible options raises `UnsupportedFeatureError`. |
| `max_concurrency` | `int` | `1` | `1..64` | Maximum concurrent requests/sessions on one loaded model. |
| `async_init` | `bool` | `True` | `bool` | Parallel model initialization (`False` disables; non-`bool` raises `InputError`). |
| `load_threads` | `int` | `3` | `1..32` | Parallel initialization thread count when `async_init=True` (forced to `1` when `async_init=False`). |

`model.capabilities` includes `"backend": "pnpu"`, `"model_format": "pnpu"`, `"lms_authorized": True`, `"kv_cache_type"`, `"htp_sessions"`, `"context_capacity"`, `"async_init"`, `"load_threads"`, `"default_system_prompt": ""`, and `"prefill_error_threshold_default": 0`.

### `generate` and `generate_stream`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `messages` | `Sequence[Mapping]` | required | non-empty list | Chat messages (`system`, `user`, `assistant`, `tool`; `assistant` may carry `tool_calls`) |
| `max_new_tokens` | `int \| None` | `None` | `>= 1` or `None` | Output token cap; `None` runs up to context window |
| `do_sample` | `bool \| None` | `False` | bool | `False` uses greedy decoding; `True` enables sampling |
| `temperature` | `float \| None` | `1.0` | `> 0` | Sampling temperature; requires `do_sample=True` |
| `top_p` | `float \| None` | `1.0` | `(0, 1]` | Nucleus sampling threshold; requires `do_sample=True` |
| `top_k` | `int \| None` | `0` | `>= 0` | Top-k filter (`0` disables); requires `do_sample=True` |
| `repetition_penalty` | `float \| None` | `1.0` | `> 0` | Multiplicative repetition penalty (`1.0` disables) |
| `presence_penalty` | `float \| None` | `0.0` | `[-2.0, 2.0]` | Additive presence penalty |
| `frequency_penalty` | `float \| None` | `0.0` | `[-2.0, 2.0]` | Additive frequency penalty |
| `seed` | `int \| None` | `42` | `>= 0` | RNG seed for reproducible sampling |
| `prefill_error_threshold` | `int \| None` | `0` | `0..99` | Adaptive W8A16 2-slice residual threshold (`0` = pure W8A8 full speed; `1..99` = stricter compensation, e.g. `10` or `20`). Stateless per request. |
| `thinking` | `bool` | `False` | bool | Enable Qwen3 reasoning mode |
| `return_audio` | `bool` | `False` | `False` only | Audio output is unsupported; `True` raises `UnsupportedFeatureError` |
| `past_key_values` | `DynamicCache \| None` | `None` | `DynamicCache` | Reuse KV cache across turns (including `tool_calls` -> `role="tool"` turns) |
| `tools` | `Sequence[Mapping] \| None` | `None` | OpenAI function tool list | Function tool definitions rendered into the Qwen3 system prompt |
| `tool_choice` | `str \| Mapping \| None` | `"auto"` | `"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}` | Controls whether and which tool the model must call |
| `parallel_tool_calls` | `bool \| None` | `True` | bool | Allow multiple tool calls per turn (`False` limits to at most one call) |
| `response_format` | `Mapping \| None` | `None` | `{"type": "text"}`, `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}` | Constrain output to valid JSON or a JSON Schema via built-in grammar decoding |

SDK defaults are greedy (`do_sample=False`) with unlimited output length (`max_new_tokens=None`). Official recommended sampling presets (from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) `README.md` Best Practices and `generation_config.json`):

| Mode | `do_sample` | `temperature` | `top_p` | `top_k` |
| --- | --- | --- | --- | --- |
| Non-thinking (`thinking=False`, default) | `True` | `0.7` | `0.8` | `20` |
| Thinking (`thinking=True`) | `True` | `0.6` | `0.95` | `20` |

Optional anti-repetition adjustment: `presence_penalty` in `[0, 2]` (for example `1.5`) when needed.

Default system prompt is `""` (empty string, reported in `capabilities["default_system_prompt"]`). Pass `{"role": "system", "content": "..."}` as the first message to set a custom system prompt.

## Results and cleanup

### `GenerationResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Final assistant reply text |
| `thinking` | `str` | Reasoning text when `thinking=True`, else `""` |
| `audio` | `None` | Always `None` for text-only models |
| `tool_calls` | `list[dict[str, Any]]` | Parsed function calls `[{"id", "name", "arguments"}]` (empty list if none) |
| `finish_reason` | `str` | `"stop"`, `"tool_calls"`, `"length"`, or `"cancelled"` |
| `statistics` | `dict[str, Any]` | Token counts and timing metrics (includes `prefill_error_threshold`) |

### `GenerationUpdate`

| Field | Type | Meaning |
| --- | --- | --- |
| `delta` | `str` | New reply text chunk |
| `thinking_delta` | `str` | New reasoning text chunk |
| `audio_delta` | `None` | Always `None` |
| `text` | `str` | Cumulative reply text so far |
| `thinking` | `str` | Cumulative reasoning text so far |
| `tool_call_deltas` | `list[dict[str, Any]]` | Incremental tool call events `[{"index", "id", "name", "arguments"}]` |
| `finish_reason` | `str \| None` | `None` while streaming; final reason on last update |

### `TokenCount`

| Field | Type | Meaning |
| --- | --- | --- |
| `fits` | `bool` | Whether the prompt fits within usable context |
| `input_tokens` | `int` | Total formatted prompt tokens |
| `cached_tokens` | `int` | Tokens matched from `past_key_values` |
| `new_prefill_tokens` | `int` | Tokens requiring prefill |
| `context_capacity` | `int` | Maximum model context length |
| `context_usable_tokens` | `int` | Usable context budget after reserving output tokens |
| `reserved_output_tokens` | `int` | Output tokens reserved for the check |

### `DynamicCache.query()`

| Field | Type | Meaning |
| --- | --- | --- |
| `turns` | `int` | Number of completed turns currently stored in the cache |
| `system_tokens` | `int` | Token count of the rendered system prompt segment |
| `turn_tokens` | `list[int]` | Per-turn token counts from oldest to newest (including chat template tokens); satisfies `system_tokens + sum(turn_tokens) == logical_history_tokens` |
| `logical_history_tokens` | `int` | Total cached history tokens (`system_tokens + sum(turn_tokens)`) |
| `context_capacity` | `int` | Maximum model context length |
| `context_usable_tokens` | `int` | Usable context budget for conversation tokens |
| `remaining_tokens` | `int` | Remaining usable context tokens |
| `valid` | `bool` | Whether the cache is valid for subsequent turns (`cache.reset()` restores a valid empty cache) |

### Errors

| Exception | When |
| --- | --- |
| `InputError` | Invalid arguments, sampling parameter without `do_sample=True`, plaintext/tampered/corrupted `.pnpu` model file, or context length exceeded |
| `UnsupportedFeatureError` | Unsupported option such as `return_audio=True` or incompatible `Runtime` options |
| `BusyError` | Concurrent use of the same `DynamicCache` or exceeding `max_concurrency` |
| `ClosedError` | Calling a method on a closed model, cache, or stream |
| `ResourceError` | Missing model files or memory allocation failure |
| `AuthorizationError` | LMS license check failed |
| `BackendError` | Underlying NPU execution error |
| `InternalError` | Unexpected internal error |

All exceptions inherit from `Qwen3Error` and expose `.category`.

### Lifecycle

Use `with` blocks or close objects in order: streams first, then `DynamicCache`, then `LanguageModel`, then any external `Runtime`. Breaking out of a `generate_stream` block cancels generation cleanly and releases the slot. `close()` is safe to call twice.

```python
with LanguageModel.from_pretrained("models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu") as model:
    with model.generate_stream(
        [{"role": "user", "content": "Count to 5."}],
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
    ) as stream:
        for update in stream:
            print(update.delta, end="", flush=True)
```

## Advanced

- **Tool calling and structured output**: `model.capabilities` declares `tools=True`, `parallel_tool_calls=True`, `tool_format="qwen3"`, and `response_format=["text", "json_object", "json_schema"]`. Pass `tools` / `tool_choice` / `parallel_tool_calls` or `response_format` to `generate()` / `generate_stream()` (compatible with both `thinking=False` and `thinking=True`, and zero overhead when omitted). When `finish_reason == "tool_calls"`, `DynamicCache` commits the turn so a follow-up `role="tool"` turn hits the KV cache (`cached_tokens > 0`). `count_tokens()` accounts for `tools` prompt tokens.
- **Cross-turn KV cache and context control**: inspect `cache.query()` (`system_tokens`, `turn_tokens`, `remaining_tokens`), save/load snapshots with `cache.save(path)` / `DynamicCache.load(path, model)`, or clear KV immediately with `cache.reset()` and re-seed trimmed history on the next turn.
- **Single-instance concurrency**: open with `max_concurrency > 1` to serve concurrent requests using isolated `DynamicCache` instances.
- **Parallel initialization**: `async_init=True` is enabled by default (pass `async_init=False` to disable); `load_threads` (default `3`) controls parallel load threads when `async_init=True`. Check `model.capabilities["async_init"]` and `model.capabilities["load_threads"]` for the active settings.
- **Hardware settings**: see [Runtime](RUNTIME_API.md) for CPU affinity, PNPU performance modes, and NPU device selection (including dual-NPU `device_id=[0, 1]` on QCS9075).
- **Runnable scripts**: see the [examples](../examples/README.md).
