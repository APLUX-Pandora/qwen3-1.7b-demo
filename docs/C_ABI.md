# C ABI

`sdk/include/pandora_qwen3_1_7b.h` · `sdk/lib/libpandora_qwen3_1_7b.so` · On-device Qwen3-1.7B language model C API for Qualcomm NPU (PNPU).

## Build and link

First install the bundled `pandora-runtime` wheel (see [SDK install](../sdk/README.md#install)). Then from the Demo root, compile against the shipped header and library (which statically merges the PNPU runtime and loads Hexagon DSP skels from `sdk/lib/pnpu/`):

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_qwen3_1_7b -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pandora_qwen3_1_7b_model_open / pandora_qwen3_1_7b_model_open_json
  -> [optional] pandora_qwen3_1_7b_cache_create / cache_load
  -> pandora_qwen3_1_7b_generate_json
     OR pandora_qwen3_1_7b_request_submit_v2 (structured event callback)
     OR (stream_start_json -> stream_next_json ... -> stream_close)
  -> pandora_qwen3_1_7b_free_string (for every returned JSON string)
  -> pandora_qwen3_1_7b_cache_close
  -> pandora_qwen3_1_7b_model_close
```

Failed generation calls leave the model handle usable for subsequent requests. Close all streams and caches before closing the model.

`pandora_qwen3_1_7b_model_open(model_file, runtime, max_concurrency, out_model)` opens an encrypted `.pnpu` model with default PNPU options (`async_init=true`, `load_threads=3`, `context_length="auto"`, `kv_cache_type="auto"`). `pandora_qwen3_1_7b_model_open_json(model_file, runtime, options_json, out_model)` accepts an optional JSON object string with:

- `"model_file"`: path to encrypted `.pnpu` file (may also be passed in the `model_file` argument).
- `"context_length"`: `"auto"` (8192) or integer in `[512, 131072]`.
- `"kv_cache_type"`: `"auto"` (`"q8_0"`), `"q8_0"`, or `"f16"`.
- `"max_concurrency"`: positive integer in `[1, 64]` (default `1`).
- `"async_init"`: boolean (default `true`; pass `false` to disable parallel initialization; non-boolean returns `PANDORA_QWEN3_1_7B_ERR_INVALID_ARGUMENT`).
- `"load_threads"`: positive integer in `[1, 32]` (default `3`; forced to `1` when `async_init` is `false`).

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pandora_qwen3_1_7b_version` | Return library version string | `const char*` |
| `pandora_qwen3_1_7b_last_error` | Return thread-local last error message | `const char*` |
| `pandora_qwen3_1_7b_free_string` | Free a JSON string allocated by the library | `void` |
| `pandora_qwen3_1_7b_model_open` | Open an encrypted `.pnpu` model with optional Runtime and concurrency limit | status code |
| `pandora_qwen3_1_7b_model_open_json` | Open an encrypted `.pnpu` model with JSON options | status code |
| `pandora_qwen3_1_7b_model_close` | Close and release a model handle | status code |
| `pandora_qwen3_1_7b_model_capabilities_json` | Query model capabilities as JSON | status code |
| `pandora_qwen3_1_7b_model_count_tokens_json` | Count prompt tokens (including `tools` overhead) and check context fit | status code |
| `pandora_qwen3_1_7b_cache_create` | Create an empty KV cache bound to a model | status code |
| `pandora_qwen3_1_7b_cache_close` | Release a KV cache handle | status code |
| `pandora_qwen3_1_7b_cache_query_json` | Inspect cache token counts and remaining budget | status code |
| `pandora_qwen3_1_7b_cache_reset` | Clear KV cache state immediately | status code |
| `pandora_qwen3_1_7b_cache_save` | Persist cache snapshot to disk | status code |
| `pandora_qwen3_1_7b_cache_load` | Load a saved cache snapshot from disk | status code |
| `pandora_qwen3_1_7b_cache_rebuild_json` | Rebuild cache with updated system prompt or retained turns | status code |
| `pandora_qwen3_1_7b_generate_json` | Run blocking generation from JSON request | status code |
| `pandora_qwen3_1_7b_request_submit_v2` | Submit generation with structured event callback (`text_delta`, `reasoning_delta`, `tool_call_delta`) | status code |
| `pandora_qwen3_1_7b_stream_start_json` | Start streaming generation from JSON request | status code |
| `pandora_qwen3_1_7b_stream_next_json` | Fetch next streaming update JSON | status code |
| `pandora_qwen3_1_7b_stream_cancel` | Cancel an active stream | status code |
| `pandora_qwen3_1_7b_stream_close` | Close and release a stream handle | status code |

### Request options, tool calling, and structured output

`request_json` for `generate_json`, `stream_start_json`, `request_submit_v2`, and `model_count_tokens_json` supports:

- Sampling parameters: `do_sample`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `max_new_tokens`.
- `prefill_error_threshold`: optional integer in `[0, 99]` (default `0`; stateless per request).
- `thinking`: boolean (default `false`).
- `tools`: array of OpenAI-format function tool definitions (`{"type": "function", "function": {"name", "description", "parameters"}}`).
- `tool_choice`: `"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}`.
- `parallel_tool_calls`: boolean (default `true`; `false` constrains output to at most one tool call).
- `response_format`: `{"type": "text"}`, `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}`.
- `messages`: supports `role: "tool"` (with optional `tool_call_id` / `name`) and `assistant.tool_calls` (accepts both flat `{"id", "name", "arguments"}` and OpenAI nested `{"id", "type": "function", "function": {"name", "arguments"}}`).

Result and event payloads:

- `out_result_json` includes `"tool_calls"` (`[{"id", "name", "arguments"}]`) and sets `"finish_reason": "tool_calls"` when tool calls are emitted.
- `pandora_qwen3_1_7b_request_submit_v2` invokes `event_cb(event_json, user_data)` for each incremental event (`{"type": "text_delta", "delta": "..."}`, `{"type": "reasoning_delta", "delta": "..."}`, or `{"type": "tool_call_delta", "index": 0, "id": "...", "name": "...", "arguments": "..."}`). Return non-zero to continue or `0` to cancel.
- `pandora_qwen3_1_7b_stream_next_json` delta events include `"tool_call_deltas"` alongside `"delta"` and `"thinking_delta"`.
- Omitting `tools` and `response_format` incurs zero grammar overhead.

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PANDORA_QWEN3_1_7B_OK` | Operation succeeded | Read output and free allocated strings |
| `PANDORA_QWEN3_1_7B_ERR_INVALID_ARGUMENT` | Invalid input, JSON field, or plaintext/tampered `.pnpu` file | Check `last_error()` and fix request parameters or model file |
| `PANDORA_QWEN3_1_7B_ERR_UNSUPPORTED` | Unsupported feature requested | Disable the unsupported option |
| `PANDORA_QWEN3_1_7B_ERR_BUSY` | Cache or concurrency slot is busy | Retry later or use a separate cache |
| `PANDORA_QWEN3_1_7B_ERR_CLOSED` | Handle is already closed | Stop using the closed handle |
| `PANDORA_QWEN3_1_7B_ERR_RESOURCE` | Missing model file or out of memory | Verify model files and available memory |
| `PANDORA_QWEN3_1_7B_ERR_AUTHORIZATION` | LMS license verification failed | Run `sudo lms check` |
| `PANDORA_QWEN3_1_7B_ERR_BACKEND` | NPU execution error | Inspect `last_error()` and check device state |
| `PANDORA_QWEN3_1_7B_ERR_INTERNAL` | Unexpected internal failure | Report error with `last_error()` message |
| `PANDORA_QWEN3_1_7B_ERR_CONTEXT_LENGTH_EXCEEDED` | Prompt exceeds usable context window | Trim history or reset cache and retry |

## Threads and ownership

- `pandora_qwen3_1_7b_model_t` supports concurrent requests when opened with `max_concurrency > 1`.
- A `pandora_qwen3_1_7b_cache_t` must not be shared concurrently by two active requests (`PANDORA_QWEN3_1_7B_ERR_BUSY`).
- Every JSON string returned via an output `char**` parameter is owned by the caller and must be freed with `pandora_qwen3_1_7b_free_string`.
- `pandora_qwen3_1_7b_last_error()` returns a thread-local buffer valid until the next API call on the same thread.
- C++ exceptions never cross the C ABI boundary.

## Example

```c
#include "pandora_qwen3_1_7b.h"
#include <stdio.h>

int main(void) {
    pandora_qwen3_1_7b_model_t* model = NULL;
    if (pandora_qwen3_1_7b_model_open("models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu", NULL, 1, &model) != PANDORA_QWEN3_1_7B_OK) {
        fprintf(stderr, "open failed: %s\n", pandora_qwen3_1_7b_last_error());
        return 1;
    }
    char* out = NULL;
    const char* req = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}";
    if (pandora_qwen3_1_7b_generate_json(model, req, NULL, &out) == PANDORA_QWEN3_1_7B_OK) {
        printf("%s\n", out);
        pandora_qwen3_1_7b_free_string(out);
    }
    pandora_qwen3_1_7b_model_close(model);
    return 0;
}
```
