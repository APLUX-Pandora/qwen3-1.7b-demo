#ifndef PANDORA_QWEN3_1_7B_H
#define PANDORA_QWEN3_1_7B_H

#include <stdint.h>
#include <stddef.h>
#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PANDORA_QWEN3_1_7B_VERSION_MAJOR 2
#define PANDORA_QWEN3_1_7B_VERSION_MINOR 0
#define PANDORA_QWEN3_1_7B_VERSION_PATCH 0
#define PANDORA_QWEN3_1_7B_VERSION_STRING "2.0.0"
#define PANDORA_QWEN3_1_7B_ABI_VERSION 2

typedef enum pandora_qwen3_1_7b_status {
    PANDORA_QWEN3_1_7B_OK = 0,
    PANDORA_QWEN3_1_7B_ERR_INVALID_ARGUMENT = 1,
    PANDORA_QWEN3_1_7B_ERR_UNSUPPORTED = 2,
    PANDORA_QWEN3_1_7B_ERR_BUSY = 3,
    PANDORA_QWEN3_1_7B_ERR_CLOSED = 4,
    PANDORA_QWEN3_1_7B_ERR_RESOURCE = 5,
    PANDORA_QWEN3_1_7B_ERR_AUTHORIZATION = 6,
    PANDORA_QWEN3_1_7B_ERR_BACKEND = 7,
    PANDORA_QWEN3_1_7B_ERR_INTERNAL = 8,
    PANDORA_QWEN3_1_7B_ERR_CONTEXT_LENGTH_EXCEEDED = 9
} pandora_qwen3_1_7b_status_t;

typedef struct pandora_qwen3_1_7b_model pandora_qwen3_1_7b_model_t;
typedef struct pandora_qwen3_1_7b_cache pandora_qwen3_1_7b_cache_t;
typedef struct pandora_qwen3_1_7b_stream pandora_qwen3_1_7b_stream_t;

/* Library version string (statically allocated, do not free). */
const char* pandora_qwen3_1_7b_version(void);

/* Thread-local last error message (borrowed until next API call on this thread). */
const char* pandora_qwen3_1_7b_last_error(void);

/* Free a heap-allocated JSON string returned by this library. NULL is a no-op. */
void pandora_qwen3_1_7b_free_string(char* str);

/* Open an encrypted .pnpu model from `model_file` with default PNPU options.
 * `runtime` may be NULL to use the default SDK runtime.
 * `max_concurrency` must be >= 1.
 * On failure, `*out_model` is set to NULL. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_model_open(
    const char* model_file,
    pandora_runtime_t* runtime,
    int32_t max_concurrency,
    pandora_qwen3_1_7b_model_t** out_model);

/* Open an encrypted .pnpu model with JSON options.
 * `model_file` may be passed here or via `options_json["model_file"]`.
 * `runtime` may be NULL to use the default SDK runtime.
 * `options_json` may be NULL or a JSON object with optional fields:
 *   - "model_file": path to encrypted .pnpu model file
 *   - "context_length": "auto" (8192) or integer >= 512
 *   - "kv_cache_type": "auto" ("q8_0"), "q8_0", or "f16"
 *   - "max_concurrency": positive integer in [1, 64] (default 1)
 *   - "async_init": boolean (default true; pass false to opt out)
 *   - "load_threads": integer in [1, 32] (default 3 when async_init is true)
 * On failure, `*out_model` is set to NULL. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_model_open_json(
    const char* model_file,
    pandora_runtime_t* runtime,
    const char* options_json,
    pandora_qwen3_1_7b_model_t** out_model);

/* Close and free a model handle. Safe to pass NULL. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_model_close(
    pandora_qwen3_1_7b_model_t* model);

/* Return JSON object describing model capabilities. Caller frees `*out_json`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_model_capabilities_json(
    pandora_qwen3_1_7b_model_t* model,
    char** out_json);

/* Count tokens for `request_json` (optional `cache`). Caller frees `*out_json`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_model_count_tokens_json(
    pandora_qwen3_1_7b_model_t* model,
    const char* request_json,
    pandora_qwen3_1_7b_cache_t* cache,
    char** out_json);

/* Create an empty DynamicCache bound to `model`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_create(
    pandora_qwen3_1_7b_model_t* model,
    pandora_qwen3_1_7b_cache_t** out_cache);

/* Close and free a cache handle. Safe to pass NULL. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_close(
    pandora_qwen3_1_7b_cache_t* cache);

/* Query cache state as JSON (turns, logical_history_tokens, system_tokens,
 * turn_tokens, context_capacity, context_usable_tokens, remaining_tokens, valid).
 * Caller frees `*out_json`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_query_json(
    pandora_qwen3_1_7b_cache_t* cache,
    char** out_json);

/* Reset the cache (clears system prompt and all turns immediately without touching NPU).
 * Returns ERR_BUSY if a generation is currently running on this cache. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_reset(
    pandora_qwen3_1_7b_cache_t* cache);

/* Save a cache snapshot to a new directory `path`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_save(
    pandora_qwen3_1_7b_cache_t* cache,
    const char* path);

/* Load a cache snapshot from directory `path` into a new cache bound to `model`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_load(
    pandora_qwen3_1_7b_model_t* model,
    const char* path,
    pandora_qwen3_1_7b_cache_t** out_cache);

/* Rebuild a cache with optional new system prompt and retain_from_turn. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_cache_rebuild_json(
    pandora_qwen3_1_7b_cache_t* cache,
    const char* request_json);

/* Run synchronous generation. `cache` may be NULL for stateless calls.
 * Caller frees `*out_json`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_generate_json(
    pandora_qwen3_1_7b_model_t* model,
    const char* request_json,
    pandora_qwen3_1_7b_cache_t* cache,
    char** out_json);

/* Start asynchronous streaming generation. `cache` may be NULL. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_stream_start_json(
    pandora_qwen3_1_7b_model_t* model,
    const char* request_json,
    pandora_qwen3_1_7b_cache_t* cache,
    pandora_qwen3_1_7b_stream_t** out_stream);

/* Pull the next stream event as JSON.
 * Returns OK with `*out_event_json != NULL` for each event.
 * Returns OK with `*out_event_json == NULL` when the stream has ended cleanly.
 * Returns non-OK on stream error. Caller frees `*out_event_json`. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_stream_next_json(
    pandora_qwen3_1_7b_stream_t* stream,
    char** out_event_json);

/* Request cancellation of an in-flight stream. Thread-safe. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_stream_cancel(
    pandora_qwen3_1_7b_stream_t* stream);

/* Structured streaming event callback for pandora_qwen3_1_7b_request_submit_v2.
 * `event_json` is a JSON object describing one structured delta:
 *   {"type": "text_delta", "delta": "..."}
 *   {"type": "reasoning_delta", "delta": "..."}
 *   {"type": "tool_call_delta", "index": 0, "id": "...", "name": "...", "arguments": "..."}
 * Return non-zero to continue generation, or 0 to request cancellation. */
typedef int (*pandora_qwen3_1_7b_event_cb_t)(const char* event_json, void* user_data);

/* Submit a generation request with structured event callback.
 * `cache` may be NULL for stateless calls; `event_cb` may be NULL if only the final
 * result JSON is needed. `request_json` supports tools, tool_choice, parallel_tool_calls,
 * response_format (text / json_object / json_schema), role="tool", and assistant.tool_calls.
 * On success, `*out_result_json` receives the final JSON (including `tool_calls` and
 * `finish_reason`). Caller frees `*out_result_json` with pandora_qwen3_1_7b_free_string. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_request_submit_v2(
    pandora_qwen3_1_7b_model_t* model,
    const char* request_json,
    pandora_qwen3_1_7b_cache_t* cache,
    pandora_qwen3_1_7b_event_cb_t event_cb,
    void* user_data,
    char** out_result_json);

/* Cancel (if still running), wait for completion, and free the stream. Safe to pass NULL. */
pandora_qwen3_1_7b_status_t pandora_qwen3_1_7b_stream_close(
    pandora_qwen3_1_7b_stream_t* stream);

#ifdef __cplusplus
}
#endif

#endif /* PANDORA_QWEN3_1_7B_H */
