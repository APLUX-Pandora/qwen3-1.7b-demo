# OpenAI API

Chat with Qwen3-1.7B from any OpenAI client with streaming, thinking mode, persistent multi-turn conversations, single-instance concurrency, and explicit KV context reset.
The same server also shows the Web page.

## Quick start

On the device, from the Demo root, after [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model):

```bash
sh openai/start.sh               # API + Web page (default)
sh openai/start.sh --async-init  # Faster multi-shard model loading (default: off)
sh openai/start.sh --no-web      # API only
```

Leave it running. In a second terminal on the device, enter the Demo root, activate the environment and call it with curl:

```bash
cd qwen3-1.7b-demo
source .venv/bin/activate
sh openai/examples/curl/text_chat.sh
```

Or with the OpenAI Python client:

```bash
pip install -r openai/requirements.txt
python openai/examples/python/01_text_chat.py
```

Sample output:

```text
On-device NPU (Neural Processing Unit) inference improves privacy by processing data locally without sending it to the cloud, thus protecting sensitive information from being exposed. It also reduces latency by offloading computationally intensive tasks directly on the device, enabling faster real-time processing.
```

## Examples

Each example asks the same question as the [SDK example](../examples/README.md) of the same name.
Run them the same way as `01_text_chat.py`.

| Example | What it does |
| --- | --- |
| [python/01_text_chat.py](examples/python/01_text_chat.py) | Streaming text chat, with optional `--thinking` reasoning mode (`reasoning_effort: "medium"`) |
| [python/05_multi_turn.py](examples/python/05_multi_turn.py) | Persistent multi-turn conversation (save, resume, `--delete`) plus `/context` and `/reset` on an independent temporary session |
| [python/06_concurrency.py](examples/python/06_concurrency.py) | Concurrent multi-client streaming and isolated conversations (start server with `--max-concurrency 2`) |
| [python/07_tool_calling.py](examples/python/07_tool_calling.py) | Two-turn tool calling loop (`tools` + `role="tool"`) and `response_format=json_schema` structured output |
| [curl/text_chat.sh](examples/curl/text_chat.sh) | Text with curl |

When sampling fields are omitted in HTTP requests, the API uses the uniform SDK greedy default with unlimited output length. Official recommended sampling parameters (from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) `README.md` Best Practices and `generation_config.json`, recorded in `models.json` under `recommended_generation`):

| Mode | `temperature` | `top_p` | `top_k` |
| --- | --- | --- | --- |
| Non-thinking (default) | `0.7` | `0.8` | `20` |
| Thinking (`reasoning_effort: "medium"`) | `0.6` | `0.95` | `20` |

If endless repetitions occur, you may optionally pass `presence_penalty` between `0` and `2` (for example `1.5`).


### Tool calling and structured output (`07_tool_calling.py`)

```bash
python openai/examples/python/07_tool_calling.py
```

Sample output:

```text
=== 1. Two-Turn Tool Calling (/v1/chat/completions) ===
Turn 1 finish_reason: tool_calls
Turn 1 tool_calls: [{'id': 'call_90a1b2c30001', 'name': 'get_weather', 'arguments': '{"city":"Tokyo"}'}]
Local tool output: {"city": "Tokyo", "temperature": 22, "unit": "celsius", "condition": "sunny"}
Turn 2 answer: The current weather in Tokyo is **22°C** with **sunny** conditions.
Turn 2 finish_reason: stop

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

## Save and load a conversation

Calls are not saved by default. A request that names a conversation is: the server keeps its messages and KV cache under `run/`, and restores the KV cache by itself, also after a restart.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="local")
conv = client.conversations.create()
r1 = client.responses.create(model="Qwen3-1.7B", conversation=conv.id, input="Remember code ORION-42.", temperature=0.7, top_p=0.8, extra_body={"top_k": 20})
r2 = client.responses.create(model="Qwen3-1.7B", conversation=conv.id, input="What code did I give you?", temperature=0.7, top_p=0.8, extra_body={"top_k": 20})
items = client.conversations.items.list(conv.id)
client.conversations.delete(conv.id)
```

Runnable: [05_multi_turn.py](examples/python/05_multi_turn.py) saves one and prints its id; run it again with that id to load it, or pass `--delete <id>` to remove it.

## Web page

Open the printed `https://<device-ip>:7860/?token=…` address on your computer and accept the certificate warning once.
The page supports chat with offline Markdown rendering, thinking toggle, dynamic sampling presets (automatically switching between non-thinking `temperature=0.7, top_p=0.8, top_k=20` and thinking `temperature=0.6, top_p=0.95, top_k=20` when toggling Thinking while preserving manual edits), live context meter, and Reset Context (clears KV cache while preserving displayed chat history).
`--max-tokens N` sets the longest reply on the page (default `0`, unlimited); `--max-concurrency N` sets single-instance concurrent capacity (default `1`, using `hot_slots=1` DDR cold-slot swapping); `--no-async-init` disables asynchronous multi-shard model loading (enabled by default).

## Call it from another machine

Start the server with an API key of your choice in a file:

```bash
sh openai/start.sh --api-key-file <key-file>
```

Copy `run/tls/cert.pem` from the device to the other machine, then run any example there:

```bash
export SSL_CERT_FILE=<path-to>/cert.pem
export OPENAI_BASE_URL=https://<device-ip>:7860/v1
export OPENAI_API_KEY=<your-key>
python openai/examples/python/01_text_chat.py
```

## Limits

- Context window: 8192 tokens (text only; image, audio, video, and speech output are not supported). Native function calling (`tools`, `tool_choice`, `parallel_tool_calls`) and structured output (`response_format`: `text`, `json_object`, `json_schema`) are supported. Unsupported parameters are rejected with `unsupported_parameter`.
- Default concurrency is 1 (`--max-concurrency N` enables K-way concurrent streaming); up to 16 queued requests wait in order for 300 s.

See [HTTP_API.md](HTTP_API.md) for every endpoint, field and error.
