#!/usr/bin/env sh
set -eu
curl -sS http://127.0.0.1:7860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-1.7B",
    "messages": [{"role": "user", "content": "Explain in two sentences why on-device NPU inference improves privacy and latency."}],
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20
  }'
echo
