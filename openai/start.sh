#!/bin/sh
# Start the Qwen3-1.7B OpenAI-compatible API server and Web UI.
# Usage:
#   sh openai/start.sh --model-file models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu [--port 7860] [--max-concurrency 1] [--no-web] [--no-async-init]
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$SCRIPT_DIR/serve.py" "$@"
