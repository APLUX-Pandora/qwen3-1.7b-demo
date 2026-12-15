"""OpenAI-compatible HTTP API and Web UI server for Qwen3-1.7B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pandora_openai import WebConfig, serve
from pandora_qwen3_1_7b import LanguageModel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve Qwen3-1.7B over an OpenAI-compatible HTTP API and Web UI."
    )
    parser.add_argument("--model-dir", default="models", help="Path to the downloaded model directory.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=7860, help="Listen port (default: 7860).")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Maximum concurrent requests served by one model instance (default: 1).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Default max output tokens for the Web UI (0 = unlimited; default: 0).",
    )
    parser.add_argument("--no-web", action="store_true", help="Disable the Web UI and serve API only.")
    parser.add_argument(
        "--async-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable asynchronous multi-shard model initialization (default: enabled; pass --no-async-init to disable).",
    )
    parser.add_argument("--store-dir", default=None, help="Directory for conversation snapshots and TLS.")
    parser.add_argument("--api-key-file", default=None, help="Path to API key file for remote HTTPS access.")
    args = parser.parse_args(argv)
    if args.max_concurrency <= 0:
        parser.error("--max-concurrency must be a positive integer")
    if args.max_tokens < 0:
        parser.error("--max-tokens must be 0 (unlimited) or a positive integer")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_dir = Path(args.model_dir)

    web_cfg = None
    if not args.no_web:
        web_cfg = WebConfig(
            title="Qwen3-1.7B",
            description="On-device NPU language model with thinking mode and KV-cache control.",
            max_tokens=None if args.max_tokens == 0 else args.max_tokens,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            thinking_generation={
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
            },
            examples=[
                {
                    "title": "Explain NPU quantization",
                    "text": "Explain in three concise bullet points how INT4 weight quantization accelerates on-device LLM inference.",
                },
                {
                    "title": "Quick math problem",
                    "text": "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?",
                },
                {
                    "title": "Bilingual summary",
                    "text": "用三句话总结端侧大模型相比云端推理的主要优势。",
                },
            ],
        )

    with LanguageModel.from_pretrained(
        model_dir,
        max_concurrency=args.max_concurrency,
        async_init=args.async_init,
    ) as model:
        serve(
            model,
            model_id="Qwen3-1.7B",
            host=args.host,
            port=args.port,
            web=web_cfg,
            store_dir=args.store_dir,
            api_key_file=args.api_key_file,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
