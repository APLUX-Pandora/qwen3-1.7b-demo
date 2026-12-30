"""OpenAI-compatible HTTP API and Web UI server for Qwen3-1.7B.

Usage:
    sh openai/start.sh --model-file models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu [--port 7860] [--no-web]
"""

from __future__ import annotations

import argparse
import sys

from pandora_openai import WebConfig, serve
from pandora_qwen3_1_7b import LanguageModel


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def _non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 (unlimited) or a positive integer")
    return n


def _context_length(value: str) -> str | int:
    if value == "auto":
        return "auto"
    n = int(value)
    if n < 512:
        raise argparse.ArgumentTypeError('must be "auto" or an integer >= 512')
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model-file",
        required=True,
        help="Path to the encrypted .pnpu model file (e.g. models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu).",
    )
    parser.add_argument(
        "--context-length",
        type=_context_length,
        default="auto",
        help='Context window in tokens: "auto" (8192) or an integer >= 512 (default: auto).',
    )
    parser.add_argument(
        "--kv-cache-type",
        choices=("auto", "q8_0", "f16"),
        default="auto",
        help='KV cache precision: "auto" (q8_0), "q8_0", or "f16" (default: auto).',
    )
    parser.add_argument(
        "--load-threads",
        type=_positive_int,
        default=3,
        help="Parallel initialization threads when --async-init is enabled (default: 3).",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=7860, help="Listen port (default: 7860).")
    parser.add_argument(
        "--max-concurrency",
        type=_positive_int,
        default=1,
        help="Maximum concurrent requests served by one model instance (default: 1).",
    )
    parser.add_argument(
        "--max-tokens",
        type=_non_negative_int,
        default=0,
        help="Default max output tokens for the Web UI (0 = unlimited; default: 0).",
    )
    parser.add_argument("--no-web", action="store_true", help="Disable the Web UI and serve API only.")
    parser.add_argument(
        "--async-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable parallel model initialization (default: enabled; pass --no-async-init to disable).",
    )
    parser.add_argument("--store-dir", default=None, help="Directory for conversation snapshots and TLS.")
    parser.add_argument("--api-key-file", default=None, help="Path to API key file for remote HTTPS access.")
    parser.add_argument("--tls-cert", default=None, help="Custom TLS certificate path.")
    parser.add_argument("--tls-key", default=None, help="Custom TLS private key path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    web_cfg = None
    if not args.no_web:
        web_cfg = WebConfig(
            title="Qwen3-1.7B",
            description="On-device PNPU language model with thinking mode and KV-cache control.",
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
        args.model_file,
        context_length=args.context_length,
        kv_cache_type=args.kv_cache_type,
        max_concurrency=args.max_concurrency,
        async_init=args.async_init,
        load_threads=args.load_threads,
    ) as model:
        serve(
            model,
            model_id="Qwen3-1.7B",
            host=args.host,
            port=args.port,
            web=web_cfg,
            store_dir=args.store_dir,
            api_key_file=args.api_key_file,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
