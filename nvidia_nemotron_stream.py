"""Stream responses (and optional reasoning) from NVIDIA-hosted Nemotron models via OpenAI SDK.

Usage:
  export NVIDIA_API_KEY="nvapi-..."
  python nvidia_nemotron_stream.py "Explain scalping risk management in 5 bullets"
"""

from __future__ import annotations

import argparse
import os
import sys

from openai import OpenAI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream completion output from NVIDIA NIM with OpenAI-compatible client."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Give a short market summary for XAUUSD.",
        help="Prompt content sent as the user message.",
    )
    parser.add_argument(
        "--model",
        default="nvidia/nemotron-3-nano-30b-a3b",
        help="NVIDIA model name.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-budget", type=int, default=16384)
    parser.add_argument(
        "--hide-reasoning",
        action="store_true",
        help="Only print final visible assistant content.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        print("Error: set NVIDIA_API_KEY in your environment.", file=sys.stderr)
        return 1

    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)

    completion = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        extra_body={
            "reasoning_budget": args.reasoning_budget,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        stream=True,
    )

    for chunk in completion:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        if not args.hide_reasoning:
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                print(reasoning, end="", flush=True)

        if delta.content is not None:
            print(delta.content, end="", flush=True)

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
