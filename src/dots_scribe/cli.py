"""Command-line interface (`dots.scribe` / `dots-scribe`) for audio transcription."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dots_scribe.client import DotsScribeClient
from dots_scribe.schema import TranscriptionResult


def _format_output(result: TranscriptionResult, fmt: str, file_id: str) -> str:
    if fmt == "json":
        return result.to_json(indent=2, compact=False) + "\n"
    if fmt == "compact-json":
        return result.to_json(indent=2, compact=True) + "\n"
    if fmt == "rttm":
        return result.to_rttm(file_id=file_id)
    if fmt == "srt":
        return result.to_srt()
    if fmt == "vtt":
        return result.to_vtt()
    if fmt == "text":
        return result.to_text()
    raise ValueError(f"Unsupported output format: {fmt}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dots.scribe",
        description=(
            "End-to-end multi-speaker speech transcription and diarization "
            "via vLLM OpenAI API or local Transformers."
        ),
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Input audio file path (wav, flac, mp3, m4a, ogg).",
    )
    parser.add_argument(
        "--backend",
        choices=("vllm", "hf"),
        default="vllm",
        help="Inference backend: OpenAI-compatible vLLM server or standalone HF Transformers.",
    )
    parser.add_argument(
        "--server",
        default="http://127.0.0.1:8000",
        help="Base URL of the vLLM server (used with --backend vllm).",
    )
    parser.add_argument(
        "--model",
        default="dots-scribe",
        help="Served model name for --backend vllm.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "Optional Bearer token for the OpenAI-compatible server "
            "(defaults to the DOTS_SCRIBE_API_KEY environment variable; "
            "prefer the env var to avoid exposing secrets in shell history)."
        ),
    )
    parser.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="Allow sending Bearer credentials over plaintext HTTP to non-loopback hosts.",
    )
    parser.add_argument(
        "--model-name-or-path",
        default=None,
        help="Local checkpoint path or HF repo id (required with --backend hf).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to trusting custom model code for --backend hf (disabled by default).",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="Model dtype for --backend hf (default: bfloat16).",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Device map for --backend hf (default: auto).",
    )
    parser.add_argument(
        "--format",
        choices=("compact-json", "json", "rttm", "srt", "vtt", "text"),
        default="compact-json",
        help="Output format (default: compact-json).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional output file path (prints to stdout when omitted).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Run N greedy repeats (vLLM backend) to verify deterministic outputs.",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Optional literal override system prompt text.",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="Optional path to a custom system prompt text file.",
    )
    parser.add_argument(
        "--user-prompt",
        default=None,
        help="Optional literal override user prompt text.",
    )
    parser.add_argument(
        "--user-prompt-file",
        type=Path,
        default=None,
        help="Optional path to a custom user prompt text file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sys_prompt = args.system_prompt_file if args.system_prompt_file is not None else args.system_prompt
    usr_prompt = args.user_prompt_file if args.user_prompt_file is not None else args.user_prompt
    deterministic = True

    api_key = args.api_key if args.api_key is not None else os.environ.get("DOTS_SCRIBE_API_KEY")

    if args.backend == "vllm":
        client = DotsScribeClient(
            base_url=args.server,
            model=args.model,
            api_key=api_key,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            timeout_s=args.timeout,
            allow_insecure_http=args.allow_insecure_http,
        )
        if args.repeat > 1:
            deterministic, hashes, result = client.verify_determinism(
                args.audio,
                repeats=args.repeat,
                max_tokens=args.max_tokens,
            )
            print(
                f"[determinism] ok={deterministic} hashes={hashes}",
                file=sys.stderr,
            )
        else:
            result = client.transcribe(
                args.audio,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
            )
    else:
        if not args.model_name_or_path:
            parser.error("--model-name-or-path is required when --backend hf is selected.")
        from dots_scribe.hf_runtime import DotsScribeHF

        runtime = DotsScribeHF(
            args.model_name_or_path,
            device_map=args.device_map,
            dtype=args.dtype,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            trust_remote_code=args.trust_remote_code,
        )
        result = runtime.transcribe(
            args.audio,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )

    rendered = _format_output(result, args.format, file_id=args.audio.stem)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    if not result.strict_json_ok:
        return 2
    if not deterministic:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
