"""Command-line interface (`dots.scribe` / `dots-scribe`) for audio transcription."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dots_scribe.audio import DEFAULT_AUDIO_DURATION_S
from dots_scribe.client import DotsScribeClient
from dots_scribe.long_audio import IncompleteChunkError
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

    long_group = parser.add_argument_group(
        "long-audio options (hour-scale chunking + AHC/PLDA-VBx speaker stitching)"
    )
    long_group.add_argument(
        "--long-audio",
        action="store_true",
        help=(
            "Experimental cross-chunk speaker stitching. Brief or overlapping "
            "turns may affect speaker counts. Prefer a single pass when possible."
        ),
    )
    long_group.add_argument(
        "--chunk-duration-s",
        type=float,
        default=None,
        help=f"Target chunk duration in seconds for --long-audio (default: {DEFAULT_AUDIO_DURATION_S}).",
    )
    long_group.add_argument(
        "--chunk-overlap-s",
        type=float,
        default=None,
        help="Optional boundary overlap in seconds for --long-audio (default: 0.0).",
    )
    long_group.add_argument(
        "--chunk-workers",
        type=int,
        default=1,
        help="Concurrent chunk requests for --long-audio with --backend vllm (default: 1).",
    )
    long_group.add_argument(
        "--ahc-threshold",
        type=float,
        default=None,
        help="Stage-1 AHC centroid-linkage Euclidean distance threshold (default: 0.65).",
    )
    long_group.add_argument(
        "--vbx-fa",
        type=float,
        default=None,
        help="Stage-2 VBx acoustic scaling parameter Fa (default: 0.22).",
    )
    long_group.add_argument(
        "--vbx-fb",
        type=float,
        default=None,
        help="Stage-2 VBx speaker regularization parameter Fb (default: 0.8).",
    )
    long_group.add_argument(
        "--vbx-max-iters",
        type=int,
        default=None,
        help="Maximum VBx iterations (default: 20).",
    )
    long_group.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional exact global speaker count constraint for --long-audio.",
    )
    long_group.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Optional minimum global speaker count for --long-audio.",
    )
    long_group.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Optional maximum global speaker count for --long-audio.",
    )
    long_group.add_argument(
        "--embedding-model",
        default=None,
        help="WeSpeaker ResNet34-LM HF repo ID or local checkpoint path.",
    )
    long_group.add_argument(
        "--plda-model",
        default=None,
        help="PLDA HF repo ID or local directory containing xvec_transform.npz and plda.npz.",
    )
    long_group.add_argument(
        "--embedding-device",
        default="auto",
        help="Device for WeSpeaker ResNet34-LM ('auto', 'cuda', or 'cpu').",
    )
    return parser


def _build_long_audio_config(args: argparse.Namespace):
    from dots_scribe.long_audio import LongAudioConfig

    overrides: dict[str, object] = {
        "max_workers": args.chunk_workers,
        "embedding_device": args.embedding_device,
    }
    optional_map = {
        "chunk_duration_s": args.chunk_duration_s,
        "chunk_overlap_s": args.chunk_overlap_s,
        "ahc_threshold": args.ahc_threshold,
        "vbx_fa": args.vbx_fa,
        "vbx_fb": args.vbx_fb,
        "vbx_max_iters": args.vbx_max_iters,
        "num_speakers": args.num_speakers,
        "min_speakers": args.min_speakers,
        "max_speakers": args.max_speakers,
        "embedding_model": args.embedding_model,
        "plda_model": args.plda_model,
    }
    for key, val in optional_map.items():
        if val is not None:
            overrides[key] = val
    return LongAudioConfig(**overrides)


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(argv)
    except IncompleteChunkError as exc:
        print(f"Transcription incomplete. {exc}", file=sys.stderr)
        return 2


def _run(argv: list[str] | None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sys_prompt = args.system_prompt_file if args.system_prompt_file is not None else args.system_prompt
    usr_prompt = args.user_prompt_file if args.user_prompt_file is not None else args.user_prompt
    deterministic = True

    if args.long_audio and args.repeat > 1:
        parser.error("--repeat > 1 is only supported for single-pass mode (without --long-audio).")

    api_key = args.api_key if args.api_key is not None else os.environ.get("DOTS_SCRIBE_API_KEY")
    long_cfg = _build_long_audio_config(args) if args.long_audio else None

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
        elif args.long_audio:
            result = client.transcribe_long(
                args.audio,
                long_audio_config=long_cfg,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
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
        if args.long_audio:
            result = runtime.transcribe_long(
                args.audio,
                long_audio_config=long_cfg,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
            )
        else:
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
