"""vLLM server launcher CLI (`dots.scribe-serve`) with TM2S plugin & contract guards."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

from dots_scribe.audio import DEFAULT_AUDIO_DURATION_S
from dots_scribe.vllm_plugin import (
    PLUGIN_GROUP,
    PLUGIN_NAME,
    is_plugin_registered,
    resolve_vllm_plugins,
)


def build_vllm_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(args.model_name_or_path),
        "--served-model-name",
        args.served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dtype",
        args.dtype,
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--mm-processor-cache-gb",
        "0",
        "--no-enable-prefix-caching",
        "--limit-mm-per-prompt",
        '{"audio": 1}',
        "--compilation-config",
        '{"pass_config": {"fuse_allreduce_rms": false}}',
    ]
    if getattr(args, "trust_remote_code", False):
        cmd.append("--trust-remote-code")
    if args.allowed_local_media_path:
        cmd.extend(["--allowed-local-media-path", str(args.allowed_local_media_path)])
    if args.extra_vllm_args:
        cmd.extend(args.extra_vllm_args)
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch a dots.scribe OpenAI-compatible vLLM inference server."
    )
    parser.add_argument(
        "--model-name-or-path",
        required=True,
        help="Local checkpoint directory or Hugging Face repo id (BF16 or FP8).",
    )
    parser.add_argument("--served-model-name", default="dots-scribe")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--allowed-local-media-path", type=Path, default=None)
    parser.add_argument("--time-marker-interval-s", type=float, default=2.0)
    parser.add_argument("--time-marker-format", default="seconds")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to forwarding `--trust-remote-code` to vLLM (disabled by default).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved environment and vLLM command without starting the server.",
    )
    parser.add_argument(
        "extra_vllm_args",
        nargs=argparse.REMAINDER,
        help="Optional extra flags forwarded verbatim to `vllm serve` after `--`.",
    )
    args = parser.parse_args(argv)

    if args.extra_vllm_args and args.extra_vllm_args[0] == "--":
        args.extra_vllm_args = args.extra_vllm_args[1:]

    if not args.dry_run and not is_plugin_registered():
        print(
            f"ERROR: vLLM plugin '{PLUGIN_NAME}' is not registered in '{PLUGIN_GROUP}'.\n"
            "Install dots.scribe into the active Python environment (`pip install --no-deps -e .`) "
            "so vLLM can discover the plugin entry point.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    # A 20-minute mono PCM16 WAV at 16 kHz takes about 36.6 MiB.
    env.setdefault("VLLM_MAX_AUDIO_DECODE_DURATION_S", str(DEFAULT_AUDIO_DURATION_S))
    env.setdefault("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "50")
    env.update(
        {
            "VLLM_PLUGINS": resolve_vllm_plugins(env.get("VLLM_PLUGINS")),
            "DOTS_AUDIO_TIME_MARKER_INTERVAL_S": str(args.time_marker_interval_s),
            "DOTS_AUDIO_TIME_MARKER_FORMAT": str(args.time_marker_format),
            "DOTS_AUDIO_PAD_HOP": "0",
            "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4"),
            "OPENBLAS_NUM_THREADS": env.get("OPENBLAS_NUM_THREADS", "1"),
        }
    )
    cmd = build_vllm_command(args)

    if args.dry_run:
        print("ENV:")
        for k in (
            "VLLM_PLUGINS",
            "VLLM_MAX_AUDIO_DECODE_DURATION_S",
            "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB",
            "DOTS_AUDIO_TIME_MARKER_INTERVAL_S",
            "DOTS_AUDIO_TIME_MARKER_FORMAT",
            "DOTS_AUDIO_PAD_HOP",
        ):
            print(f"  {k}={env[k]}")
        print("CMD:")
        print("  " + shlex.join(_redact_command_for_display(cmd)))
        return 0

    os.execvpe(cmd[0], cmd, env)
    return 0


def _redact_command_for_display(cmd: list[str]) -> list[str]:
    """Redact common secret CLI flag values when printing dry-run commands."""
    secret_flags = {"--api-key", "--hf-token", "--token"}
    redacted: list[str] = []
    skip_next = False
    for token in cmd:
        if skip_next:
            redacted.append("***REDACTED***")
            skip_next = False
            continue
        if token in secret_flags:
            redacted.append(token)
            skip_next = True
            continue
        matched_prefix = False
        for flag in secret_flags:
            if token.startswith(flag + "="):
                redacted.append(f"{flag}=***REDACTED***")
                matched_prefix = True
                break
        if not matched_prefix:
            redacted.append(token)
    return redacted


if __name__ == "__main__":
    raise SystemExit(main())
