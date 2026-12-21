#!/usr/bin/env python3
"""Minimal Python SDK example for transcribing audio with dots.scribe via vLLM."""

from __future__ import annotations

import argparse
from pathlib import Path

from dots_scribe import DotsScribeClient, IncompleteChunkError


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe audio via a dots.scribe vLLM server.")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Base URL of vLLM server.")
    parser.add_argument("--model", default="dots-scribe", help="Served model name.")
    parser.add_argument("--audio", type=Path, required=True, help="Path to an audio file.")
    parser.add_argument(
        "--long-audio",
        action="store_true",
        help="Enable hour-scale chunking with AHC + PLDA-VBx global speaker stitching.",
    )
    parser.add_argument("--save-json", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--save-srt", type=Path, default=None, help="Optional SRT output path.")
    parser.add_argument("--save-rttm", type=Path, default=None, help="Optional RTTM output path.")
    args = parser.parse_args()

    client = DotsScribeClient(base_url=args.server, model=args.model)
    if args.long_audio:
        try:
            result = client.transcribe_long(args.audio, temperature=0.0)
        except IncompleteChunkError as exc:
            parser.exit(2, f"Transcription incomplete. {exc}\n")
    else:
        result = client.transcribe(args.audio, temperature=0.0)

    print(
        f"Speakers: {result.speaker_count} | Segments: {len(result.segments)} | "
        f"Duration: {result.duration_s}s | Elapsed: {result.elapsed_s}s | "
        f"Strict JSON: {result.strict_json_ok}"
    )
    print(result.to_text())

    if args.save_json:
        args.save_json.write_text(result.to_json(compact=True), encoding="utf-8")
    if args.save_srt:
        args.save_srt.write_text(result.to_srt(), encoding="utf-8")
    if args.save_rttm:
        args.save_rttm.write_text(result.to_rttm(file_id=args.audio.stem), encoding="utf-8")
    return 2 if args.long_audio and not result.strict_json_ok else 0


if __name__ == "__main__":
    raise SystemExit(main())
