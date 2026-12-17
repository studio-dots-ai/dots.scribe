"""2-second interleaved time-marker (TM2S) layout and token insertion for dots.scribe.

During training and serving, dots.scribe interleaves plain-text integer second
anchors ("0", "2", "4", ...) directly inside the `<|audio_pad|>` token span at
offset `ceil(seconds / (duration_s / num_audio_tokens) - 1e-9)`.

Because the audio encoder outputs are scattered only onto `<|audio_pad|>`
positions, interleaving text tokens preserves exact audio feature alignment
while providing dense temporal grounding for timestamps and speaker diarization.
"""

from __future__ import annotations

import math
import os
from typing import Any, Sequence

AUDIO_PAD_TOKEN = "<|audio_pad|>"
ENV_TIME_MARKER_INTERVAL_S = "DOTS_AUDIO_TIME_MARKER_INTERVAL_S"
ENV_TIME_MARKER_FORMAT = "DOTS_AUDIO_TIME_MARKER_FORMAT"
ENV_AUDIO_PAD_HOP = "DOTS_AUDIO_PAD_HOP"


def config_from_env() -> tuple[float, str]:
    """Read TM2S interval and marker format from standard environment variables."""
    interval = float(os.environ.get(ENV_TIME_MARKER_INTERVAL_S, "0") or 0.0)
    fmt = os.environ.get(ENV_TIME_MARKER_FORMAT, "seconds") or "seconds"
    return interval, fmt


def _format_marker_text(seconds_f: float, marker_format: str) -> str:
    if marker_format == "seconds":
        rounded = round(seconds_f)
        if abs(seconds_f - rounded) < 1e-9:
            return str(int(rounded))
        return f"{seconds_f:g}"
    if marker_format == "bracket":
        centiseconds = int(round(seconds_f * 100.0))
        minutes, remainder = divmod(centiseconds, 6000)
        sec_v, fraction = divmod(remainder, 100)
        return f"[{minutes:02d}:{sec_v:02d}.{fraction:02d}]"
    return f"<{seconds_f:.2f}>"


def time_marker_layout(
    num_audio_tokens: int,
    duration_s: float,
    interval_s: float = 2.0,
    marker_format: str = "seconds",
) -> list[tuple[int, str]]:
    """Compute `(pad_offset, marker_text)` pairs for an audio token span.

    Args:
        num_audio_tokens: Number of `<|audio_pad|>` placeholders for the audio clip.
        duration_s: Exact decoded waveform duration in seconds (`len(wav) / sr`).
        interval_s: Spacing between consecutive time anchors in seconds (default: `2.0`).
        marker_format: `"seconds"` for bare seconds (`"0"`, `"2"`, `"4"`, ...),
            `"bracket"` for `[MM:SS.cc]`, or `"angle"` for `<T.TT>`.

    Returns:
        Sorted list of `(offset, marker_text)` pairs where `0 <= offset < num_audio_tokens`.
    """
    if not math.isfinite(interval_s) or not math.isfinite(duration_s):
        raise ValueError("interval_s and duration_s must be finite numbers")
    if interval_s <= 0 or num_audio_tokens <= 0 or duration_s <= 0:
        return []

    frame_s = float(duration_s) / float(num_audio_tokens)
    step_s = float(interval_s)
    result: list[tuple[int, str]] = []
    marker_idx = 0

    while True:
        seconds_f = marker_idx * step_s
        offset = int(math.ceil(seconds_f / frame_s - 1e-9))
        if offset >= num_audio_tokens:
            break
        result.append((offset, _format_marker_text(seconds_f, marker_format)))
        marker_idx += 1

    return result


def render_with_markers(
    num_audio_tokens: int,
    span_token: str,
    duration_s: float,
    interval_s: float = 2.0,
    marker_format: str = "seconds",
) -> str:
    """Render an audio pad span with interleaved time markers as a string."""
    if not math.isfinite(interval_s) or not math.isfinite(duration_s):
        raise ValueError("interval_s and duration_s must be finite numbers")
    if interval_s <= 0:
        return span_token * num_audio_tokens
    layout = time_marker_layout(num_audio_tokens, duration_s, interval_s, marker_format)
    parts: list[str] = []
    previous = 0
    for offset, marker in layout:
        parts.append(span_token * (offset - previous))
        parts.append(marker)
        previous = offset
    parts.append(span_token * (num_audio_tokens - previous))
    return "".join(parts)


def audio_pad_span(input_ids: Sequence[int], pad_id: int) -> tuple[int, int, int]:
    """Locate a single contiguous `<|audio_pad|>` span.

    Returns `(first, last, count)`. Returns `(first, last, 0)` if non-contiguous
    (e.g. markers have already been inserted), guaranteeing idempotency for
    multi-marker spans.
    """
    positions = [idx for idx, tok in enumerate(input_ids) if tok == pad_id]
    if not positions:
        return -1, -1, 0
    first, last = positions[0], positions[-1]
    if last - first + 1 != len(positions):
        return first, last, 0
    return first, last, len(positions)


def interleave_marker_token_ids(
    pad_tokens: Sequence[int],
    layout: Sequence[tuple[int, str]],
    tokenizer: Any,
) -> list[int]:
    """Interleave encoded marker token IDs into a contiguous sequence of pad IDs."""
    parts: list[int] = []
    previous = 0
    for offset, text in layout:
        if offset < previous or offset > len(pad_tokens):
            raise ValueError(
                f"Invalid time-marker offset {offset} for {len(pad_tokens)} audio pads"
            )
        parts.extend(pad_tokens[previous:offset])
        parts.extend(tokenizer.encode(text, add_special_tokens=False))
        previous = offset
    parts.extend(pad_tokens[previous:])
    return parts


def insert_time_markers_into_ids(
    input_ids: Sequence[int],
    duration_s: float,
    tokenizer: Any,
    interval_s: float = 2.0,
    marker_format: str = "seconds",
) -> tuple[list[int], list[tuple[int, str]]]:
    """Insert TM2S anchors into a single prompt `input_ids` list (idempotent).

    Returns:
        `(updated_input_ids, layout)`
    """
    if not math.isfinite(interval_s) or not math.isfinite(duration_s):
        raise ValueError("interval_s and duration_s must be finite numbers")
    pad_id = tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
    if not isinstance(pad_id, int) or pad_id < 0:
        raise ValueError(f"Tokenizer does not define a valid token id for {AUDIO_PAD_TOKEN}")

    first, _last, n_pad = audio_pad_span(input_ids, pad_id)
    if n_pad <= 0 or duration_s <= 0 or interval_s <= 0:
        return list(input_ids), []

    layout = time_marker_layout(n_pad, duration_s, interval_s, marker_format)
    if not layout:
        return list(input_ids), []

    # Guard single-marker (short audio, e.g. <2s) idempotency: if the leading
    # offset-0 marker tokens already immediately precede the audio pad span,
    # treat the sequence as already marked.
    if len(layout) == 1 and layout[0][0] == 0:
        marker_ids = list(tokenizer.encode(layout[0][1], add_special_tokens=False))
        if (
            marker_ids
            and first >= len(marker_ids)
            and list(input_ids[first - len(marker_ids) : first]) == marker_ids
        ):
            return list(input_ids), []

    ids = list(input_ids)
    interleaved = interleave_marker_token_ids(ids[first : first + n_pad], layout, tokenizer)
    ids[first : first + n_pad] = interleaved
    return ids, layout
