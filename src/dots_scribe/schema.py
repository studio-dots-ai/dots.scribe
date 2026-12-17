"""Output schema, strict JSON parsing, and format exporters for dots.scribe."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_SPEAKER_LABEL_RE = re.compile(r"^speaker_\d+$")
_TOP_LEVEL_KEYS = frozenset({"speaker_count", "segments"})
_SEGMENT_KEYS = frozenset({"speaker", "start_s", "end_s", "text"})


class Segment(BaseModel):
    """A single speaker-attributed utterance segment."""

    speaker: str = Field(..., description="Speaker label, e.g. speaker_0")
    start_s: float = Field(..., ge=0.0, description="Segment start time in seconds")
    end_s: float = Field(..., ge=0.0, description="Segment end time in seconds")
    text: str = Field(..., description="Transcribed speech text in original language")

    @property
    def duration_s(self) -> float:
        return max(0.0, round(self.end_s - self.start_s, 3))


class TranscriptionResult(BaseModel):
    """Structured multi-speaker transcription result."""

    speaker_count: int = Field(0, ge=0)
    segments: list[Segment] = Field(default_factory=list)
    strict_json_ok: bool = Field(True)
    raw_text: str = Field("")
    duration_s: Optional[float] = Field(default=None)
    elapsed_s: Optional[float] = Field(default=None)
    finish_reason: Optional[str] = Field(default=None)
    model: Optional[str] = Field(default=None)

    def to_compact_dict(self) -> dict[str, Any]:
        """Return the canonical two-field JSON dictionary."""
        return {
            "speaker_count": self.speaker_count,
            "segments": [
                {
                    "speaker": s.speaker,
                    "start_s": round(float(s.start_s), 2),
                    "end_s": round(float(s.end_s), 2),
                    "text": s.text,
                }
                for s in self.segments
            ],
        }

    def to_json(self, indent: int | None = 2, compact: bool = False) -> str:
        payload = self.to_compact_dict() if compact else self.model_dump()
        return json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False)

    def to_rttm(self, file_id: str = "audio") -> str:
        """Export speaker turns in NIST RTTM format."""
        safe_file_id = _sanitize_token(file_id, fallback="audio")
        lines: list[str] = []
        for seg in self.segments:
            dur = max(0.01, seg.end_s - seg.start_s)
            safe_spk = _sanitize_token(seg.speaker, fallback="speaker_0")
            lines.append(
                f"SPEAKER {safe_file_id} 1 {seg.start_s:.3f} {dur:.3f} "
                f"<NA> <NA> {safe_spk} <NA> <NA>"
            )
        return "\n".join(lines) + ("\n" if lines else "")

    def to_srt(self) -> str:
        """Export speaker-attributed subtitles in SubRip (.srt) format."""
        blocks: list[str] = []
        for idx, seg in enumerate(self.segments, start=1):
            st = _format_srt_ts(seg.start_s)
            et = _format_srt_ts(seg.end_s)
            safe_spk = _sanitize_inline(seg.speaker)
            safe_txt = _sanitize_inline(seg.text)
            blocks.append(f"{idx}\n{st} --> {et}\n[{safe_spk}] {safe_txt}\n")
        return "\n".join(blocks)

    def to_vtt(self) -> str:
        """Export speaker-attributed captions in WebVTT (.vtt) format."""
        lines: list[str] = ["WEBVTT", ""]
        for seg in self.segments:
            st = _format_vtt_ts(seg.start_s)
            et = _format_vtt_ts(seg.end_s)
            safe_spk = _sanitize_inline(seg.speaker).replace(">", "").replace("<", "")
            safe_txt = _sanitize_inline(seg.text)
            lines.append(f"{st} --> {et}")
            lines.append(f"<v {safe_spk}>{safe_txt}")
            lines.append("")
        return "\n".join(lines)

    def to_text(self) -> str:
        """Export a human-readable timestamped transcript."""
        lines = [
            f"[{seg.start_s:07.2f} - {seg.end_s:07.2f}] {_sanitize_inline(seg.speaker)}: {_sanitize_inline(seg.text)}"
            for seg in self.segments
        ]
        return "\n".join(lines) + ("\n" if lines else "")


def _sanitize_token(value: str, *, fallback: str) -> str:
    cleaned = re.sub(r"\s+", "_", (value or "").strip())
    return cleaned or fallback


def _sanitize_inline(value: str) -> str:
    return re.sub(r"[\r\n]+", " ", value or "").strip()


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_ts(seconds: float) -> str:
    return _format_srt_ts(seconds).replace(",", ".")


def _is_strict_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _coerce_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def parse_scribe_json(
    raw_text: str,
    *,
    duration_s: float | None = None,
    elapsed_s: float | None = None,
    finish_reason: str | None = None,
    model: str | None = None,
) -> TranscriptionResult:
    """Parse model output into a validated TranscriptionResult.

    Enforces strict contract compliance for `strict_json_ok=True` (valid JSON
    without fences, exact required keys, finite non-negative timestamps with
    `start_s < end_s`, non-empty string text, `speaker_N` labels, chronological
    order, and accurate `speaker_count`). When recoverable minor deviations are
    repaired, `strict_json_ok` is set to `False`.
    """
    cleaned = (raw_text or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    strict_ok = True
    parsed: Any = None

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        strict_ok = False
        unfenced = _CODE_FENCE_RE.sub("", cleaned).strip()
        try:
            parsed = json.loads(unfenced)
        except json.JSONDecodeError:
            left = unfenced.find("{")
            right = unfenced.rfind("}")
            if left != -1 and right > left:
                try:
                    parsed = json.loads(unfenced[left : right + 1])
                except json.JSONDecodeError:
                    parsed = None

    if not isinstance(parsed, dict) or not isinstance(parsed.get("segments"), list):
        return TranscriptionResult(
            speaker_count=0,
            segments=[],
            strict_json_ok=False,
            raw_text=raw_text,
            duration_s=duration_s,
            elapsed_s=elapsed_s,
            finish_reason=finish_reason,
            model=model,
        )

    if set(parsed.keys()) != _TOP_LEVEL_KEYS:
        strict_ok = False

    segments: list[Segment] = []
    for item in parsed["segments"]:
        if not isinstance(item, dict):
            strict_ok = False
            continue

        if set(item.keys()) != _SEGMENT_KEYS:
            strict_ok = False

        raw_st = item.get("start_s", item.get("start"))
        raw_et = item.get("end_s", item.get("end"))
        if not ("start_s" in item and "end_s" in item and _is_strict_number(raw_st) and _is_strict_number(raw_et)):
            strict_ok = False

        st_num = _coerce_finite_float(raw_st)
        et_num = _coerce_finite_float(raw_et)

        raw_txt = item.get("text")
        if not isinstance(raw_txt, str):
            strict_ok = False
            continue
        txt = raw_txt.strip()

        raw_spk = item.get("speaker")
        if not isinstance(raw_spk, str) or not _SPEAKER_LABEL_RE.match(raw_spk.strip()):
            strict_ok = False
        spk = raw_spk.strip() if isinstance(raw_spk, str) and raw_spk.strip() else "speaker_0"

        if st_num is None or et_num is None or not txt:
            strict_ok = False
            continue

        if st_num < 0.0 or et_num <= st_num:
            strict_ok = False

        start_val = max(0.0, round(st_num, 2))
        end_val = max(start_val, round(et_num, 2))
        if end_val <= start_val:
            strict_ok = False
            continue

        segments.append(
            Segment(speaker=spk, start_s=start_val, end_s=end_val, text=txt)
        )

    sorted_segments = sorted(segments, key=lambda s: (s.start_s, s.end_s))
    if sorted_segments != segments:
        strict_ok = False
    segments = sorted_segments

    unique_speakers = {s.speaker for s in segments}
    raw_spk_count = parsed.get("speaker_count")
    if (
        isinstance(raw_spk_count, bool)
        or not isinstance(raw_spk_count, int)
        or raw_spk_count != len(unique_speakers)
    ):
        strict_ok = False

    return TranscriptionResult(
        speaker_count=len(unique_speakers),
        segments=segments,
        strict_json_ok=strict_ok,
        raw_text=raw_text,
        duration_s=duration_s,
        elapsed_s=elapsed_s,
        finish_reason=finish_reason,
        model=model,
    )
