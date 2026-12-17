"""Unit tests for dots_scribe.time_markers (TM2S layout and idempotent insertion)."""

from __future__ import annotations

import pytest

from dots_scribe.time_markers import (
    AUDIO_PAD_TOKEN,
    audio_pad_span,
    insert_time_markers_into_ids,
    render_with_markers,
    time_marker_layout,
)


class _DummyTokenizer:
    """Minimal deterministic tokenizer stub for unit testing TM2S token insertion."""

    PAD_ID = 151676

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == AUDIO_PAD_TOKEN:
            return self.PAD_ID
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [1000 + ord(ch) for ch in text]


def test_time_marker_layout_seconds_basic() -> None:
    layout = time_marker_layout(num_audio_tokens=130, duration_s=10.0, interval_s=2.0)
    assert layout == [(0, "0"), (26, "2"), (52, "4"), (78, "6"), (104, "8")]


def test_time_marker_layout_fractional_interval_terminates() -> None:
    layout = time_marker_layout(num_audio_tokens=20, duration_s=2.0, interval_s=0.5)
    assert layout == [(0, "0"), (5, "0.5"), (10, "1"), (15, "1.5")]

    with pytest.raises(ValueError):
        time_marker_layout(num_audio_tokens=20, duration_s=2.0, interval_s=float("inf"))


def test_time_marker_layout_formats() -> None:
    bracket = time_marker_layout(num_audio_tokens=52, duration_s=4.0, interval_s=2.0, marker_format="bracket")
    assert bracket == [(0, "[00:00.00]"), (26, "[00:02.00]")]

    angle = time_marker_layout(num_audio_tokens=52, duration_s=4.0, interval_s=2.0, marker_format="angle")
    assert angle == [(0, "<0.00>"), (26, "<2.00>")]


def test_render_with_markers() -> None:
    rendered = render_with_markers(num_audio_tokens=6, span_token="P", duration_s=6.0, interval_s=2.0)
    assert rendered == "0PP2PP4PP"


def test_insert_time_markers_is_exact_and_idempotent() -> None:
    tok = _DummyTokenizer()
    pad = tok.PAD_ID
    base_ids = [1, 2, 3, 4, 5] + [pad] * 130 + [9, 10, 11]

    updated, layout = insert_time_markers_into_ids(
        base_ids, duration_s=10.0, tokenizer=tok, interval_s=2.0, marker_format="seconds"
    )
    assert layout == [(0, "0"), (26, "2"), (52, "4"), (78, "6"), (104, "8")]
    assert updated.count(pad) == 130
    assert len(updated) == len(base_ids) + 5
    assert updated[5] == tok.encode("0")[0]
    assert updated[6] == pad
    assert updated[5 + 1 + 26] == tok.encode("2")[0]

    assert audio_pad_span(updated, pad)[2] == 0
    again, layout2 = insert_time_markers_into_ids(
        updated, duration_s=10.0, tokenizer=tok, interval_s=2.0, marker_format="seconds"
    )
    assert again == updated
    assert layout2 == []


def test_insert_time_markers_short_audio_single_marker_idempotent() -> None:
    tok = _DummyTokenizer()
    pad = tok.PAD_ID
    base_ids = [1] + [pad] * 13 + [9]

    once, layout1 = insert_time_markers_into_ids(base_ids, duration_s=1.0, tokenizer=tok, interval_s=2.0)
    assert layout1 == [(0, "0")]
    assert once == [1, tok.encode("0")[0]] + [pad] * 13 + [9]

    twice, layout2 = insert_time_markers_into_ids(once, duration_s=1.0, tokenizer=tok, interval_s=2.0)
    assert twice == once
    assert layout2 == []
