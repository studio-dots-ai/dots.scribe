import json

import pytest

from dots_scribe.mini import audio_span, checked_result, mini_prompt, vllm_budgets
from dots_scribe.mini_decoding import TextGuard, loop_penalties
from dots_scribe.prompts import load_prompts
from dots_scribe.time_markers import AUDIO_PAD_TOKEN as PAD


@pytest.mark.parametrize(
    "frames, slots", [(1, 1), (99, 13), (100, 13), (109, 15), (3011, 392)]
)
def test_chunked_audio_length(frames, slots):
    prompt, count = mini_prompt(frames)
    assert prompt.count(PAD) == count == slots


def test_marker_boundaries_and_prompt():
    system, user = load_prompts()
    prompt, _ = mini_prompt(400)
    assert prompt == (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n<|audio_start|>0{PAD * 26}2{PAD * 26}<|audio_end|>{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    with pytest.raises(ValueError):
        mini_prompt(0)


def test_loops():
    assert loop_penalties([5] * 3) == {}
    assert loop_penalties([5] * 4) == {5: 50}
    assert loop_penalties([3, 7] * 3 + [3]) == {7: 50}


class Tokens:
    def convert_tokens_to_ids(self, tokens):
        assert tokens == ["text", "speaker", '":"']
        return [1, 2, 3]

    def decode(self, ids):
        return {4: "嗯", 5: '"', 6: "\\"}[ids[0]]


def test_guard_tracks_escaped_quotes_and_resets_between_turns():
    guard = TextGuard(Tokens())
    for token in [1, 3, 6, 5, 4, 4, 4, 4]:
        guard.advance(token)
    assert guard.penalties() == {4: 50}
    guard.advance(5)
    for timestamp in range(10, 20):
        for token in [2, 3, 7, 8, timestamp, 9, 9, 9, 9, 9, 1, 3, 4, 5]:
            guard.advance(token)
            assert not guard.penalties()


def test_duplicate_object():
    guard = TextGuard(Tokens())
    segment = [2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 1, 3, 4, 5]
    for token in segment * 2 + segment[:10]:
        guard.advance(token)
    assert guard.penalties() == {1: 50}


def test_overlap_and_clip_end():
    segments = [
        dict(speaker="speaker_1", start_s=1, end_s=2.03, text="嗯"),
        dict(speaker="speaker_0", start_s=0, end_s=1.5, text="Hello"),
    ]
    result = checked_result(
        json.dumps(dict(speaker_count=2, segments=segments)), 2, "mini"
    )
    assert result.speaker_count == 2
    assert [s.end_s for s in result.segments] == [1.5, 2]
    segments[0]["end_s"] = 10
    with pytest.raises(ValueError):
        checked_result(json.dumps(dict(speaker_count=2, segments=segments)), 2, "mini")


@pytest.mark.parametrize("raw", ['{"speaker_count":1,', "{}", '{"segments":[{}]}'])
def test_no_partial_results(raw):
    with pytest.raises(ValueError):
        checked_result(raw, 2, "mini")


def test_vllm_placeholder_expansion_matches_transformers():
    from dots_scribe.mini import audio_span, chat_prompt

    for frames in (77, 200, 201, 999, 3900, 60001):
        span, count = audio_span(frames)
        expanded = chat_prompt(PAD).replace(PAD, span)
        assert (expanded, count) == mini_prompt(frames)
        assert span.startswith("0" + PAD)
        assert span.count(PAD) == count


def test_guard_skips_prefill_and_penalizes_only_loop_continuation():
    import numpy as np

    guard = TextGuard(Tokens())
    scores = np.zeros((1, 16))
    guard(np.array([[1, 3, 4, 4, 4, 4]]), scores)
    assert not guard.ids
    for token in [1, 3, 4, 4, 4, 4]:
        guard(np.array([[token]]), scores)
    assert scores[0, 4] == -50
    assert np.count_nonzero(scores) == 1


def test_short_recordings_keep_vllm_defaults():
    assert vllm_budgets(39) == ({}, 22000)
    assert vllm_budgets(1200) == ({}, 22000)


def test_vllm_budgets_for_40_minute_recording():
    duration = 40 * 60
    span, slots = audio_span(duration * 100)
    assert slots == span.count(PAD) == 31200
    assert span.endswith("2398" + PAD * 26)
    options, output = vllm_budgets(duration)
    assert (options, output) == vllm_budgets(1200.01)
    assert options["max_num_batched_tokens"] >= slots
    assert output == 44000


def test_explicit_vllm_output_budget_keeps_encoder_settings():
    assert vllm_budgets(39, 512) == ({}, 512)
    assert vllm_budgets(2400, 32000) == (vllm_budgets(2400)[0], 32000)
