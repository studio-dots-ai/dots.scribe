import json

import pytest

from dots_scribe.mini import checked_result, mini_prompt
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
