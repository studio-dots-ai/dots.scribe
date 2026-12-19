"""Offline chunk completion, diagnostics and CLI output checks."""

import json

import numpy as np
import pytest
import soundfile as sf

from dots_scribe import (
    AudioChunkWindow,
    DotsScribeClient,
    IncompleteChunkError,
    LongAudioTranscriber,
    TranscriptionResult,
    parse_scribe_json,
    stitch_chunk_results,
)
from dots_scribe.cli import main

SILENCE = '{"speaker_count":0,"segments":[]}'
PARTIAL = '{"speaker_count":1,"segments":['
RECOVERABLE = '{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":0.2,"text":"ok"}]}'


@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    audio = tmp_path / "private-recording.wav"
    sf.write(audio, np.zeros(121 * 16000, dtype="float32"), 16000)
    monkeypatch.setattr(
        LongAudioTranscriber, "_ensure_clustering_models", lambda self: (None, None)
    )

    def run(last, *extra):
        replies = iter([parse_scribe_json(SILENCE, finish_reason="stop"), last])
        monkeypatch.setattr(
            DotsScribeClient, "transcribe", lambda *a, **kw: next(replies)
        )
        return main(
            ["--audio", str(audio), "--long-audio", "--chunk-duration-s", "60", *extra]
        )

    return run


@pytest.mark.parametrize(
    "payload,reason,expected",
    [
        (SILENCE, "length", "truncated"),
        (RECOVERABLE, "length", "truncated"),
        (PARTIAL, "stop", "no usable segments"),
        (SILENCE, "private-backend-message", "did not finish normally"),
    ],
)
def test_fatal_chunk_leaves_output_intact(
    run_cli, tmp_path, capsys, payload, reason, expected
):
    target = tmp_path / "previous.txt"
    target.write_text("original")
    failed = parse_scribe_json(payload, finish_reason=reason)
    failed.raw_text = "private-response"
    assert run_cli(failed, "-o", str(target)) == 2
    assert target.read_text() == "original"
    log = capsys.readouterr()
    assert not log.out
    assert "Chunk 1 (" in log.err and "121.000 s)" in log.err and expected in log.err
    assert "private-" not in log.err


def test_silence_is_a_valid_chunk(run_cli, capsys):
    with pytest.warns(UserWarning, match="experimental"):
        assert run_cli(parse_scribe_json(SILENCE, finish_reason="stop")) == 0
    assert json.loads(capsys.readouterr().out) == {"speaker_count": 0, "segments": []}


def test_non_strict_but_usable_chunk_is_reported(run_cli, capsys):
    with pytest.warns(UserWarning) as notices:
        assert (
            run_cli(
                parse_scribe_json(RECOVERABLE, finish_reason="stop"), "--format", "json"
            )
            == 2
        )
    assert any(
        "Chunk 1 (" in str(w.message) and "non-strict JSON" in str(w.message)
        for w in notices
    )
    result = json.loads(capsys.readouterr().out)
    assert not result["strict_json_ok"] and not result["raw_text"]
    assert result["segments"][0]["text"] == "ok"


def test_single_chunk_long_audio_and_offline_stitching_check_completion(tmp_path):
    audio = tmp_path / "short.wav"
    wave = np.zeros(16000, dtype="float32")
    sf.write(audio, wave, 16000)
    failed = TranscriptionResult(finish_reason="length")
    with pytest.raises(IncompleteChunkError, match="Chunk 0 .*length"):
        LongAudioTranscriber(lambda _: failed).transcribe(audio)
    with pytest.raises(IncompleteChunkError, match="Chunk 3 .*length"):
        stitch_chunk_results(wave, 16000, [AudioChunkWindow(3, 0, 1, 0, 1)], [failed])
