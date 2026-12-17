"""Unit tests for dots_scribe.schema, prompts, and client security guards."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from dots_scribe.client import DotsScribeClient, _SafeRedirectHandler
from dots_scribe.prompts import load_prompts
from dots_scribe.schema import Segment, TranscriptionResult, parse_scribe_json


def test_parse_strict_json_valid() -> None:
    payload = {
        "speaker_count": 2,
        "segments": [
            {"speaker": "speaker_0", "start_s": 0.12, "end_s": 2.55, "text": "Hi there."},
            {"speaker": "speaker_1", "start_s": 2.40, "end_s": 5.10, "text": "Hello back!"},
        ],
    }
    res = parse_scribe_json(json.dumps(payload), duration_s=6.0, elapsed_s=0.4)
    assert res.strict_json_ok is True
    assert res.speaker_count == 2
    assert len(res.segments) == 2
    assert res.segments[0].speaker == "speaker_0"
    assert res.segments[1].speaker == "speaker_1"
    assert res.to_compact_dict()["speaker_count"] == 2


def test_parse_unsorted_segments_reorders_and_marks_non_strict() -> None:
    payload = {
        "speaker_count": 2,
        "segments": [
            {"speaker": "speaker_1", "start_s": 2.40, "end_s": 5.10, "text": "Second."},
            {"speaker": "speaker_0", "start_s": 0.12, "end_s": 2.55, "text": "First."},
        ],
    }
    res = parse_scribe_json(json.dumps(payload))
    assert res.strict_json_ok is False
    assert res.segments[0].speaker == "speaker_0"
    assert res.segments[1].speaker == "speaker_1"


def test_parse_fenced_json_marks_non_strict() -> None:
    raw = '```json\n{"speaker_count": 1, "segments": [{"speaker": "speaker_0", "start_s": 0.0, "end_s": 1.5, "text": "Testing."}]}\n```'
    res = parse_scribe_json(raw)
    assert res.strict_json_ok is False
    assert res.speaker_count == 1
    assert len(res.segments) == 1
    assert res.segments[0].text == "Testing."


def test_parse_malformed_fields_never_crash_or_claim_strict() -> None:
    # Null text, aliased string timestamps, negative start, extra keys, and unparseable floats.
    raw = json.dumps(
        {
            "speaker_count": 1,
            "extra": 1,
            "segments": [
                {"start": "-1", "end": "1", "text": None, "extra": 1},
                {"speaker": "speaker_0", "start_s": "?", "end_s": 2.0, "text": "bad"},
                {"speaker": "speaker_0", "start_s": 0.0, "end_s": float("inf"), "text": "inf"},
            ],
        }
    )
    res = parse_scribe_json(raw)
    assert res.strict_json_ok is False
    assert res.segments == []


def test_parse_speaker_count_mismatch_recomputes_count() -> None:
    raw = json.dumps(
        {
            "speaker_count": 5,
            "segments": [
                {"speaker": "speaker_0", "start_s": 0.0, "end_s": 1.0, "text": "One."},
                {"speaker": "speaker_1", "start_s": 1.0, "end_s": 2.0, "text": "Two."},
            ],
        }
    )
    res = parse_scribe_json(raw)
    assert res.strict_json_ok is False
    assert res.speaker_count == 2


def test_parse_invalid_json_returns_empty_result() -> None:
    res = parse_scribe_json("not json at all")
    assert res.strict_json_ok is False
    assert res.speaker_count == 0
    assert res.segments == []


def test_exporters_rttm_srt_vtt_text_and_sanitization() -> None:
    res = TranscriptionResult(
        speaker_count=2,
        segments=[
            Segment(speaker="speaker_0", start_s=0.5, end_s=2.25, text="First\nline."),
            Segment(speaker="speaker_1", start_s=2.0, end_s=4.0, text="Overlapping line."),
        ],
    )
    rttm = res.to_rttm(file_id="demo clip")
    assert "SPEAKER demo_clip 1 0.500 1.750 <NA> <NA> speaker_0 <NA> <NA>" in rttm
    assert "SPEAKER demo_clip 1 2.000 2.000 <NA> <NA> speaker_1 <NA> <NA>" in rttm

    srt = res.to_srt()
    assert "00:00:00,500 --> 00:00:02,250" in srt
    assert "[speaker_0] First line." in srt

    vtt = res.to_vtt()
    assert vtt.startswith("WEBVTT\n")
    assert "00:00:02.000 --> 00:00:04.000" in vtt
    assert "<v speaker_1>Overlapping line." in vtt

    txt = res.to_text()
    assert "[0000.50 - 0002.25] speaker_0: First line." in txt


def test_default_prompts_match_training_text() -> None:
    # Pin the UTF-8 text consumed at inference after trailing newlines are removed.
    # Comparing the two resource directories alone misses edits made to both.
    system, user = load_prompts()
    assert hashlib.sha256(system.encode()).hexdigest() == (
        "bc8509f2cc8882e7ce947000dd1fc7e3fbb467165acc2813d8b7d1f687a9bbe9"
    )
    assert hashlib.sha256(user.encode()).hexdigest() == (
        "ac8c3089c681442e9573ed9710aff9fe4f3126f92088be198286ad0a6ded6288"
    )
    client = DotsScribeClient()
    assert (client.system_prompt, client.user_prompt) == (system, user)


def test_prompts_str_never_reads_filesystem_and_packaged_prompts_in_sync(tmp_path: Path) -> None:
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    # Passing a str matching a file path must stay literal text.
    sys_p, usr_p = load_prompts(str(secret_file), secret_file)
    assert sys_p == str(secret_file)
    assert usr_p == "TOP_SECRET"

    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "prompts/system_prompt.txt").read_bytes() == (
        repo_root / "src/dots_scribe/prompts/system_prompt.txt"
    ).read_bytes()
    assert (repo_root / "prompts/user_prompt.txt").read_bytes() == (
        repo_root / "src/dots_scribe/prompts/user_prompt.txt"
    ).read_bytes()


def test_safe_redirect_blocks_cross_origin_bearer_forwarding() -> None:
    handler = _SafeRedirectHandler(has_auth=True)
    req = urllib.request.Request("http://origin-a.invalid:8000/v1/chat/completions", method="POST")
    req.add_unredirected_header("Authorization", "Bearer SECRET")
    with pytest.raises(urllib.error.HTTPError):
        handler.redirect_request(
            req, None, 302, "Found", {}, "http://origin-b.invalid:8000/v1/chat/completions"
        )


def test_client_blocks_plaintext_http_credentials_on_non_loopback() -> None:
    from dots_scribe.client import DotsScribeClient

    with pytest.raises(ValueError, match="plaintext HTTP"):
        DotsScribeClient(base_url="http://remote.invalid:8000", api_key="secret")

    # Loopback HTTP, HTTPS, and explicit opt-in all work.
    assert DotsScribeClient(base_url="http://127.0.0.1:8000", api_key="secret").api_key == "secret"
    assert DotsScribeClient(base_url="https://remote.invalid", api_key="secret").api_key == "secret"
    assert (
        DotsScribeClient(
            base_url="http://remote.invalid:8000",
            api_key="secret",
            allow_insecure_http=True,
        ).allow_insecure_http
        is True
    )
