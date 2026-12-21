"""Offline checks of speaker identity, boundary ownership and credential handling."""

import warnings

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from dots_scribe import (
    AudioChunkWindow,
    LongAudioConfig,
    LongAudioTranscriber,
    Segment,
    TranscriptionResult,
    stitch_chunk_results,
)

SR = 16000


class ConstantExtractor:
    """Simulate indistinguishable embeddings and record which samples were used."""

    def __init__(self):
        self.windows = []

    def extract_waveforms(self, waves, **kwargs):
        self.windows.extend(waves)
        return np.tile([1.0, 0.0], (len(waves), 1))


class Projection:
    phi = np.ones(2)

    def __call__(self, embeddings):
        return embeddings


def result(*turns):
    return TranscriptionResult(
        speaker_count=len({turn[0] for turn in turns}),
        segments=[
            Segment(speaker=f"speaker_{s}", start_s=a, end_s=b, text=t)
            for s, a, b, t in turns
        ],
    )


def stitch(left, right, *, overlap=0, extractor=None, **kwargs):
    windows = [
        AudioChunkWindow(0, 0, 60 + overlap / 2, 0, 60),
        AudioChunkWindow(1, 60 - overlap / 2, 120, 60, 120),
    ]
    return stitch_chunk_results(
        np.arange(120 * SR, dtype="float32"),
        SR,
        windows,
        [left, right],
        config=LongAudioConfig(chunk_duration_s=60, chunk_overlap_s=overlap, **kwargs),
        extractor=extractor or ConstantExtractor(),
        plda=Projection(),
    )


@pytest.mark.parametrize("params", [{}, {"num_speakers": 2}, {"min_speakers": 2}])
def test_complete_overlap_never_reaches_extractor(params):
    extractor = ConstantExtractor()
    with pytest.warns(UserWarning, match="Insufficient solo speech for 2"):
        out = stitch(
            result((0, 3, 6, "hello"), (1, 3, 6, "hello")),
            result(),
            extractor=extractor,
            **params,
        )
    assert out.speaker_count == 2
    assert len(out.segments) == 2
    assert not extractor.windows


def test_overlapping_speakers_warn_without_splitting_identical_clean_embeddings():
    pytest.importorskip("scipy")
    extractor = ConstantExtractor()
    with pytest.warns(UserWarning, match="Overlapping local speakers share"):
        out = stitch(
            result((0, 2, 5, "yes"), (1, 4, 6, "yes")), result(), extractor=extractor
        )
    assert out.speaker_count == 1
    assert len(out.segments) == 2
    assert len(extractor.windows) == 2
    for window in extractor.windows:
        assert not np.any((window >= 4 * SR) & (window < 5 * SR))


def test_too_little_solo_speech_stays_local():
    pytest.importorskip("scipy")
    extractor = ConstantExtractor()
    with pytest.warns(UserWarning, match="may inflate the count"):
        out = stitch(
            result((0, 2, 5, "yes"), (1, 4, 5.2, "no")), result(), extractor=extractor
        )
    assert out.speaker_count == 2
    assert len(extractor.windows) == 1
    assert extractor.windows[0].max() < 4 * SR


def test_touching_turns_can_still_merge():
    pytest.importorskip("scipy")
    with pytest.warns(UserWarning, match="experimental") as caught:
        out = stitch(result((0, 1, 2, "one"), (1, 2, 3, "two")), result())
    assert out.speaker_count == 1
    assert len(caught) == 1
    assert "Overlapping local speakers" not in str(caught[0].message)


def test_single_speaker_limit_does_not_trigger_a_forced_split():
    with pytest.warns(UserWarning, match="Overlapping local speakers share"):
        out = stitch(
            result((0, 1, 2, "yes"), (1, 1, 2, "no")), result(), max_speakers=1
        )
    assert out.speaker_count == 1
    assert len(out.segments) == 2


def test_conflicts_preserve_all_cluster_ids_and_warn_without_identifiers(capsys):
    from dots_scribe.stitching import assign_speakers

    a, b, c, d = [(0, f"private_{i}") for i in range(4)]
    preferred = {a: 0, b: 0, c: 1, d: 1}
    with pytest.warns(UserWarning, match="may affect speaker counts") as caught:
        mapping = assign_speakers(preferred, {a: {b}, b: {a}, c: {d}, d: {c}}, limit=2)
    assert mapping == {a: "global_0", b: "global_0", c: "global_1", d: "global_1"}
    assert len(caught) == 1
    assert "private_" not in str(caught[0].message)
    assert not capsys.readouterr().out


def test_single_chunk_bypasses_stitching_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = stitch_chunk_results(
            np.zeros(SR * 2, dtype="float32"),
            SR,
            [AudioChunkWindow(0, 0, 2, 0, 2)],
            [result((0, 0, 2, "one"))],
        )
    assert out.speaker_count == 1


def test_missing_evidence_does_not_force_an_arbitrary_match():
    with (
        pytest.warns(UserWarning, match="Insufficient solo speech"),
        pytest.raises(ValueError, match="speaker limit"),
    ):
        stitch(
            result((0, 1, 2, "a"), (1, 1, 2, "b"), (2, 1, 2, "c")),
            result(),
            max_speakers=2,
        )


def test_short_fallback_respects_cap():
    pytest.importorskip("scipy")
    with pytest.warns(UserWarning, match="Insufficient solo speech"):
        out = stitch(
            result((0, 1, 2, "OK")), result((0, 1, 1.08, "嗯")), max_speakers=1
        )
    assert out.speaker_count == 1
    assert [s.text for s in out.segments] == ["OK", "嗯"]


@pytest.mark.parametrize("shift", [0, 0.03, -0.03])
def test_boundary_jitter_retains_one_copy(shift):
    pytest.importorskip("scipy")
    phrase = "we should leave now"
    with pytest.warns(UserWarning, match="experimental"):
        out = stitch(
            result((0, 59 + shift, 61 + shift, phrase)),
            result((0, 1 - shift, 3 - shift, phrase)),
            overlap=4,
            num_speakers=1,
        )
    assert [s.text for s in out.segments] == [phrase]


def test_clip_end_to_chunk():
    pytest.importorskip("scipy")
    with pytest.warns(UserWarning, match="experimental"):
        out = stitch(result((0, 57, 61, "hello")), result())
    assert out.segments[0].end_s == 60


def test_token_redacted():
    dummy = "dummy_value_for_unit_test_only"
    cfg = LongAudioConfig(hf_token=dummy)
    assert dummy not in repr(cfg)
    assert "hf_token" not in cfg.model_dump()
    assert dummy not in cfg.model_dump_json()
    assert cfg.model_cache_key() is None
    with pytest.raises(ValidationError) as exc:
        LongAudioConfig(hf_token=dummy, num_speakers=5, max_speakers=3)
    assert dummy not in str(exc.value)
    assert dummy not in exc.value.json()
    assert dummy not in repr(exc.value.errors())


def test_missing_plda_fails_before_inference(tmp_path):
    calls = []
    recording = tmp_path / "meeting.wav"
    sf.write(recording, np.zeros(121 * SR, dtype="float32"), SR)
    cfg = LongAudioConfig(chunk_duration_s=60, plda_model=str(tmp_path))
    pipeline = LongAudioTranscriber(calls.append, cfg, extractor=ConstantExtractor())
    with pytest.raises(FileNotFoundError):
        pipeline.transcribe(recording)
    assert not calls


def test_failed_read_does_not_relax_weights_only(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from dots_scribe.speaker_embeddings import _load_wespeaker_state_dict

    modes = []

    def fail_read(*args, **kwargs):
        modes.append(kwargs.get("weights_only"))
        raise OSError("simulated read failure")

    monkeypatch.setattr(torch, "load", fail_read)
    with pytest.raises(OSError):
        _load_wespeaker_state_dict(tmp_path / "dummy.pt")
    assert modes == [True]


def test_stitching_preserves_simultaneous_matching_words_at_boundary():
    pytest.importorskip("scipy")
    left = result(
        (0, 55, 56, "a"),
        (1, 57, 58, "b"),
        (0, 59.03, 61.03, "yes"),
        (1, 59.03, 61.03, "yes"),
    )
    right = result(
        (0, 0.97, 2.97, "yes"), (1, 0.97, 2.97, "yes"), (0, 4, 5, "a"), (1, 6, 7, "b")
    )

    class DistinctVoices:
        def extract_waveforms(self, waves, **kwargs):
            assert len(waves) == 4
            return np.tile(np.eye(2), (2, 1))

    with pytest.warns(UserWarning, match="experimental"):
        out = stitch(
            left,
            right,
            overlap=4,
            num_speakers=2,
            extractor=DistinctVoices(),
            assignment_mode="centroid_cosine",
        )
    words = [s for s in out.segments if s.text == "yes"]
    assert len(words) == 2
    assert words[0].speaker != words[1].speaker


def test_backend_error_cleans_chunk_files(tmp_path):
    recording = tmp_path / "meeting.wav"
    sf.write(recording, np.zeros(121 * SR, dtype="float32"), SR)
    files = []

    def fail(path):
        files.append(path)
        assert path.exists()
        raise RuntimeError("backend failed")

    pipeline = LongAudioTranscriber(
        fail,
        LongAudioConfig(chunk_duration_s=60),
        extractor=ConstantExtractor(),
        plda=Projection(),
    )
    with pytest.raises(RuntimeError, match="backend failed"):
        pipeline.transcribe(recording)
    assert files and not files[0].parent.exists()
    assert recording.exists()


@pytest.mark.parametrize("shift", [0, 0.01, -0.01])
@pytest.mark.parametrize("voices", [1, 2])
def test_short_boundary_turns_keep_one_copy_per_voice(shift, voices):
    extractor = ConstantExtractor()
    left = result(*[(i, 59.8 + shift, 60.2 + shift, "yes") for i in range(voices)])
    right = result(*[(i + 2, 1.8 - shift, 2.2 - shift, "yes") for i in range(voices)])
    with pytest.warns(UserWarning, match="Insufficient solo speech"):
        out = stitch(left, right, overlap=4, extractor=extractor, max_speakers=2)
    assert not extractor.windows
    assert len(out.segments) == out.speaker_count == voices
    assert all(s.text == "yes" for s in out.segments)


def test_speaker_limit_counts_only_retained_turns():
    with pytest.warns(UserWarning, match="Insufficient solo speech"):
        out = stitch(
            result((0, 2, 2.2, "left"), (1, 60.5, 60.7, "context")),
            result((0, 5, 5.2, "right")),
            overlap=4,
            max_speakers=2,
        )
    assert out.speaker_count == 2
    assert [s.text for s in out.segments] == ["left", "right"]


def test_boundary_prefers_supported_voice_without_assigning_other_turns():
    pytest.importorskip("scipy")
    with pytest.warns(UserWarning, match="Insufficient solo speech"):
        out = stitch(
            result((0, 55, 57, "anchor"), (0, 59.81, 60.21, "yes")),
            result((1, 1.79, 2.19, "yes"), (1, 4, 4.06, "other")),
            overlap=4,
        )
    anchor, word, other = out.segments
    assert word.speaker == anchor.speaker != other.speaker
    assert word.start_s == pytest.approx(59.81)


def test_different_supported_voices_are_not_deduplicated():
    from dots_scribe.stitching import owned_turns

    windows = [AudioChunkWindow(0, 0, 62, 0, 60), AudioChunkWindow(1, 58, 120, 60, 120)]
    turns = owned_turns(
        windows,
        [result((0, 59.79, 60.19, "yes")), result((1, 1.81, 2.21, "yes"))],
        {(0, "speaker_0"): "global_0", (1, "speaker_1"): "global_1"},
        120,
        set(),
    )
    assert [s.speaker for s in turns] == ["global_0", "global_1"]
