"""Unit tests for hour-scale chunking, embedding extraction utilities, and stitching."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dots_scribe.cli import build_parser
from dots_scribe.cli import main as cli_main
from dots_scribe.long_audio import (
    AudioChunkWindow,
    LongAudioConfig,
    LongAudioTranscriber,
    plan_audio_chunks,
    stitch_chunk_results,
)
from dots_scribe.schema import Segment, TranscriptionResult
from dots_scribe.speaker_embeddings import (
    _load_wespeaker_state_dict,
    collect_speaker_audio_windows,
    extract_non_overlapping_intervals,
)


def test_extract_non_overlapping_intervals_removes_crosstalk() -> None:
    spans = {
        "speaker_0": [(0.0, 5.0), (8.0, 10.0)],
        "speaker_1": [(3.0, 7.0), (8.5, 9.5)],
    }
    solo = extract_non_overlapping_intervals(spans, min_span_s=0.05)
    assert solo["speaker_0"] == [(0.0, 3.0), (8.0, 8.5), (9.5, 10.0)]
    assert solo["speaker_1"] == [(5.0, 7.0)]


def test_collect_speaker_audio_windows_modes() -> None:
    sr = 16000
    wav = np.linspace(-0.5, 0.5, sr * 12, dtype=np.float32)

    # Fixed 3s windows with 1.5s stride over 10s of clean speech
    wins = collect_speaker_audio_windows(
        wav, sr, [(1.0, 11.0)], window_s=3.0, step_s=1.5, max_windows=32
    )
    assert len(wins) >= 5
    assert all(len(w) == sr * 3 for w in wins)

    # max_windows cap respected
    capped = collect_speaker_audio_windows(
        wav, sr, [(0.0, 12.0)], window_s=2.0, step_s=0.5, max_windows=4
    )
    assert len(capped) == 4

    # Single pooled mode (window_s=0)
    pooled = collect_speaker_audio_windows(wav, sr, [(1.0, 5.0)], window_s=0.0)
    assert len(pooled) == 1
    assert len(pooled[0]) == sr * 4


def test_weights_only_rejects_unrecognized_metadata(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    path = tmp_path / "unknown.pt"
    torch.save({"state_dict": {}, "metadata": Path("unused")}, path)
    with pytest.raises(pickle.UnpicklingError):
        _load_wespeaker_state_dict(path)


def test_plan_audio_chunks_short_bypass_and_pause_alignment() -> None:
    sr = 16000

    # Short recording <= chunk_duration_s + min_tail_chunk_s stays 1 chunk
    short_wav = np.ones(sr * 100, dtype=np.float32) * 0.1
    short_chunks = plan_audio_chunks(
        short_wav, sr, chunk_duration_s=120.0, min_tail_chunk_s=30.0
    )
    assert len(short_chunks) == 1
    assert short_chunks[0].start_s == 0.0
    assert short_chunks[0].end_s == pytest.approx(100.0, abs=0.01)

    # 250s recording with loud tone everywhere EXCEPT a clean silence gap at [124s, 127s]
    long_wav = np.ones(sr * 250, dtype=np.float32) * 0.25
    long_wav[sr * 124 : sr * 127] = 0.0
    chunks = plan_audio_chunks(
        long_wav,
        sr,
        chunk_duration_s=120.0,
        chunk_overlap_s=4.0,
        boundary_search_s=10.0,
        min_tail_chunk_s=30.0,
    )
    assert len(chunks) == 2
    # Split point should snap inside the [124s, 127s] silent gap
    assert 123.8 <= chunks[0].keep_end_s <= 127.2
    assert chunks[1].keep_start_s == chunks[0].keep_end_s
    # Overlap extends +/- 2.0s around the pause split
    assert chunks[0].end_s == pytest.approx(chunks[0].keep_end_s + 2.0, abs=0.02)
    assert chunks[1].start_s == pytest.approx(chunks[1].keep_start_s - 2.0, abs=0.02)


@pytest.mark.parametrize("duration", [600, 660, 1199, 1200, 1201, 1250, 1260, 2400, 7200])
@pytest.mark.parametrize("overlap", [0, 30, 60])
def test_default_server_limit_includes_tail_and_overlap(duration, overlap):
    sr = 100
    audio = np.zeros(sr * duration, dtype=np.float32)
    chunks = plan_audio_chunks(audio, sr, chunk_overlap_s=overlap)
    assert (len(chunks) == 1) == (duration <= 1200)
    assert chunks[0].start_s == chunks[0].keep_start_s == 0
    assert chunks[-1].end_s == chunks[-1].keep_end_s == duration
    for chunk in chunks:
        assert 0 < chunk.duration_s <= 1200
        assert chunk.start_s <= chunk.keep_start_s < chunk.keep_end_s <= chunk.end_s
    for left, right in zip(chunks, chunks[1:]):
        assert left.keep_end_s == right.keep_start_s
        assert left.end_s - right.start_s == pytest.approx(overlap)


def test_pause_after_server_limit_is_not_used():
    assert LongAudioConfig().chunk_duration_s == 1200
    sr = 100
    audio = np.ones(sr * 2000, dtype=np.float32)
    audio[1205 * sr : 1210 * sr] = 0
    assert all(c.duration_s <= 1200 for c in plan_audio_chunks(audio, sr))
    # A higher target explicitly opts in to a larger server budget.
    chunks = plan_audio_chunks(audio, sr, chunk_duration_s=1500)
    assert 1200 < chunks[0].duration_s <= 1500


@pytest.mark.parametrize("duration", [660, 1250])
def test_stock_vllm_chunk_target_respects_600_second_limit(duration):
    audio = np.zeros(100 * duration, dtype=np.float32)
    chunks = plan_audio_chunks(audio, 100, chunk_duration_s=600)
    assert all(c.duration_s <= 600 for c in chunks)


def test_plan_audio_chunks_multi_hour_coverage() -> None:
    # 2.5-hour (9000s) waveform at 100 Hz synthetic rate to verify full tiling quickly
    sr = 100
    wav = np.zeros(sr * 9000, dtype=np.float32)
    chunks = plan_audio_chunks(
        wav, sr, chunk_duration_s=600.0, chunk_overlap_s=0.0, boundary_search_s=15.0
    )
    assert len(chunks) == 15
    assert chunks[0].keep_start_s == 0.0
    assert chunks[-1].keep_end_s == pytest.approx(9000.0, abs=0.1)
    for left, right in zip(chunks, chunks[1:]):
        assert left.keep_end_s == right.keep_start_s


class _FakeToneExtractor:
    """Deterministic lightweight extractor mapping carrier frequency to 256-d x-vectors."""

    embedding_dim = 256

    def __init__(self) -> None:
        rng = np.random.default_rng(99)
        q, _ = np.linalg.qr(rng.standard_normal((256, 3)))
        self._protos = q.T * 3.0  # 3 orthogonal prototypes

    def extract_waveforms(
        self, waveforms, *, sample_rate=16000, batch_size=32
    ) -> np.ndarray:
        out = []
        for wav in waveforms:
            # Identify dominant tone frequency in {220, 440, 880} Hz
            spec = np.abs(np.fft.rfft(wav))
            freqs = np.fft.rfftfreq(len(wav), d=1.0 / sample_rate)
            peak_hz = float(freqs[int(np.argmax(spec))])
            idx = int(np.argmin([abs(peak_hz - f) for f in (220.0, 440.0, 880.0)]))
            out.append(self._protos[idx].astype(np.float32))
        return np.vstack(out)


def _make_tone(freq_hz: float, dur_s: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float32) / float(sr)
    return (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_stitch_chunk_results_aligns_permuted_speakers_and_deduplicates_overlap(
    tmp_path: Path,
) -> None:
    pytest.importorskip("scipy")
    from dots_scribe.vbx import PLDATransform

    # Build a synthetic PLDA transform matching 256->128 WeSpeaker scale
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.standard_normal((256, 128)))
    np.savez(
        tmp_path / "xvec_transform.npz",
        mean1=np.zeros(256),
        mean2=np.zeros(128),
        lda=q,
    )
    np.savez(
        tmp_path / "plda.npz",
        mu=np.zeros(128),
        tr=np.eye(128),
        psi=np.linspace(18.0, 1.0, 128),
    )
    plda = PLDATransform(
        tmp_path / "xvec_transform.npz", tmp_path / "plda.npz", lda_dimension=128
    )

    # Construct 30s audio with 3 speakers:
    # A (220 Hz): 0-4s, 14-18s, 26-30s
    # B (440 Hz): 5-9s, 19-23s
    # C (880 Hz): 10-13s, 23-25s (plus a duplicate segment near chunk boundary 15s)
    sr = 16000
    wav = np.zeros(sr * 30, dtype=np.float32)
    for st, et, hz in [
        (0.0, 4.0, 220.0),
        (5.0, 9.0, 440.0),
        (10.0, 13.0, 880.0),
        (14.0, 18.0, 220.0),
        (19.0, 23.0, 440.0),
        (23.0, 25.0, 880.0),
        (26.0, 30.0, 220.0),
    ]:
        i0, i1 = int(st * sr), int(et * sr)
        wav[i0:i1] = _make_tone(hz, et - st, sr)

    chunks = [
        AudioChunkWindow(
            index=0, start_s=0.0, end_s=17.0, keep_start_s=0.0, keep_end_s=15.0
        ),
        AudioChunkWindow(
            index=1, start_s=13.0, end_s=30.0, keep_start_s=15.0, keep_end_s=30.0
        ),
    ]

    # Chunk 0 uses speaker_0=A, speaker_1=B, speaker_2=C;
    # Chunk 1 permutes them: speaker_0=C, speaker_1=A, speaker_2=B!
    chunk0_res = TranscriptionResult(
        speaker_count=3,
        segments=[
            Segment(speaker="speaker_0", start_s=0.0, end_s=4.0, text="A1"),
            Segment(speaker="speaker_1", start_s=5.0, end_s=9.0, text="B1"),
            Segment(speaker="speaker_2", start_s=10.0, end_s=13.0, text="C1"),
            # Midpoint 15.5s lies past keep_end_s=15.0 -> should be dropped from chunk 0
            Segment(speaker="speaker_0", start_s=14.0, end_s=17.0, text="A2_dup"),
        ],
        strict_json_ok=True,
        elapsed_s=1.2,
        model="dots-scribe",
    )
    chunk1_res = TranscriptionResult(
        speaker_count=3,
        segments=[
            # Local 1.0..5.0 -> global 14.0..18.0 (midpoint 16.0 >= 15.0 -> kept!)
            Segment(speaker="speaker_1", start_s=1.0, end_s=5.0, text="A2"),
            Segment(speaker="speaker_2", start_s=6.0, end_s=10.0, text="B2"),
            Segment(speaker="speaker_0", start_s=10.0, end_s=12.0, text="C2"),
            Segment(speaker="speaker_1", start_s=13.0, end_s=17.0, text="A3"),
        ],
        strict_json_ok=True,
        elapsed_s=1.4,
        model="dots-scribe",
    )

    cfg = LongAudioConfig(
        chunk_duration_s=60.0,
        embedding_window_s=2.0,
        embedding_step_s=1.0,
    )
    with pytest.warns(UserWarning, match="experimental"):
        merged = stitch_chunk_results(
            wav,
            sr,
            chunks,
            [chunk0_res, chunk1_res],
            config=cfg,
            extractor=_FakeToneExtractor(),
            plda=plda,
        )

    assert merged.speaker_count == 3
    assert merged.strict_json_ok is True
    texts = [s.text for s in merged.segments]
    assert texts == ["A1", "B1", "C1", "A2", "B2", "C2", "A3"]
    # Speaker A appeared first -> speaker_0 across both chunks; B -> speaker_1; C -> speaker_2
    by_text = {s.text: s.speaker for s in merged.segments}
    assert by_text["A1"] == by_text["A2"] == by_text["A3"] == "speaker_0"
    assert by_text["B1"] == by_text["B2"] == "speaker_1"
    assert by_text["C1"] == by_text["C2"] == "speaker_2"


def test_long_audio_transcriber_short_bypass_skips_clustering_models(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "short.wav"
    sf.write(str(wav_path), np.zeros(16000 * 5, dtype=np.float32), 16000)

    calls: list[Path] = []

    def _fake_transcribe(path: Path, **kwargs) -> TranscriptionResult:
        calls.append(path)
        return TranscriptionResult(
            speaker_count=1,
            segments=[
                Segment(speaker="speaker_0", start_s=0.0, end_s=2.0, text="Hello")
            ],
            strict_json_ok=True,
        )

    transcriber = LongAudioTranscriber(
        _fake_transcribe,
        config=LongAudioConfig(chunk_duration_s=600.0),
    )
    res = transcriber.transcribe(wav_path)
    assert len(calls) == 1
    assert calls[0] == wav_path
    assert transcriber._extractor is None
    assert transcriber._plda is None
    assert res.speaker_count == 1


def test_cli_long_audio_flags_and_repeat_validation() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--audio",
            "meeting.wav",
            "--long-audio",
            "--chunk-duration-s",
            "600",
            "--chunk-workers",
            "4",
            "--ahc-threshold",
            "0.6",
            "--vbx-fa",
            "0.07",
            "--vbx-fb",
            "0.8",
            "--num-speakers",
            "4",
        ]
    )
    assert args.long_audio is True
    assert args.chunk_duration_s == 600.0
    assert args.chunk_workers == 4
    assert args.num_speakers == 4

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--audio", "meeting.wav", "--long-audio", "--repeat", "2"])
    assert exc_info.value.code == 2


def test_wespeaker_kaldi_fbank_and_resnet34_forward_cpu() -> None:
    torch = pytest.importorskip("torch")
    from dots_scribe.speaker_embeddings import (
        _build_wespeaker_resnet34_module,
        _kaldi_fbank_80,
    )

    wav = torch.randn(16000 * 2, dtype=torch.float32) * 0.1
    fbank = _kaldi_fbank_80(wav, sample_rate=16000)
    assert fbank.shape == (198, 80)
    assert torch.isfinite(fbank).all()
    assert fbank.mean(dim=0).abs().max().item() < 1e-5

    model = _build_wespeaker_resnet34_module().eval()
    with torch.inference_mode():
        emb = model(fbank.unsqueeze(0))
    assert emb.shape == (1, 256)
    assert torch.isfinite(emb).all()


def test_long_audio_transcriber_multi_chunk_parallel_execution(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    from dots_scribe.vbx import PLDATransform

    # Create synthetic PLDA matching 256->128 scale
    rng = np.random.default_rng(21)
    q, _ = np.linalg.qr(rng.standard_normal((256, 128)))
    np.savez(
        tmp_path / "xvec_transform.npz",
        mean1=np.zeros(256),
        mean2=np.zeros(128),
        lda=q,
    )
    np.savez(
        tmp_path / "plda.npz",
        mu=np.zeros(128),
        tr=np.eye(128),
        psi=np.linspace(18.0, 1.0, 128),
    )
    plda = PLDATransform(
        tmp_path / "xvec_transform.npz", tmp_path / "plda.npz", lda_dimension=128
    )

    # 130s recording split into 2 chunks (~65s each) with 2 alternating tones (220Hz / 880Hz)
    sr = 16000
    wav = np.zeros(sr * 130, dtype=np.float32)
    wav[sr * 2 : sr * 25] = _make_tone(220.0, 23.0, sr)
    wav[sr * 30 : sr * 55] = _make_tone(880.0, 25.0, sr)
    wav[sr * 70 : sr * 95] = _make_tone(880.0, 25.0, sr)
    wav[sr * 100 : sr * 125] = _make_tone(220.0, 25.0, sr)
    wav_path = tmp_path / "meeting.wav"
    sf.write(str(wav_path), wav, sr)

    def _fake_backend(chunk_path: Path, **kwargs) -> TranscriptionResult:
        # Chunk 0 uses speaker_0=220Hz, speaker_1=880Hz; chunk 1 swaps them
        if chunk_path.name == "chunk_0000.wav":
            return TranscriptionResult(
                speaker_count=2,
                segments=[
                    Segment(
                        speaker="speaker_0", start_s=2.0, end_s=25.0, text="A_part1"
                    ),
                    Segment(
                        speaker="speaker_1", start_s=30.0, end_s=55.0, text="B_part1"
                    ),
                ],
                strict_json_ok=True,
                model="mock-scribe",
            )
        return TranscriptionResult(
            speaker_count=2,
            segments=[
                Segment(speaker="speaker_0", start_s=5.0, end_s=30.0, text="B_part2"),
                Segment(speaker="speaker_1", start_s=35.0, end_s=60.0, text="A_part2"),
            ],
            strict_json_ok=True,
            model="mock-scribe",
        )

    cfg = LongAudioConfig(
        chunk_duration_s=65.0,
        boundary_search_s=5.0,
        min_tail_chunk_s=10.0,
        max_workers=2,
    )
    transcriber = LongAudioTranscriber(
        _fake_backend,
        config=cfg,
        extractor=_FakeToneExtractor(),
        plda=plda,
    )
    with pytest.warns(UserWarning, match="experimental"):
        res = transcriber.transcribe(wav_path)
    assert res.speaker_count == 2
    assert res.strict_json_ok is True
    assert res.duration_s == pytest.approx(130.0, abs=0.05)
    by_txt = {s.text: s.speaker for s in res.segments}
    assert by_txt["A_part1"] == by_txt["A_part2"] == "speaker_0"
    assert by_txt["B_part1"] == by_txt["B_part2"] == "speaker_1"
