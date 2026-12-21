"""Hour-scale multi-speaker transcription via chunking and AHC + PLDA-VBx stitching.

Splits long recordings (30 minutes to multiple hours) into pause-aligned chunks
within dots.scribe's high-accuracy single-pass window, transcribes and diarizes
each chunk with dots.scribe, extracts WeSpeaker ResNet34-LM x-vectors from
non-overlapping single-speaker speech, and aligns speaker identities globally
across all chunks via two-stage AHC + PLDA-VBx clustering.
"""

from __future__ import annotations

import os
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import soundfile as sf
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from dots_scribe.audio import (
    DEFAULT_AUDIO_DURATION_S,
    TARGET_SAMPLE_RATE,
    load_audio_mono_16k,
)
from dots_scribe.schema import Segment, TranscriptionResult
from dots_scribe.speaker_embeddings import (
    DEFAULT_WESPEAKER_REPO,
    WeSpeakerResNet34Extractor,
    collect_speaker_audio_windows,
    extract_non_overlapping_intervals,
)
from dots_scribe.stitching import (
    Speaker,
    assign_speakers,
    concurrent_speakers,
    owned_turns,
)
from dots_scribe.vbx import (
    DEFAULT_PLDA_REPO,
    DEFAULT_PLDA_SUBFOLDER,
    PLDATransform,
    ahc_plda_vbx_cluster,
)


class IncompleteChunkError(ValueError):
    """A chunk was truncated or contained no usable transcription."""


def _check_chunk(
    index: int, start: float, end: float, result: TranscriptionResult
) -> None:
    # Diagnostics can reach shared logs. Never interpolate backend text or paths.
    location = f"Chunk {index} ({start:.3f}–{end:.3f} s)"
    if result.finish_reason == "length":
        raise IncompleteChunkError(
            f"{location} truncated (length). Increase max_tokens or shorten chunks."
        )
    if result.finish_reason not in (None, "stop"):
        raise IncompleteChunkError(f"{location} did not finish normally.")
    if not result.strict_json_ok:
        if not result.segments:
            raise IncompleteChunkError(
                f"{location} has no usable segments in non-strict JSON."
            )
        warnings.warn(
            f"{location} returned non-strict JSON. Review the recovered segments.",
            UserWarning,
            stacklevel=3,
        )


class LongAudioConfig(BaseModel):
    """Configuration for hour-scale chunked inference and VBx speaker stitching."""

    model_config = ConfigDict(hide_input_in_errors=True)

    # Chunking parameters
    chunk_duration_s: float = Field(
        DEFAULT_AUDIO_DURATION_S,
        gt=30.0,
        le=1800.0,
        description="Target chunk duration in seconds.",
    )
    chunk_overlap_s: float = Field(
        0.0,
        ge=0.0,
        le=60.0,
        description="Optional symmetric overlap added around internal chunk boundaries (seconds).",
    )
    boundary_search_s: float = Field(
        15.0,
        ge=0.0,
        le=60.0,
        description="Half-width (seconds) searched around each split point for a low-energy pause.",
    )
    min_tail_chunk_s: float = Field(
        60.0,
        ge=0.0,
        le=300.0,
        description="Absorb trailing remainders shorter than this duration into the preceding chunk.",
    )
    max_workers: int = Field(
        1,
        ge=1,
        description="Number of chunks to transcribe concurrently (use >1 with vLLM server).",
    )

    # Speaker embedding extraction parameters
    embedding_model: str = Field(
        DEFAULT_WESPEAKER_REPO,
        description="WeSpeaker ResNet34-LM HF repo id or local checkpoint path.",
    )
    plda_model: str = Field(
        DEFAULT_PLDA_REPO,
        description="PLDA HF repo id or local directory containing xvec_transform.npz and plda.npz.",
    )
    plda_subfolder: str | None = Field(
        DEFAULT_PLDA_SUBFOLDER,
        description="Subfolder inside plda_model repo holding PLDA .npz files.",
    )
    embedding_device: str = Field(
        "auto",
        description="Device for WeSpeaker ResNet34-LM ('auto', 'cuda', or 'cpu').",
    )
    embedding_batch_size: int = Field(32, ge=1)
    embedding_window_s: float = Field(
        5.0,
        ge=0.0,
        description="Sub-window duration (s) for clean-speech x-vector extraction (0 = single pooled clip).",
    )
    embedding_step_s: float = Field(
        2.5,
        gt=0.0,
        description="Stride (s) between consecutive x-vector sub-windows.",
    )
    min_speech_s: float = Field(
        0.5,
        ge=0.0,
        description="Minimum solo speech (s) for a reliable embedding. Never use mixed speech.",
    )
    max_windows_per_speaker: int = Field(
        24,
        ge=1,
        description="Maximum sub-windows extracted per (chunk, local_speaker).",
    )

    # Two-stage AHC + PLDA-VBx clustering parameters (tuned on AMI, AliMeeting, AISHELL-4, Earnings21)
    ahc_threshold: float = Field(
        0.65,
        gt=0.0,
        le=2.0,
        description="Stage-1 AHC Euclidean distance threshold (centroid linkage on unit x-vectors).",
    )
    vbx_fa: float = Field(
        0.22,
        gt=0.0,
        description="Stage-2 VBx acoustic scaling factor Fa.",
    )
    vbx_fb: float = Field(
        0.8,
        gt=0.0,
        description="Stage-2 VBx speaker regularization factor Fb.",
    )
    vbx_max_iters: int = Field(
        20,
        ge=1,
        description="Maximum VBx variational inference iterations.",
    )
    vbx_init_smoothing: float = Field(
        7.0,
        description="Softmax temperature for converting AHC labels into initial VBx responsibilities.",
    )
    min_cluster_weight: float = Field(
        1e-7,
        ge=0.0,
        description="Minimum VBx speaker prior weight pi required to retain a cluster.",
    )
    constrained_assignment: bool = Field(
        False,
        description="Use per-chunk Hungarian 1-to-1 assignment onto global centroids (False allows merging within-chunk over-splits).",
    )
    assignment_mode: str = Field(
        "vbx_posterior",
        description="Cluster assignment score: 'vbx_posterior' (default) or 'centroid_cosine'.",
    )
    num_speakers: int | None = Field(default=None, ge=1)
    min_speakers: int | None = Field(default=None, ge=1)
    max_speakers: int | None = Field(default=None, ge=1)
    hf_token: SecretStr | None = Field(default=None, repr=False, exclude=True)
    cache_dir: str | None = Field(default=None)

    def model_cache_key(self) -> tuple[str | None, ...] | None:
        # Do not retain credentials in keys or reuse models across supplied tokens.
        if self.hf_token is not None or os.environ.get("HF_TOKEN"):
            return None
        return (
            self.embedding_model,
            self.plda_model,
            self.plda_subfolder,
            self.embedding_device,
            self.cache_dir,
        )

    def _hub_token(self) -> str | None:
        return self.hf_token.get_secret_value() if self.hf_token else None

    def check_count(self, segments: Sequence[Segment]) -> None:
        # Validate emitted IDs after fallback, clipping and boundary ownership.
        count = len({segment.speaker for segment in segments})
        if (
            (self.num_speakers is not None and count != self.num_speakers)
            or (self.min_speakers is not None and count < self.min_speakers)
            or (self.max_speakers is not None and count > self.max_speakers)
        ):
            raise ValueError(
                f"Emitted {count} speakers, incompatible with the requested speaker limit."
            )

    @model_validator(mode="after")
    def _validate_bounds(self) -> LongAudioConfig:
        if self.chunk_overlap_s * 2.0 >= self.chunk_duration_s:
            raise ValueError(
                "chunk_overlap_s must be strictly less than half of chunk_duration_s."
            )
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ValueError("min_speakers must be <= max_speakers.")
        if self.num_speakers is not None and (
            (self.min_speakers and self.num_speakers < self.min_speakers)
            or (self.max_speakers and self.num_speakers > self.max_speakers)
        ):
            raise ValueError("num_speakers must respect min_speakers and max_speakers.")
        if self.assignment_mode not in ("centroid_cosine", "vbx_posterior"):
            raise ValueError(
                f"Unsupported assignment_mode {self.assignment_mode!r}; "
                "use 'centroid_cosine' or 'vbx_posterior'."
            )
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _redact_errors(cls, data: Any, handler: Any) -> LongAudioConfig:
        # Pydantic's hide_input_in_errors only protects str(exc), not exc.json().
        try:
            return handler(data)
        except ValidationError as exc:
            raise ValidationError.from_exception_data(
                cls.__name__, exc.errors(include_input=False), hide_input=True
            ) from None


@dataclass(frozen=True)
class AudioChunkWindow:
    """Temporal bounds for one chunk inside a full-length recording."""

    index: int
    start_s: float
    end_s: float
    keep_start_s: float
    keep_end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


def _find_pause_split(
    waveform: np.ndarray,
    sample_rate: int,
    target_s: float,
    *,
    search_s: float,
    min_s: float,
    max_s: float,
) -> float:
    """Locate a low-energy pause near ``target_s`` to avoid splitting mid-word."""
    if search_s <= 0.0:
        return float(np.clip(target_s, min_s, max_s))

    lo_s = max(min_s, target_s - search_s)
    hi_s = min(max_s, target_s + search_s)
    if hi_s <= lo_s + 0.35:
        return float(np.clip(target_s, min_s, max_s))

    i0 = max(0, int(round(lo_s * sample_rate)))
    i1 = min(len(waveform), int(round(hi_s * sample_rate)))
    region = waveform[i0:i1]
    win = max(1, int(round(0.30 * sample_rate)))
    hop = max(1, int(round(0.10 * sample_rate)))
    if len(region) <= win:
        return float(np.clip(target_s, min_s, max_s))

    # Vectorized cumulative-sum sliding RMS energy
    sq = np.square(region.astype(np.float64))
    csum = np.empty(len(sq) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    starts = np.arange(0, len(sq) - win + 1, hop)
    rms = np.sqrt(np.maximum((csum[starts + win] - csum[starts]) / float(win), 0.0))
    centers_s = lo_s + (starts + 0.5 * win) / float(sample_rate)

    # A flat signal gives no reason to move a cut off the target.
    if np.ptp(rms) == 0:
        return float(np.clip(target_s, min_s, max_s))

    # Normalize energy and add a mild preference for splits close to target_s
    scale = float(np.percentile(rms, 90)) + 1e-8
    norm_rms = rms / scale
    dist_penalty = 0.08 * np.square((centers_s - target_s) / max(search_s, 1e-6))
    best_idx = int(np.argmin(norm_rms + dist_penalty))
    return float(round(centers_s[best_idx], 3))


def plan_audio_chunks(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    chunk_duration_s: float = DEFAULT_AUDIO_DURATION_S,
    chunk_overlap_s: float = 0.0,
    boundary_search_s: float = 15.0,
    min_tail_chunk_s: float = 60.0,
) -> list[AudioChunkWindow]:
    """Partition an audio waveform into pause-aligned chunks with ownership bounds."""
    duration_s = float(len(waveform)) / float(sample_rate) if sample_rate > 0 else 0.0
    if duration_s <= 0.0:
        return []
    # Shorter targets may absorb tails up to stock vLLM's 600 s limit.
    # For longer targets, count both overlap and tails against the target.
    request_limit_s = max(600.0, chunk_duration_s)
    half_ov = 0.5 * float(chunk_overlap_s)
    boundaries: list[float] = [0.0]
    cursor_s = 0.0
    while True:
        left_context = half_ov if cursor_s > 0 else 0.0
        available_s = request_limit_s - left_context
        if duration_s - cursor_s <= min(
            chunk_duration_s + min_tail_chunk_s, available_s
        ):
            break

        # Internal chunks also need room for the right half of the overlap.
        latest_s = min(
            cursor_s + available_s - half_ov,
            duration_s - max(30.0, min_tail_chunk_s * 0.5),
        )
        target_s = min(cursor_s + chunk_duration_s, latest_s)
        split_s = _find_pause_split(
            waveform,
            sample_rate,
            target_s,
            search_s=boundary_search_s,
            min_s=cursor_s + max(30.0, chunk_duration_s * 0.5),
            max_s=latest_s,
        )
        boundaries.append(split_s)
        cursor_s = split_s
    boundaries.append(round(duration_s, 3))

    chunks: list[AudioChunkWindow] = []
    num_chunks = len(boundaries) - 1
    for idx in range(num_chunks):
        keep_start = boundaries[idx]
        keep_end = boundaries[idx + 1]
        start_s = 0.0 if idx == 0 else max(0.0, round(keep_start - half_ov, 3))
        end_s = (
            round(duration_s, 3)
            if idx == num_chunks - 1
            else min(round(duration_s, 3), round(keep_end + half_ov, 3))
        )
        chunks.append(
            AudioChunkWindow(
                index=idx,
                start_s=start_s,
                end_s=end_s,
                keep_start_s=keep_start,
                keep_end_s=keep_end,
            )
        )
    return chunks


def _canonicalize_speakers(segments: list[Segment]) -> list[Segment]:
    """Renumber speakers chronologically as ``speaker_0, speaker_1, ...``."""
    ordered = sorted(segments, key=lambda s: (s.start_s, s.end_s))
    remap: dict[str, str] = {}
    out: list[Segment] = []
    for seg in ordered:
        if seg.speaker not in remap:
            remap[seg.speaker] = f"speaker_{len(remap)}"
        out.append(
            Segment(
                speaker=remap[seg.speaker],
                start_s=round(float(seg.start_s), 2),
                end_s=round(float(seg.end_s), 2),
                text=seg.text,
            )
        )
    return out


def stitch_chunk_results(
    waveform: np.ndarray,
    sample_rate: int,
    chunks: Sequence[AudioChunkWindow],
    chunk_results: Sequence[TranscriptionResult],
    *,
    config: LongAudioConfig | None = None,
    extractor: WeSpeakerResNet34Extractor | None = None,
    plda: PLDATransform | None = None,
) -> TranscriptionResult:
    """Align local speaker IDs across chunk results via WeSpeaker + AHC + PLDA-VBx.

    This pure stitching entrypoint can also be called directly on precomputed
    chunk-level :class:`TranscriptionResult` objects from offline/batch jobs.
    """
    if len(chunks) != len(chunk_results):
        raise ValueError(
            f"chunks length ({len(chunks)}) must match chunk_results length ({len(chunk_results)})."
        )

    cfg = config or LongAudioConfig()
    total_duration_s = (
        round(float(len(waveform)) / float(sample_rate), 3) if sample_rate > 0 else 0.0
    )
    total_elapsed = sum(r.elapsed_s for r in chunk_results if r.elapsed_s is not None)
    elapsed_out = (
        round(total_elapsed, 3)
        if any(r.elapsed_s is not None for r in chunk_results)
        else None
    )
    for chunk, result in zip(chunks, chunk_results):
        _check_chunk(chunk.index, chunk.start_s, chunk.end_s, result)
    strict_ok = all(r.strict_json_ok for r in chunk_results)
    finish_out = next((r.finish_reason for r in chunk_results if r.finish_reason), None)
    model_name = next((r.model for r in chunk_results if r.model), None)

    if not chunks:
        cfg.check_count([])
        return TranscriptionResult(
            speaker_count=0,
            segments=[],
            strict_json_ok=strict_ok,
            raw_text="",
            duration_s=total_duration_s,
            elapsed_s=elapsed_out,
            finish_reason=finish_out,
            model=model_name,
        )

    # Single-chunk fast path: no clustering needed
    if len(chunks) == 1:
        shifted = [
            Segment(
                speaker=seg.speaker,
                start_s=max(0.0, round(seg.start_s + chunks[0].start_s, 2)),
                end_s=min(
                    chunks[0].end_s,
                    total_duration_s,
                    round(seg.end_s + chunks[0].start_s, 2),
                )
                if total_duration_s > 0
                else round(seg.end_s + chunks[0].start_s, 2),
                text=seg.text,
            )
            for seg in chunk_results[0].segments
            if seg.end_s > seg.start_s
        ]
        canonical = _canonicalize_speakers([s for s in shifted if s.end_s > s.start_s])
        cfg.check_count(canonical)
        return TranscriptionResult(
            speaker_count=len({s.speaker for s in canonical}),
            segments=canonical,
            strict_json_ok=strict_ok,
            raw_text=chunk_results[0].raw_text,
            duration_s=total_duration_s,
            elapsed_s=elapsed_out,
            finish_reason=finish_out,
            model=model_name,
        )

    # Collect clean non-overlapping speech sub-windows per (chunk_idx, local_speaker)
    entity_keys: list[tuple[int, str]] = []
    entity_chunk_ids: list[int] = []
    all_windows: list[np.ndarray] = []
    window_entity_ids: list[int] = []
    conflicts: dict[Speaker, set[Speaker]] = {}

    for chunk, res in zip(chunks, chunk_results):
        c_start_sample = max(0, int(round(chunk.start_s * sample_rate)))
        c_end_sample = min(len(waveform), int(round(chunk.end_s * sample_rate)))
        chunk_wav = waveform[c_start_sample:c_end_sample]
        chunk_dur = float(len(chunk_wav)) / float(sample_rate)

        speaker_spans: dict[str, list[tuple[float, float]]] = {}
        for seg in res.segments:
            st = max(0.0, min(chunk_dur, float(seg.start_s)))
            et = max(st, min(chunk_dur, float(seg.end_s)))
            if et > st:
                speaker_spans.setdefault(seg.speaker, []).append((st, et))

        if not speaker_spans:
            continue

        conflicts.update(concurrent_speakers(chunk.index, speaker_spans))
        solo_spans = extract_non_overlapping_intervals(speaker_spans)
        for local_spk in sorted(speaker_spans.keys()):
            pure = solo_spans.get(local_spk, [])
            pure_dur = sum(et - st for st, et in pure)
            if pure_dur < cfg.min_speech_s:
                continue

            windows = collect_speaker_audio_windows(
                chunk_wav,
                sample_rate,
                pure,
                window_s=cfg.embedding_window_s,
                step_s=cfg.embedding_step_s,
                max_windows=cfg.max_windows_per_speaker,
            )
            if not windows:
                continue

            eid = len(entity_keys)
            entity_keys.append((chunk.index, local_spk))
            entity_chunk_ids.append(chunk.index)
            for w in windows:
                all_windows.append(w)
                window_entity_ids.append(eid)

    # Extract WeSpeaker ResNet34-LM x-vectors and run two-stage AHC + PLDA-VBx
    preferred: dict[Speaker, int] = {}
    if all_windows:
        emb_extractor = extractor or WeSpeakerResNet34Extractor(
            cfg.embedding_model,
            device=cfg.embedding_device,
            hf_token=cfg._hub_token(),
            cache_dir=cfg.cache_dir,
        )
        plda_tf = plda or PLDATransform.from_pretrained(
            cfg.plda_model,
            subfolder=cfg.plda_subfolder,
            hf_token=cfg._hub_token(),
            cache_dir=cfg.cache_dir,
        )
        raw_embeddings = emb_extractor.extract_waveforms(
            all_windows,
            sample_rate=sample_rate,
            batch_size=cfg.embedding_batch_size,
        )
        cluster_res = ahc_plda_vbx_cluster(
            raw_embeddings,
            plda_tf,
            entity_ids=window_entity_ids,
            entity_chunk_ids=entity_chunk_ids,
            ahc_threshold=cfg.ahc_threshold,
            fa=cfg.vbx_fa,
            fb=cfg.vbx_fb,
            max_iters=cfg.vbx_max_iters,
            init_smoothing=cfg.vbx_init_smoothing,
            min_cluster_weight=cfg.min_cluster_weight,
            num_speakers=cfg.num_speakers,
            min_speakers=cfg.min_speakers,
            max_speakers=cfg.max_speakers,
            constrained_assignment=cfg.constrained_assignment,
            assignment_mode=cfg.assignment_mode,
        )
        for eid, key in enumerate(entity_keys):
            preferred[key] = int(cluster_res.entity_labels[eid])

    mapping = assign_speakers(
        preferred, conflicts, cfg.num_speakers or cfg.max_speakers
    )
    unmatched = {label for key, label in mapping.items() if key not in preferred}
    stitched = owned_turns(chunks, chunk_results, mapping, total_duration_s, unmatched)
    canonical = _canonicalize_speakers(stitched)
    cfg.check_count(canonical)
    return TranscriptionResult(
        speaker_count=len({s.speaker for s in canonical}),
        segments=canonical,
        strict_json_ok=strict_ok,
        raw_text="",
        duration_s=total_duration_s,
        elapsed_s=elapsed_out,
        finish_reason=finish_out,
        model=model_name,
    )


class LongAudioTranscriber:
    """End-to-end hour-scale transcriber wrapping any dots.scribe backend."""

    def __init__(
        self,
        transcribe_fn: Callable[..., TranscriptionResult],
        config: LongAudioConfig | None = None,
        *,
        extractor: WeSpeakerResNet34Extractor | None = None,
        plda: PLDATransform | None = None,
    ) -> None:
        self._transcribe_fn = transcribe_fn
        self.config = config or LongAudioConfig()
        self._extractor = extractor
        self._plda = plda

    def _ensure_clustering_models(
        self,
    ) -> tuple[WeSpeakerResNet34Extractor, PLDATransform]:
        if self._plda is None:
            self._plda = PLDATransform.from_pretrained(
                self.config.plda_model,
                subfolder=self.config.plda_subfolder,
                hf_token=self.config._hub_token(),
                cache_dir=self.config.cache_dir,
            )
        if self._extractor is None:
            self._extractor = WeSpeakerResNet34Extractor(
                self.config.embedding_model,
                device=self.config.embedding_device,
                hf_token=self.config._hub_token(),
                cache_dir=self.config.cache_dir,
            )
        return self._extractor, self._plda

    def transcribe(
        self,
        audio_path: str | Path,
        **transcribe_kwargs: Any,
    ) -> TranscriptionResult:
        """Transcribe an arbitrary-length audio file with global speaker tracking."""
        t0 = time.monotonic()
        wav, sr, duration_s = load_audio_mono_16k(
            audio_path, target_sr=TARGET_SAMPLE_RATE
        )
        chunks = plan_audio_chunks(
            wav,
            sr,
            chunk_duration_s=self.config.chunk_duration_s,
            chunk_overlap_s=self.config.chunk_overlap_s,
            boundary_search_s=self.config.boundary_search_s,
            min_tail_chunk_s=self.config.min_tail_chunk_s,
        )

        # Short recordings bypass chunking and clustering completely
        if len(chunks) <= 1:
            short_result = self._transcribe_fn(Path(audio_path), **transcribe_kwargs)
            _check_chunk(0, 0.0, duration_s, short_result)
            self.config.check_count(short_result.segments)
            return short_result

        # Check gated files and optional dependencies before any ASR request.
        extractor, plda = self._ensure_clustering_models()
        with tempfile.TemporaryDirectory(prefix="dots_scribe_chunks_") as tmp_dir:
            chunk_paths: list[Path] = []
            for chunk in chunks:
                i0 = max(0, int(round(chunk.start_s * sr)))
                i1 = min(len(wav), int(round(chunk.end_s * sr)))
                c_path = Path(tmp_dir) / f"chunk_{chunk.index:04d}.wav"
                sf.write(str(c_path), wav[i0:i1], sr, format="WAV", subtype="PCM_16")
                chunk_paths.append(c_path)

            if self.config.max_workers > 1:
                with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                    chunk_results = list(
                        pool.map(
                            lambda p: self._transcribe_fn(p, **transcribe_kwargs),
                            chunk_paths,
                        )
                    )
            else:
                chunk_results = [
                    self._transcribe_fn(p, **transcribe_kwargs) for p in chunk_paths
                ]

        result = stitch_chunk_results(
            wav,
            sr,
            chunks,
            chunk_results,
            config=self.config,
            extractor=extractor,
            plda=plda,
        )
        result.elapsed_s = round(time.monotonic() - t0, 3)
        result.duration_s = round(duration_s, 3)
        return result
