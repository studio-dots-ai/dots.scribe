"""dots.scribe: End-to-end speaker-attributed ASR and diarization."""

from __future__ import annotations

from dots_scribe.audio import encode_audio_to_wav_data_uri, load_audio_mono_16k
from dots_scribe.client import DotsScribeClient
from dots_scribe.long_audio import (
    AudioChunkWindow,
    IncompleteChunkError,
    LongAudioConfig,
    LongAudioTranscriber,
    plan_audio_chunks,
    stitch_chunk_results,
)
from dots_scribe.prompts import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT, load_prompts
from dots_scribe.schema import Segment, TranscriptionResult, parse_scribe_json
from dots_scribe.time_markers import (
    insert_time_markers_into_ids,
    render_with_markers,
    time_marker_layout,
)
from dots_scribe.vllm_plugin import (
    PLUGIN_NAME as VLLM_PLUGIN_NAME,
)
from dots_scribe.vllm_plugin import (
    is_plugin_registered as is_vllm_plugin_registered,
)
from dots_scribe.vllm_plugin import (
    register as register_vllm_plugin,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AudioChunkWindow",
    "IncompleteChunkError",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_USER_PROMPT",
    "DotsScribeClient",
    "LongAudioConfig",
    "LongAudioTranscriber",
    "Segment",
    "TranscriptionResult",
    "VLLM_PLUGIN_NAME",
    "encode_audio_to_wav_data_uri",
    "insert_time_markers_into_ids",
    "is_vllm_plugin_registered",
    "load_audio_mono_16k",
    "load_prompts",
    "parse_scribe_json",
    "plan_audio_chunks",
    "register_vllm_plugin",
    "render_with_markers",
    "stitch_chunk_results",
    "time_marker_layout",
]
