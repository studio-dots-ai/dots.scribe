# SPDX-License-Identifier: Apache-2.0
"""dots.scribe TM2S plugin for vLLM (`dots_scribe_tm2s`).

Registered via the `vllm.general_plugins` entry point in `pyproject.toml`:

    [project.entry-points."vllm.general_plugins"]
    dots_scribe_tm2s = "dots_scribe.vllm_plugin:register"

Why a vLLM plugin instead of source patching:
  - Leaves the installed `vllm` package completely untouched on disk (works on
    read-only site-packages and container images).
  - Runs automatically across vLLM API server, EngineCore, and Worker processes
    via `vllm.plugins.load_general_plugins()`.
  - Uses a lightweight lazy import hook so non-dots.scribe models pay zero
    import or startup overhead and CUDA is never initialized prematurely.
  - All runtime hooks are gated behind `DOTS_AUDIO_TIME_MARKER_INTERVAL_S` and
    `DOTS_AUDIO_PAD_HOP`, so unrelated models in the same environment retain
    stock vLLM behavior.
"""

from __future__ import annotations

import importlib.abc
import importlib.metadata
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from functools import wraps
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

from dots_scribe.time_markers import (
    AUDIO_PAD_TOKEN,
    ENV_AUDIO_PAD_HOP,
    config_from_env,
    interleave_marker_token_ids,
    time_marker_layout,
)

PLUGIN_GROUP = "vllm.general_plugins"
PLUGIN_NAME = "dots_scribe_tm2s"
TARGET_MODULE = "vllm.model_executor.models.qwen3_omni_moe_thinker"

_LOGGER = logging.getLogger(__name__)
_WRAP_ATTR = "_dots_scribe_tm2s_wrapped"


def pad_hop_enabled() -> bool:
    """Return whether hop-length waveform zero-padding is enabled (default: True)."""
    raw = os.environ.get(ENV_AUDIO_PAD_HOP, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_vllm_plugins(existing: str | None) -> str:
    """Return a `VLLM_PLUGINS` value with `dots_scribe_tm2s` guaranteed enabled."""
    names = [part.strip() for part in (existing or "").split(",") if part.strip()]
    if PLUGIN_NAME not in names:
        names.append(PLUGIN_NAME)
    return ",".join(names)


def is_plugin_registered() -> bool:
    """Return True if the `dots_scribe_tm2s` vLLM entry point is installed."""
    try:
        eps = importlib.metadata.entry_points(group=PLUGIN_GROUP)
    except Exception:
        return False
    return any(ep.name == PLUGIN_NAME for ep in eps)


def _waveform_duration_s(audio: Any, default_sr: float) -> float:
    if isinstance(audio, tuple):
        waveform, actual_sr = audio
    else:
        waveform, actual_sr = audio, default_sr
    return len(waveform) / float(actual_sr)


def _fallback_duration_s(item: Mapping[str, Any], hop_length: int, sr: float) -> float:
    val = item["audio_feature_lengths"]
    val = getattr(val, "data", val)
    try:
        frames = float(val.item())
    except Exception:
        import torch

        frames = float(torch.as_tensor(val).reshape(-1)[0])
    return frames * float(hop_length) / float(sr)


def _extract_raw_audio_arrays(mm_items: Any) -> list[Any] | None:
    try:
        from vllm.multimodal.parse import AudioProcessorItems

        audio_items = mm_items.get_items("audio", AudioProcessorItems)
        return [audio_items.get(i) for i in range(audio_items.get_count())]
    except (ImportError, KeyError, TypeError, AttributeError):
        return None


def _find_contiguous_runs(token_ids: Sequence[int], target_id: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    idx = 0
    total = len(token_ids)
    while idx < total:
        if token_ids[idx] == target_id:
            end = idx
            while end < total and token_ids[end] == target_id:
                end += 1
            runs.append((idx, end - idx))
            idx = end
        else:
            idx += 1
    return runs


def insert_vllm_tm2s_markers(
    prompt_ids: Sequence[int],
    tokenizer: Any,
    audio_items: Sequence[Any],
    mm_placeholders: Mapping[str, Sequence[Any]] | None,
    *,
    audio_arrays: Sequence[Any] | None = None,
    sampling_rate: int = 16000,
    hop_length: int = 160,
    interval_s: float | None = None,
    marker_format: str | None = None,
) -> list[int]:
    """Interleave TM2S anchors into vLLM prompt IDs and update placeholder masks.

    Updates each audio `PlaceholderFeaturesInfo` in place with interleaved
    `tokens` and a boolean `is_embed` tensor (`True` strictly on `<|audio_pad|>`
    slots), and shifts `start_idx` for any subsequent multimodal placeholders.
    """
    env_interval, env_fmt = config_from_env()
    resolved_interval = env_interval if interval_s is None else float(interval_s)
    resolved_format = env_fmt if marker_format is None else str(marker_format)

    valid_items = [item for item in audio_items if item is not None]
    if resolved_interval <= 0 or not valid_items:
        return list(prompt_ids)
    if tokenizer is None:
        raise ValueError("TM2S enabled with audio, but tokenizer is missing")

    pad_id = tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
    if not isinstance(pad_id, int) or pad_id < 0:
        raise ValueError(f"TM2S enabled but {AUDIO_PAD_TOKEN} has no valid token id")

    runs = _find_contiguous_runs(prompt_ids, pad_id)
    if not runs:
        raise ValueError("TM2S enabled but no contiguous audio pad span was found")
    if len(runs) != len(valid_items):
        raise ValueError(
            f"TM2S audio item count mismatch: {len(runs)} spans vs {len(valid_items)} items"
        )

    audio_placeholders = list((mm_placeholders or {}).get("audio") or [])
    if len(audio_placeholders) != len(runs):
        raise ValueError(
            f"TM2S audio placeholder count mismatch: {len(audio_placeholders)} vs {len(runs)}"
        )

    import torch

    ids = list(prompt_ids)
    total_inserted = 0
    for idx in range(len(runs) - 1, -1, -1):
        start, n_pad = runs[idx]
        item = valid_items[idx]
        if audio_arrays is not None and idx < len(audio_arrays):
            duration_s = _waveform_duration_s(audio_arrays[idx], sampling_rate)
        else:
            duration_s = _fallback_duration_s(item, hop_length, sampling_rate)

        layout = time_marker_layout(n_pad, duration_s, resolved_interval, resolved_format)
        if not layout:
            raise ValueError("TM2S enabled but no marker layout was generated")

        placeholder = audio_placeholders[idx]
        if placeholder.start_idx != start or len(placeholder.tokens) != n_pad:
            raise ValueError("TM2S placeholder range does not match the audio pad span")

        interleaved = interleave_marker_token_ids(placeholder.tokens, layout, tokenizer)
        placeholder.tokens = interleaved
        placeholder.is_embed = torch.tensor(
            [tok == pad_id for tok in interleaved],
            dtype=torch.bool,
        )

        delta = len(interleaved) - n_pad
        ids[start : start + n_pad] = interleaved
        for placeholders in (mm_placeholders or {}).values():
            for other in placeholders:
                if other is not placeholder and other.start_idx > start:
                    other.start_idx += delta
        total_inserted += delta

        if os.environ.get("DOTS_TM2S_DEBUG"):
            print(
                f"[tm2s] layout duration={duration_s:.3f} pads={n_pad} "
                f"last={layout[-1]} inserted={delta} span={placeholder.length}",
                file=sys.stderr,
            )

    if os.environ.get("DOTS_TM2S_DEBUG"):
        print(
            f"[tm2s] insert runs={runs} inserted={total_inserted} "
            f"len_before={len(prompt_ids)} len_after={len(ids)}",
            file=sys.stderr,
        )
    return ids


def apply_vllm_hooks(module: Any) -> bool:
    """Attach idempotent TM2S runtime wrappers to `qwen3_omni_moe_thinker`.

    Returns True if hooks were newly installed, False if already active.
    """
    processor_cls = getattr(module, "Qwen3OmniMoeThinkerMultiModalProcessor", None)
    thinker_cls = getattr(module, "Qwen3OmniMoeThinkerForConditionalGeneration", None)
    if processor_cls is None or thinker_cls is None:
        raise TypeError(
            "Unsupported vLLM qwen3_omni_moe_thinker module: expected "
            "Qwen3OmniMoeThinkerMultiModalProcessor and "
            "Qwen3OmniMoeThinkerForConditionalGeneration."
        )

    required_processor_methods = (
        "_get_hf_mm_inputs",
        "_postprocess_hf_mm_data",
        "_maybe_apply_prompt_updates",
    )
    for name in required_processor_methods:
        if not callable(getattr(processor_cls, name, None)):
            raise TypeError(
                f"Unsupported vLLM processor API: missing {processor_cls.__name__}.{name}"
            )
    if not callable(getattr(thinker_cls, "get_mrope_input_positions", None)):
        raise TypeError(
            f"Unsupported vLLM thinker API: missing {thinker_cls.__name__}.get_mrope_input_positions"
        )

    if all(
        getattr(getattr(processor_cls, name), _WRAP_ATTR, False)
        for name in required_processor_methods
    ) and getattr(thinker_cls.get_mrope_input_positions, _WRAP_ATTR, False):
        return False

    orig_get_hf_mm_inputs = processor_cls._get_hf_mm_inputs
    orig_postprocess = processor_cls._postprocess_hf_mm_data
    orig_maybe_apply = processor_cls._maybe_apply_prompt_updates
    orig_get_mrope = thinker_cls.get_mrope_input_positions

    @wraps(orig_get_hf_mm_inputs)
    def _wrapped_get_hf_mm_inputs(
        self: Any,
        mm_items: Any,
        hf_kwargs: Mapping[str, object],
    ) -> Any:
        if pad_hop_enabled():
            return orig_get_hf_mm_inputs(self, mm_items, hf_kwargs)
        # Bypass hop padding. Isolate the batch container while retaining each
        # waveform and its optional sampling rate exactly as supplied.
        inputs = super(processor_cls, self)._get_hf_mm_inputs(mm_items, hf_kwargs)
        match inputs.hf_data:
            case {"audio": batch} if batch:
                inputs.hf_data["audio"] = list(batch)
        return inputs

    @wraps(orig_postprocess)
    def _wrapped_postprocess_hf_mm_data(
        self: Any,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: Any,
    ) -> Any:
        if pad_hop_enabled():
            return orig_postprocess(self, mm_data, hf_processor_mm_kwargs, processed_data)

        result = super(processor_cls, self)._postprocess_hf_mm_data(
            mm_data, hf_processor_mm_kwargs, processed_data
        )
        if "audio_feature_lengths" not in result or "feature_attention_mask" not in result:
            return result

        audios = mm_data.get("audio")
        if not audios:
            return result
        if not isinstance(audios, (list, tuple)):
            raise TypeError(
                f"Expected a sequence of audio items in mm_data, got {type(audios).__name__}"
            )

        import torch

        extractor = self.info.get_hf_processor(**hf_processor_mm_kwargs).feature_extractor
        hop_length = int(extractor.hop_length)
        truncate = bool(hf_processor_mm_kwargs.get("truncation", False))
        max_frames = int(extractor.n_samples // hop_length) if truncate else None

        frame_counts: list[int] = []
        for item in audios:
            waveform = item[0] if isinstance(item, tuple) else item
            frames = len(waveform) // hop_length
            if max_frames is not None:
                frames = min(frames, max_frames)
            frame_counts.append(frames)

        result["feature_attention_mask"] = [torch.ones(n) for n in frame_counts]
        result["audio_feature_lengths"] = torch.tensor(frame_counts)
        return result

    @wraps(orig_maybe_apply)
    def _wrapped_maybe_apply_prompt_updates(
        self: Any,
        mm_items: Any,
        mm_res: Any,
    ) -> tuple[list[int], Mapping[str, list[Any]]]:
        prompt_ids, mm_placeholders = orig_maybe_apply(self, mm_items, mm_res)
        interval_s, marker_format = config_from_env()
        if interval_s <= 0:
            return prompt_ids, mm_placeholders

        audio_kwargs = list((mm_res.kwargs or {}).get("audio") or [])
        if not any(item is not None for item in audio_kwargs):
            return prompt_ids, mm_placeholders

        raw_audio = _extract_raw_audio_arrays(mm_items)
        extractor = self.info.get_feature_extractor()
        updated_ids = insert_vllm_tm2s_markers(
            prompt_ids=prompt_ids,
            tokenizer=self.info.get_tokenizer(),
            audio_items=audio_kwargs,
            mm_placeholders=mm_placeholders,
            audio_arrays=raw_audio,
            sampling_rate=int(getattr(extractor, "sampling_rate", 16000)),
            hop_length=int(getattr(extractor, "hop_length", 160)),
            interval_s=interval_s,
            marker_format=marker_format,
        )
        return updated_ids, mm_placeholders

    @wraps(orig_get_mrope)
    def _wrapped_get_mrope_input_positions(
        self: Any,
        input_tokens: Sequence[int],
        mm_features: list[Any],
    ) -> tuple[Any, int]:
        interval_s, _fmt = config_from_env()
        if interval_s <= 0 or not mm_features:
            return orig_get_mrope(self, input_tokens, mm_features)

        features = list(self.iter_mm_features(mm_features))
        if not features:
            return orig_get_mrope(self, input_tokens, mm_features)

        modalities = {modality for _offset, modality, _data in features}
        if "audio" not in modalities:
            return orig_get_mrope(self, input_tokens, mm_features)
        if modalities != {"audio"}:
            raise NotImplementedError(
                "dots.scribe TM2S plugin supports audio-only multimodal inputs when "
                "DOTS_AUDIO_TIME_MARKER_INTERVAL_S > 0; unset it for image/video prompts."
            )

        tokens_list = input_tokens if isinstance(input_tokens, list) else list(input_tokens)
        seq_len = len(tokens_list)
        audio_end_id = getattr(self.config, "audio_end_token_id", None)
        prev_end = 0
        for offset, _modality, data in features:
            if offset < prev_end:
                raise ValueError(
                    f"Overlapping TM2S audio feature offset {offset} < {prev_end}"
                )
            audio_tokens = int(
                self._compute_audio_token_count(data["audio_feature_length"])
            )
            try:
                audio_end_pos = tokens_list.index(audio_end_id, offset + audio_tokens)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    "TM2S enabled but audio_end_token_id was not found after audio span"
                ) from exc
            if os.environ.get("DOTS_TM2S_DEBUG"):
                print(
                    f"[tm2s] mrope offset={offset} audio_tokens={audio_tokens} "
                    f"audio_total={audio_end_pos - offset} seq_len={seq_len}",
                    file=sys.stderr,
                )
            prev_end = audio_end_pos + 1

        import torch

        positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).repeat(3, 1)
        return positions, 0

    for wrapper in (
        _wrapped_get_hf_mm_inputs,
        _wrapped_postprocess_hf_mm_data,
        _wrapped_maybe_apply_prompt_updates,
        _wrapped_get_mrope_input_positions,
    ):
        setattr(wrapper, _WRAP_ATTR, True)

    processor_cls._get_hf_mm_inputs = _wrapped_get_hf_mm_inputs
    processor_cls._postprocess_hf_mm_data = _wrapped_postprocess_hf_mm_data
    processor_cls._maybe_apply_prompt_updates = _wrapped_maybe_apply_prompt_updates
    thinker_cls.get_mrope_input_positions = _wrapped_get_mrope_input_positions
    module._dots_scribe_tm2s_plugin_active = True
    _LOGGER.info("dots.scribe TM2S runtime hooks attached to %s", TARGET_MODULE)
    return True


class _PostImportHookLoader(importlib.abc.Loader):
    """Wraps a real module loader to attach TM2S hooks immediately after exec."""

    _dots_scribe_tm2s_loader = True

    def __init__(self, wrapped_loader: Any) -> None:
        self._wrapped_loader = wrapped_loader

    def create_module(self, spec: ModuleSpec) -> Any:
        create_fn = getattr(self._wrapped_loader, "create_module", None)
        if callable(create_fn):
            return create_fn(spec)
        return None

    def exec_module(self, module: ModuleType) -> None:
        self._wrapped_loader.exec_module(module)
        apply_vllm_hooks(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped_loader, name)


class _Qwen3OmniTM2SImportHook(importlib.abc.MetaPathFinder):
    """Lazily attaches TM2S hooks when vLLM imports `qwen3_omni_moe_thinker`."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: Any = None,
    ) -> ModuleSpec | None:
        if fullname != TARGET_MODULE:
            return None
        for finder in list(sys.meta_path):
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and not getattr(
                    spec.loader, "_dots_scribe_tm2s_loader", False
                ):
                    spec.loader = _PostImportHookLoader(spec.loader)
                return spec
        return None


def register() -> None:
    """Entry point for `vllm.general_plugins` (`dots_scribe_tm2s`).

    Safe to invoke multiple times and in every vLLM child process without
    eagerly importing model modules or initializing CUDA.
    """
    if not any(isinstance(finder, _Qwen3OmniTM2SImportHook) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Qwen3OmniTM2SImportHook())

    loaded = sys.modules.get(TARGET_MODULE)
    if loaded is not None:
        apply_vllm_hooks(loaded)
