#!/usr/bin/env python3
"""CPU parity check between dots.scribe TM2S layout, vLLM plugin, and HF mRoPE.

Runs on untouched stock vLLM without loading model weights or requiring a GPU.
Verifies:
  1. `vllm.plugins.load_general_plugins()` loads `dots_scribe_tm2s` and attaches
     the TM2S hooks onto stock `qwen3_omni_moe_thinker`.
  2. `insert_vllm_tm2s_markers` matches `insert_time_markers_into_ids` token-for-token.
  3. `placeholder.is_embed` boolean mask selects strictly the `N` `<|audio_pad|>` slots.
  4. Hooked vLLM `get_mrope_input_positions` matches HF `get_rope_index` elementwise.
  5. Sequences terminating immediately after `<|audio_end|>` have no off-by-one error.

Usage:
  python scripts/verify_tm2s_parity.py --model-name-or-path /path/to/dots.scribe
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration as HFThinker,
)

from dots_scribe.time_markers import insert_time_markers_into_ids
from dots_scribe.vllm_plugin import (
    PLUGIN_NAME,
    insert_vllm_tm2s_markers,
    is_plugin_registered,
    resolve_vllm_plugins,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run_parity_check(
    model_name_or_path: str,
    duration_s: float = 37.009,
    *,
    trust_remote_code: bool = False,
) -> None:
    _require(
        is_plugin_registered(),
        f"vLLM plugin '{PLUGIN_NAME}' is not registered. Install dots.scribe first (`pip install --no-deps -e .`).",
    )

    os.environ["VLLM_PLUGINS"] = resolve_vllm_plugins(os.environ.get("VLLM_PLUGINS"))
    os.environ["DOTS_AUDIO_TIME_MARKER_INTERVAL_S"] = "2.0"
    os.environ["DOTS_AUDIO_TIME_MARKER_FORMAT"] = "seconds"
    os.environ["DOTS_AUDIO_PAD_HOP"] = "0"

    from vllm.plugins import load_general_plugins

    load_general_plugins()

    import vllm.model_executor.models.qwen3_omni_moe_thinker as thinker_mod
    from vllm.multimodal.processing.processor import PlaceholderFeaturesInfo

    _require(
        getattr(thinker_mod, "_dots_scribe_tm2s_plugin_active", False) is True,
        "dots_scribe_tm2s plugin hooks were not attached on import of qwen3_omni_moe_thinker",
    )
    VLLMThinker = thinker_mod.Qwen3OmniMoeThinkerForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code
    )
    pad_id = tokenizer.convert_tokens_to_ids("<|audio_pad|>")
    start_id = tokenizer.convert_tokens_to_ids("<|audio_start|>")
    end_id = tokenizer.convert_tokens_to_ids("<|audio_end|>")
    text_id = tokenizer.convert_tokens_to_ids("1")

    sampling_rate = 16000
    waveform = np.zeros(int(round(duration_s * sampling_rate)), dtype=np.float32)
    n_mel_frames = len(waveform) // 160

    vllm_obj = object.__new__(VLLMThinker)
    vllm_obj.config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        position_id_per_seconds=2,
        audio_end_token_id=end_id,
    )
    n_audio_pads = int(vllm_obj._compute_audio_token_count(n_mel_frames))

    base_ids = [text_id] * 5 + [start_id] + [pad_id] * n_audio_pads + [end_id] + [text_id] * 4
    expected_ids, layout = insert_time_markers_into_ids(
        base_ids,
        duration_s=duration_s,
        tokenizer=tokenizer,
        interval_s=2.0,
        marker_format="seconds",
    )

    placeholder = PlaceholderFeaturesInfo("audio", 0, 6, base_ids[6 : 6 + n_audio_pads], None)
    placeholders = {"audio": [placeholder]}
    vllm_ids = insert_vllm_tm2s_markers(
        base_ids,
        tokenizer,
        [{"audio_feature_lengths": n_mel_frames}],
        placeholders,
        audio_arrays=[waveform],
        sampling_rate=sampling_rate,
    )

    _require(vllm_ids == expected_ids, "vLLM TM2S token sequence diverges from reference layout")
    _require(placeholder.tokens == expected_ids[6:-5], "placeholder.tokens mismatch")
    _require(
        placeholder.length == len(placeholder.tokens) == n_audio_pads + len(vllm_ids) - len(base_ids),
        "placeholder.length mismatch",
    )
    _require(vllm_ids[6] == tokenizer.encode("0", add_special_tokens=False)[0], "missing 0s marker")
    _require(vllm_ids[7] == pad_id, "pad_id not immediately after 0s marker")

    mask = placeholder.is_embed
    _require(
        mask is not None and mask.dtype == torch.bool and mask.shape == (placeholder.length,),
        "invalid placeholder.is_embed mask",
    )
    _require(mask.tolist() == [t == pad_id for t in placeholder.tokens], "is_embed values mismatch")
    _require(int(mask.sum()) == n_audio_pads, "is_embed True count != n_audio_pads")
    rng = placeholder.to_range()
    _require(rng.get_num_embeds() == n_audio_pads, "PlaceholderRange.get_num_embeds mismatch")
    _require(rng.get_embeds_indices_in_range(0, rng.length) == (0, n_audio_pads), "embed range mismatch")

    feature = SimpleNamespace(
        mm_position=placeholder.to_range(),
        modality="audio",
        data={
            "audio_feature_lengths": SimpleNamespace(
                data=torch.tensor(n_mel_frames, dtype=torch.long)
            )
        },
    )
    vllm_positions, delta = vllm_obj.get_mrope_input_positions(vllm_ids, [feature])
    _require(vllm_positions.shape == (3, len(vllm_ids)), "vLLM mRoPE shape mismatch")
    _require(delta == 0, f"expected mRoPE delta 0, got {delta}")

    hf_obj = object.__new__(HFThinker)
    cfg = AutoConfig.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code
    )
    hf_obj.config = getattr(cfg, "thinker_config", cfg)
    hf_obj.spatial_merge_size = 2
    hf_positions, _ = hf_obj.get_rope_index(
        torch.tensor([vllm_ids]),
        None,
        None,
        torch.ones((1, len(vllm_ids)), dtype=torch.bool),
        False,
        torch.tensor([n_mel_frames]),
        None,
    )
    hf_positions = hf_positions[:, 0, :]
    _require(
        torch.equal(vllm_positions, hf_positions),
        "vLLM mRoPE diverges from Hugging Face get_rope_index",
    )

    # Boundary check ending immediately after <|audio_end|>.
    boundary_ids = vllm_ids[:-4]
    feature.mm_position = placeholder.to_range()
    boundary_pos, boundary_delta = vllm_obj.get_mrope_input_positions(boundary_ids, [feature])
    _require(boundary_pos.shape == (3, len(boundary_ids)), "boundary mRoPE shape mismatch")
    _require(boundary_delta == 0, f"expected boundary mRoPE delta 0, got {boundary_delta}")

    print(
        f"PASS: TM2S plugin parity verified | plugin={PLUGIN_NAME} | markers={len(layout)} | "
        f"tokens {len(base_ids)} -> {len(vllm_ids)} | "
        f"audio_span={placeholder.length} (embeds={n_audio_pads}) | "
        f"mRoPE={tuple(vllm_positions.shape)} last={vllm_positions[:, -1].tolist()}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify stock vLLM + dots_scribe_tm2s plugin vs HF TM2S parity on CPU."
    )
    parser.add_argument(
        "--model-name-or-path",
        required=True,
        help="Path or HF repo id containing the dots.scribe tokenizer and config.",
    )
    parser.add_argument("--duration-s", type=float, default=37.009)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to loading custom tokenizer/config code from the model directory.",
    )
    args = parser.parse_args()
    run_parity_check(
        args.model_name_or_path,
        duration_s=args.duration_s,
        trust_remote_code=args.trust_remote_code,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
