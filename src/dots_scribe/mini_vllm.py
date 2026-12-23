"""Single-clip offline vLLM inference for dots.scribe-mini on CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from vllm import LLM, SamplingParams
from vllm.model_executor.models.qwen3_asr import Qwen3ASRMultiModalProcessor
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails
from vllm.sampling_params import StructuredOutputsParams
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

from .audio import load_audio_mono_16k
from .mini import (
    MODEL_ID,
    STOP_IDS,
    audio_span,
    chat_prompt,
    checked_result,
    vllm_budgets,
)
from .mini_decoding import _SCHEMA, TextGuard
from .time_markers import AUDIO_PAD_TOKEN


class MiniAntiRep(LogitsProcessor):
    """One greedy sequence, with a fresh text guard on each admission."""

    def __init__(self, vllm_config, req_states):
        self.tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

    def add_request(self, req_idx, sampling_params):
        self.guard = TextGuard(self.tokenizer)
        return True

    def apply(self, logits, ctx):
        if logits.shape[0] != 1:
            raise RuntimeError("MiniAntiRep requires single-sequence greedy decoding")
        return self.guard(ctx.input_ids.reshape(1, -1), logits)


def _mini_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
    """Only audio slots receive embeddings. TM2S anchors stay text tokens."""
    tokenizer = self.info.get_tokenizer()
    pad = tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
    frames = out_mm_kwargs.get_data()["audio_feature_lengths"]

    def expand(index):
        span, slots = audio_span(int(frames[index]))
        ids = tokenizer.encode(span, add_special_tokens=False)
        if ids.count(pad) != slots:
            raise ValueError("Mismatched Mini tokenizer")
        return PromptUpdateDetails.select_token_id(ids, pad)

    return [PromptReplacement(modality="audio", target=[pad], replacement=expand)]


def transcribe_vllm(
    audio: Path, model: str = MODEL_ID, max_new_tokens: int | None = None
):
    wave, rate, duration = load_audio_mono_16k(audio)
    options, max_new_tokens = vllm_budgets(duration, max_new_tokens)
    # Pass token IDs to avoid a second text expansion by the HF processor.
    # Scope the Qwen3-ASR extension to this standalone offline process.
    with patch.object(
        Qwen3ASRMultiModalProcessor, "_get_prompt_updates", _mini_updates
    ):
        engine = LLM(
            model=model,
            dtype="bfloat16",
            max_model_len=81920,
            max_num_seqs=1,
            gpu_memory_utilization=0.45,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            limit_mm_per_prompt={"audio": 1},
            structured_outputs_config={"backend": "xgrammar"},
            logits_processors=[MiniAntiRep],
            enforce_eager=True,
            **options,
        )
        tokenizer = engine.get_tokenizer()
        ids = tokenizer.encode(chat_prompt(AUDIO_PAD_TOKEN), add_special_tokens=False)
        request = {"prompt_token_ids": ids, "multi_modal_data": {"audio": (wave, rate)}}
        sampling = SamplingParams(
            temperature=0,
            max_tokens=max_new_tokens,
            stop_token_ids=STOP_IDS,
            structured_outputs=StructuredOutputsParams(json=_SCHEMA),
        )
        response = engine.generate([request], sampling, use_tqdm=False)[0]
    # Fail closed if a runtime change silently bypasses TM2S expansion.
    start = tokenizer.convert_tokens_to_ids("<|audio_start|>")
    first = response.prompt_token_ids.index(start) + 1
    if (
        response.prompt_token_ids[first]
        != tokenizer.encode("0", add_special_tokens=False)[0]
    ):
        raise RuntimeError("The Mini TM2S markers are missing from the vLLM prompt")
    result = response.outputs[0]
    if result.finish_reason != "stop":
        raise ValueError(
            "Incomplete transcript. Shorten the clip or increase --max-new-tokens."
        )
    return checked_result(result.text, duration, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Output token limit (default 22000 up to 20 minutes, 44000 for longer audio)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = transcribe_vllm(args.audio, args.model, args.max_new_tokens)
    args.output.write_text(result.to_json(compact=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
