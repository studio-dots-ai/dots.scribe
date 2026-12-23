"""Single-recording Transformers inference for dots.scribe-mini."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from .audio import load_audio_mono_16k
from .prompts import load_prompts
from .schema import TranscriptionResult, parse_scribe_json
from .time_markers import AUDIO_PAD_TOKEN

MODEL_ID = "dots-studio/dots.scribe-mini"
STOP_IDS = [151643, 151645]


def vllm_budgets(
    duration_s: float, max_new_tokens: int | None = None
) -> tuple[dict[str, int], int]:
    """Keep short-clip defaults and allow a caller to override the output budget."""
    # vLLM 0.35 derives its encoder cache from the batch token budget.
    # A 40-minute input needs 31,200 audio slots plus markers and prompt.
    long_audio = duration_s > 20 * 60
    options = {"max_num_batched_tokens": 40960} if long_audio else {}
    if max_new_tokens is None:
        max_new_tokens = 44000 if long_audio else 22000
    return options, max_new_tokens


def audio_span(frames: int) -> tuple[str, int]:
    """Place integer seconds among Mini's audio slots using its training layout."""
    if frames <= 0:
        raise ValueError("No audio frames")
    # Each full second is encoded separately. The last chunk has three
    # stride-two reductions, each rounded up.
    seconds, tail = divmod(frames, 100)
    slots = 13 * seconds + (tail + 7) // 8
    step = Decimal(frames) / 100 / slots
    parts = []
    previous = 0
    for second in range(0, seconds + 1, 2):
        index = int((Decimal(second) / step).to_integral_value(rounding=ROUND_CEILING))
        if index >= slots:
            break
        parts.extend([AUDIO_PAD_TOKEN * (index - previous), str(second)])
        previous = index
    parts.append(AUDIO_PAD_TOKEN * (slots - previous))
    return "".join(parts), slots


def chat_prompt(span: str) -> str:
    system, user = load_prompts()
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n<|audio_start|>{span}<|audio_end|>{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def mini_prompt(frames: int) -> tuple[str, int]:
    span, slots = audio_span(frames)
    return chat_prompt(span), slots


def checked_result(raw: str, duration: float, model: str) -> TranscriptionResult:
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("Missing transcript segments")
    result = parse_scribe_json(
        raw, duration_s=duration, model=model, finish_reason="stop"
    )
    if len(result.segments) != len(data["segments"]):
        raise ValueError("Incomplete or malformed segment")
    for segment in result.segments:
        if segment.start_s >= duration or segment.end_s > duration + 1:
            raise ValueError("Timestamp outside the recording")
        segment.end_s = min(segment.end_s, duration)
    return result


def transcribe(
    audio: str | Path,
    *,
    model: str = MODEL_ID,
    device: str = "cpu",
    max_new_tokens: int = 22000,
) -> TranscriptionResult:
    """Run Mini locally on one file. No audio is sent to a server."""
    import torch
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
        Qwen3ASRForConditionalGeneration,
    )
    from transformers import AutoTokenizer, WhisperFeatureExtractor

    from .mini_decoding import processors

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    wave, rate, duration = load_audio_mono_16k(audio)
    tokenizer = AutoTokenizer.from_pretrained(model)
    extractor = WhisperFeatureExtractor.from_pretrained(model)
    features = extractor(
        wave,
        sampling_rate=rate,
        padding="longest",
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    prompt, slots = mini_prompt(int(features.attention_mask.sum()))
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    # The checkpoint was exported by Transformers 5. qwen-asr uses the
    # Transformers 4 name for the same rotary embedding parameters.
    checkpoint = Qwen3ASRForConditionalGeneration.config_class.from_pretrained(model)
    text_config = checkpoint.thinker_config.text_config
    if text_config.rope_scaling is None:
        text_config.rope_scaling = text_config.rope_parameters
    network = (
        Qwen3ASRForConditionalGeneration.from_pretrained(
            model,
            config=checkpoint,
            dtype=dtype,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .eval()
        .to(device=device, dtype=dtype)
    )
    config = network.config.thinker_config
    if int((inputs.input_ids == config.audio_token_id).sum()) != slots:
        raise ValueError(
            "Audio slot mismatch. Use the Mini checkpoint and tokenizer together."
        )
    length = inputs.input_ids.shape[1]
    if length + max_new_tokens > config.text_config.max_position_embeddings:
        raise ValueError(
            "Context exceeded. Shorten the clip or lower --max-new-tokens."
        )
    with torch.inference_mode():
        output = network.generate(
            input_ids=inputs.input_ids.to(device),
            attention_mask=inputs.attention_mask.to(device),
            input_features=features.input_features.to(device=device, dtype=dtype),
            feature_attention_mask=features.attention_mask.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=STOP_IDS[0],
            eos_token_id=STOP_IDS,
            logits_processor=processors(
                tokenizer, config.text_config.vocab_size, STOP_IDS
            ),
        )
    ids = output.sequences[0, length:].tolist()
    if not ids or ids[-1] not in STOP_IDS:
        raise ValueError(
            "Truncated transcript. Increase --max-new-tokens or shorten the clip."
        )
    return checked_result(tokenizer.decode(ids[:-1]), duration, model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--model", default=MODEL_ID, help="Mini model ID or local directory"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=22000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = transcribe(
            args.audio,
            model=args.model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
    payload = result.to_json(compact=True)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
