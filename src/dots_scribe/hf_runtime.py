"""Standalone Hugging Face Transformers inference backend for dots.scribe."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dots_scribe.audio import load_audio_mono_16k
from dots_scribe.prompts import load_prompts
from dots_scribe.schema import TranscriptionResult, parse_scribe_json
from dots_scribe.time_markers import insert_time_markers_into_ids

if TYPE_CHECKING:
    from dots_scribe.long_audio import LongAudioConfig


class DotsScribeHF:
    """Direct PyTorch / Transformers inference runtime for dots.scribe checkpoints.

    Applies the exact 2-second interleaved time-marker (TM2S) token layout on the
    prompt sequence before calling `generate()`. Because `Qwen3OmniMoeThinker`
    scatters audio encoder features strictly onto `<|audio_pad|>` positions and
    computes sequential mRoPE positions for audio-only inputs, no custom model
    code patch is required for Transformers inference.
    """

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        device_map: str | dict[str, Any] = "auto",
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        time_marker_interval_s: float = 2.0,
        time_marker_format: str = "seconds",
        system_prompt: str | Path | None = None,
        user_prompt: str | Path | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoConfig,
                AutoProcessor,
                Qwen3OmniMoeForConditionalGeneration,
                Qwen3OmniMoeThinkerForConditionalGeneration,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Standalone Transformers backend requires optional HF dependencies. "
                "Install with: pip install 'dots.scribe[hf]'"
            ) from exc

        self._torch = torch
        self.model_name_or_path = str(model_name_or_path)
        self.time_marker_interval_s = float(time_marker_interval_s)
        self.time_marker_format = str(time_marker_format)
        self.system_prompt, self.user_prompt = load_prompts(system_prompt, user_prompt)

        self.trust_remote_code = bool(trust_remote_code)
        torch_dtype = _resolve_dtype(torch, dtype)
        cfg = AutoConfig.from_pretrained(
            self.model_name_or_path, trust_remote_code=self.trust_remote_code
        )
        archs = list(getattr(cfg, "architectures", None) or [])

        use_device_map = device_map
        if use_device_map == "auto" and importlib.util.find_spec("accelerate") is None:
            use_device_map = None

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
        }
        if use_device_map is not None:
            load_kwargs["device_map"] = use_device_map
        if torch_dtype is not None:
            load_kwargs["dtype"] = torch_dtype
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation

        if "Qwen3OmniMoeThinkerForConditionalGeneration" in archs:
            self.model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
                self.model_name_or_path, **load_kwargs
            )
        else:
            self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                self.model_name_or_path, **load_kwargs
            )
            if hasattr(self.model, "disable_talker"):
                self.model.disable_talker()

        if use_device_map is None:
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(target_device)

        self.model.eval()
        self.thinker = getattr(self.model, "thinker", self.model)
        self.processor = AutoProcessor.from_pretrained(
            self.model_name_or_path, trust_remote_code=self.trust_remote_code
        )
        self._long_audio_models: dict[tuple[Any, ...], tuple[Any, Any]] = {}

    def _build_inputs(self, audio_path: str | Path) -> tuple[dict[str, Any], float]:
        torch = self._torch
        wav, _sr, duration_s = load_audio_mono_16k(audio_path)

        conversation = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.user_prompt},
                    {"type": "audio", "audio": wav},
                ],
            },
        ]
        prompt_text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )

        # Disable Whisper feature extractor 30s truncation/padding so arbitrary-length
        # audio clips retain exact `len(wav) // hop_length` mel frames.
        inputs = self.processor(
            text=[prompt_text],
            audio=[wav],
            return_tensors="pt",
            audio_kwargs={
                "truncation": False,
                "padding": False,
                "return_attention_mask": True,
            },
        )

        if self.time_marker_interval_s > 0:
            raw_ids = inputs["input_ids"][0].tolist()
            interleaved_ids, _layout = insert_time_markers_into_ids(
                raw_ids,
                duration_s=duration_s,
                tokenizer=self.processor.tokenizer,
                interval_s=self.time_marker_interval_s,
                marker_format=self.time_marker_format,
            )
            inputs["input_ids"] = torch.tensor([interleaved_ids], dtype=torch.long)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

        return dict(inputs), duration_s

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file locally with Hugging Face Transformers."""
        torch = self._torch
        inputs, duration_s = self._build_inputs(audio_path)
        device = next(self.thinker.parameters()).device
        model_dtype = next(self.thinker.parameters()).dtype

        moved: dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                if value.is_floating_point():
                    moved[key] = value.to(device=device, dtype=model_dtype)
                else:
                    moved[key] = value.to(device=device)
            else:
                moved[key] = value

        resolved_max_tokens = (
            max_tokens
            if max_tokens is not None
            else min(22000, max(4096, int(duration_s * 18) + 2048))
        )
        eos_ids: list[int] = []
        tok = self.processor.tokenizer
        for candidate in (
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.eos_token_id,
            tok.convert_tokens_to_ids("<|endoftext|>"),
        ):
            if isinstance(candidate, int) and candidate >= 0 and candidate not in eos_ids:
                eos_ids.append(candidate)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": resolved_max_tokens,
            "do_sample": temperature > 0.0,
        }
        if eos_ids:
            gen_kwargs["eos_token_id"] = eos_ids
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        prompt_len = int(moved["input_ids"].shape[1])
        t0 = time.monotonic()
        with torch.inference_mode():
            out_ids = self.thinker.generate(**moved, **gen_kwargs)
        elapsed_s = round(time.monotonic() - t0, 3)

        gen_ids = out_ids[0, prompt_len:]
        content = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        finish_reason = "length" if int(gen_ids.shape[0]) >= resolved_max_tokens else "stop"

        return parse_scribe_json(
            content,
            duration_s=round(duration_s, 3),
            elapsed_s=elapsed_s,
            finish_reason=finish_reason,
            model=self.model_name_or_path,
        )

    def transcribe_long(
        self,
        audio_path: str | Path,
        *,
        long_audio_config: LongAudioConfig | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
    ) -> TranscriptionResult:
        """Transcribe a long (30 min to multi-hour) audio file locally with VBx speaker tracking."""
        from dots_scribe.long_audio import LongAudioConfig, LongAudioTranscriber

        cfg = long_audio_config or LongAudioConfig()
        # Local HF generation is not thread-safe across concurrent chunk calls.
        if cfg.max_workers > 1:
            cfg = cfg.model_copy(update={"max_workers": 1})

        cache_key = (
            cfg.embedding_model,
            cfg.plda_model,
            cfg.plda_subfolder,
            cfg.embedding_device,
            cfg.hf_token,
            cfg.cache_dir,
        )
        cached = self._long_audio_models.get(cache_key)
        extractor, plda = cached if cached is not None else (None, None)

        transcriber = LongAudioTranscriber(
            self.transcribe,
            config=cfg,
            extractor=extractor,
            plda=plda,
        )
        result = transcriber.transcribe(
            audio_path,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        if transcriber._extractor is not None and transcriber._plda is not None:
            self._long_audio_models[cache_key] = (
                transcriber._extractor,
                transcriber._plda,
            )
        return result


def _resolve_dtype(torch_mod: Any, dtype: str) -> Any:
    key = dtype.strip().lower()
    if key in ("auto", ""):
        return "auto"
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype!r}. Use auto, bfloat16, float16, or float32.")
    return mapping[key]
