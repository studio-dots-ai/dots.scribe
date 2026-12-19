"""OpenAI-compatible vLLM client for dots.scribe."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dots_scribe.audio import encode_audio_to_wav_data_uri
from dots_scribe.prompts import load_prompts
from dots_scribe.schema import TranscriptionResult, parse_scribe_json

if TYPE_CHECKING:
    from dots_scribe.long_audio import LongAudioConfig


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that strips credentials and blocks cross-origin auth redirects."""

    def __init__(self, *, has_auth: bool) -> None:
        super().__init__()
        self._has_auth = has_auth

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        orig = urllib.parse.urlsplit(req.full_url)
        dest = urllib.parse.urlsplit(newurl)
        same_origin = (
            orig.scheme.lower() == dest.scheme.lower()
            and orig.hostname == dest.hostname
            and orig.port == dest.port
        )
        if self._has_auth and not same_origin:
            raise urllib.error.HTTPError(
                newurl,
                code,
                "Refusing cross-origin redirect on authenticated request",
                headers,
                fp,
            )
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and not same_origin:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


class DotsScribeClient:
    """HTTP client targeting an OpenAI-compatible dots.scribe vLLM server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "dots-scribe",
        *,
        api_key: str | None = None,
        system_prompt: str | Path | None = None,
        user_prompt: str | Path | None = None,
        timeout_s: float = 600.0,
        allow_insecure_http: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.allow_insecure_http = bool(allow_insecure_http)
        if self.api_key and not self.allow_insecure_http:
            parsed = urllib.parse.urlsplit(self.base_url)
            host = (parsed.hostname or "").lower()
            is_loopback = host in {"127.0.0.1", "localhost", "::1"}
            if parsed.scheme.lower() == "http" and not is_loopback:
                raise ValueError(
                    "Refusing to send Bearer credentials over plaintext HTTP to a "
                    f"non-loopback host ({host!r}). Use HTTPS or pass "
                    "allow_insecure_http=True explicitly."
                )
        self.system_prompt, self.user_prompt = load_prompts(system_prompt, user_prompt)
        self._long_audio_models: dict[tuple[Any, ...], tuple[Any, Any]] = {}

    @property
    def chat_completions_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/v1/chat/completions"

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
        normalize_16k_mono: bool = True,
    ) -> TranscriptionResult:
        """Transcribe a single audio file and return a structured TranscriptionResult."""
        data_uri, duration_s = encode_audio_to_wav_data_uri(
            audio_path, normalize_16k_mono=normalize_16k_mono
        )
        resolved_max_tokens = (
            max_tokens
            if max_tokens is not None
            else min(22000, max(4096, int(duration_s * 18) + 2048))
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": resolved_max_tokens,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.user_prompt},
                        {"type": "audio_url", "audio_url": {"url": data_uri}},
                    ],
                },
            ],
            "chat_template_kwargs": {"add_generation_prompt": True},
        }
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(
            self.chat_completions_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        if self.api_key:
            # Never forward Bearer credentials on redirects.
            req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")

        opener = urllib.request.build_opener(
            _SafeRedirectHandler(has_auth=bool(self.api_key))
        )
        t0 = time.monotonic()
        with opener.open(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        elapsed_s = round(time.monotonic() - t0, 3)

        choice = raw["choices"][0]
        content = choice["message"].get("content") or ""
        return parse_scribe_json(
            content,
            duration_s=round(duration_s, 3),
            elapsed_s=elapsed_s,
            finish_reason=choice.get("finish_reason"),
            model=self.model,
        )

    def transcribe_batch(
        self,
        audio_paths: list[str | Path],
        *,
        max_workers: int = 4,
        **kwargs: Any,
    ) -> list[TranscriptionResult]:
        """Transcribe multiple audio files concurrently while preserving input order."""
        if max_workers <= 1 or len(audio_paths) <= 1:
            return [self.transcribe(p, **kwargs) for p in audio_paths]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(lambda p: self.transcribe(p, **kwargs), audio_paths))

    def transcribe_long(
        self,
        audio_path: str | Path,
        *,
        long_audio_config: LongAudioConfig | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
        normalize_16k_mono: bool = True,
    ) -> TranscriptionResult:
        """Transcribe a long (30 min to multi-hour) audio file with global VBx speaker tracking.

        Recordings within ``chunk_duration_s`` bypass chunking and run as a single
        standard pass. Longer recordings are split on low-energy pauses, transcribed
        per chunk, and globally aligned with WeSpeaker ResNet34-LM + AHC + PLDA-VBx.
        """
        from dots_scribe.long_audio import LongAudioConfig, LongAudioTranscriber

        cfg = long_audio_config or LongAudioConfig()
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
            normalize_16k_mono=normalize_16k_mono,
        )
        if transcriber._extractor is not None and transcriber._plda is not None:
            self._long_audio_models[cache_key] = (
                transcriber._extractor,
                transcriber._plda,
            )
        return result

    def verify_determinism(
        self,
        audio_path: str | Path,
        *,
        repeats: int = 2,
        **kwargs: Any,
    ) -> tuple[bool, list[str], TranscriptionResult]:
        """Run repeated greedy (`temperature=0.0`) calls to verify byte-identical output."""
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        kwargs = {**kwargs, "temperature": 0.0}
        hashes: list[str] = []
        last_result: TranscriptionResult | None = None
        for _ in range(repeats):
            res = self.transcribe(audio_path, **kwargs)
            hashes.append(hashlib.sha256(res.raw_text.encode("utf-8")).hexdigest()[:16])
            last_result = res
        assert last_result is not None
        return len(set(hashes)) == 1, hashes, last_result
