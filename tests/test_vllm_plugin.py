"""Unit tests for the `dots_scribe_tm2s` vLLM general plugin and serve CLI."""

from __future__ import annotations

import importlib
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from dots_scribe import serve_cli, vllm_plugin
from dots_scribe.time_markers import insert_time_markers_into_ids


class _FakeTokenizer:
    PAD_ID = 151675
    START_ID = 151669
    END_ID = 151670

    def convert_tokens_to_ids(self, token: str) -> int:
        return {
            "<|audio_pad|>": self.PAD_ID,
            "<|audio_start|>": self.START_ID,
            "<|audio_end|>": self.END_ID,
        }[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1000 + ord(ch) for ch in text]


class _FakePlaceholder:
    def __init__(self, start_idx: int, tokens: list[int]) -> None:
        self.start_idx = start_idx
        self.tokens = list(tokens)
        self.is_embed = None

    @property
    def length(self) -> int:
        return len(self.tokens)


def _build_fake_vllm_module():
    class _BaseProcessor:
        def __init__(self) -> None:
            self.info = SimpleNamespace(
                get_tokenizer=lambda: _FakeTokenizer(),
                get_feature_extractor=lambda: SimpleNamespace(
                    sampling_rate=16000, hop_length=160, n_samples=480000
                ),
                get_hf_processor=lambda **kwargs: SimpleNamespace(
                    feature_extractor=SimpleNamespace(
                        sampling_rate=16000, hop_length=160, n_samples=480000
                    )
                ),
            )

        def _get_hf_mm_inputs(self, mm_items, hf_kwargs):
            return SimpleNamespace(hf_data={"audio": list(mm_items["audio"])})

        def _postprocess_hf_mm_data(self, mm_data, hf_processor_mm_kwargs, processed_data):
            return dict(processed_data)

    class Qwen3OmniMoeThinkerMultiModalProcessor(_BaseProcessor):
        def _get_hf_mm_inputs(self, mm_items, hf_kwargs):
            hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
            padded = []
            for wav in hf_inputs.hf_data["audio"]:
                rem = len(wav) % 160
                if rem:
                    wav = np.pad(wav, (0, 160 - rem))
                padded.append(wav)
            hf_inputs.hf_data["audio"] = padded
            return hf_inputs

        def _postprocess_hf_mm_data(self, mm_data, hf_processor_mm_kwargs, processed_data):
            out = super()._postprocess_hf_mm_data(mm_data, hf_processor_mm_kwargs, processed_data)
            frames = [
                (len(w) // 160) if len(w) % 160 == 0 else (len(w) // 160 - 1)
                for w in mm_data["audio"]
            ]
            out["audio_feature_lengths"] = frames
            out["feature_attention_mask"] = [[1] * n for n in frames]
            return out

        def _maybe_apply_prompt_updates(self, mm_items, mm_res):
            return list(mm_res.prompt_ids), mm_res.placeholders

    class Qwen3OmniMoeThinkerForConditionalGeneration:
        def __init__(self) -> None:
            self.config = SimpleNamespace(audio_end_token_id=_FakeTokenizer.END_ID)
            self.stock_mrope_calls = 0

        def iter_mm_features(self, mm_features):
            for feat in mm_features:
                yield feat["offset"], feat["modality"], feat["data"]

        def _compute_audio_token_count(self, audio_feature_length: int) -> int:
            return int(audio_feature_length)

        def get_mrope_input_positions(self, input_tokens, mm_features):
            self.stock_mrope_calls += 1
            return ("stock", len(input_tokens)), 0

    mod = ModuleType("fake_qwen3_omni_moe_thinker")
    mod.Qwen3OmniMoeThinkerMultiModalProcessor = Qwen3OmniMoeThinkerMultiModalProcessor
    mod.Qwen3OmniMoeThinkerForConditionalGeneration = (
        Qwen3OmniMoeThinkerForConditionalGeneration
    )
    return mod


def test_resolve_vllm_plugins() -> None:
    assert vllm_plugin.resolve_vllm_plugins(None) == "dots_scribe_tm2s"
    assert vllm_plugin.resolve_vllm_plugins("") == "dots_scribe_tm2s"
    assert vllm_plugin.resolve_vllm_plugins("dots_scribe_tm2s") == "dots_scribe_tm2s"
    assert vllm_plugin.resolve_vllm_plugins("foo, bar") == "foo,bar,dots_scribe_tm2s"
    assert vllm_plugin.resolve_vllm_plugins("foo,dots_scribe_tm2s") == "foo,dots_scribe_tm2s"


def test_hooks_idempotent_and_passthrough_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("DOTS_AUDIO_TIME_MARKER_INTERVAL_S", raising=False)
    monkeypatch.delenv("DOTS_AUDIO_PAD_HOP", raising=False)

    mod = _build_fake_vllm_module()
    assert vllm_plugin.apply_vllm_hooks(mod) is True
    assert vllm_plugin.apply_vllm_hooks(mod) is False
    assert getattr(mod, "_dots_scribe_tm2s_plugin_active", False) is True

    proc = mod.Qwen3OmniMoeThinkerMultiModalProcessor()
    wav = np.zeros(16005, dtype=np.float32)  # not a multiple of 160

    # Default DOTS_AUDIO_PAD_HOP=1 keeps stock padding & frame math.
    hf_in = proc._get_hf_mm_inputs({"audio": [wav]}, {})
    assert len(hf_in.hf_data["audio"][0]) == 16160

    post = proc._postprocess_hf_mm_data(
        {"audio": [wav]},
        {},
        {"audio_feature_lengths": [0], "feature_attention_mask": [[]]},
    )
    assert post["audio_feature_lengths"] == [99]  # 16005 // 160 - 1

    # Default DOTS_AUDIO_TIME_MARKER_INTERVAL_S=0 leaves prompt & mRoPE untouched.
    tok = _FakeTokenizer()
    base_ids = [10, tok.START_ID, tok.PAD_ID, tok.PAD_ID, tok.END_ID, 20]
    ph = _FakePlaceholder(2, [tok.PAD_ID, tok.PAD_ID])
    mm_res = SimpleNamespace(
        prompt_ids=base_ids,
        kwargs={"audio": [{"audio_feature_lengths": 2}]},
        placeholders={"audio": [ph]},
    )
    out_ids, _ = proc._maybe_apply_prompt_updates({}, mm_res)
    assert out_ids == base_ids
    assert ph.is_embed is None

    thinker = mod.Qwen3OmniMoeThinkerForConditionalGeneration()
    pos, delta = thinker.get_mrope_input_positions(
        base_ids,
        [{"offset": 2, "modality": "audio", "data": {"audio_feature_length": 2}}],
    )
    assert pos == ("stock", len(base_ids))
    assert delta == 0
    assert thinker.stock_mrope_calls == 1


@pytest.mark.parametrize("container", [list, tuple])
def test_unpadded_batch_preserves_waveforms_and_sample_rates(monkeypatch, container):
    monkeypatch.setenv("DOTS_AUDIO_PAD_HOP", "0")
    module = _build_fake_vllm_module()
    processor = module.Qwen3OmniMoeThinkerMultiModalProcessor
    waveform = np.arange(161, dtype=np.float32)
    tagged = (np.arange(319, dtype=np.float32), 16000)
    source = container([waveform, tagged])
    fields = {"audio": source, "other": object()}
    base = SimpleNamespace(hf_data=fields)
    monkeypatch.setattr(processor.__base__, "_get_hf_mm_inputs", lambda *_: base)
    vllm_plugin.apply_vllm_hooks(module)

    result = processor()._get_hf_mm_inputs({}, {})
    assert result is base
    batch = result.hf_data["audio"]
    assert isinstance(batch, list) and batch is not source
    assert batch[0] is waveform and batch[1] is tagged
    assert [len(batch[0]), len(batch[1][0])] == [161, 319]
    batch.pop()
    assert len(source) == 2


@pytest.mark.parametrize("fields", [{}, {"audio": None}, {"audio": []}, {"audio": ()}])
def test_unpadded_input_without_recordings_is_unchanged(monkeypatch, fields):
    monkeypatch.setenv("DOTS_AUDIO_PAD_HOP", "0")
    module = _build_fake_vllm_module()
    processor = module.Qwen3OmniMoeThinkerMultiModalProcessor
    original = fields.copy()
    base = SimpleNamespace(hf_data=fields)
    monkeypatch.setattr(processor.__base__, "_get_hf_mm_inputs", lambda *_: base)
    vllm_plugin.apply_vllm_hooks(module)

    result = processor()._get_hf_mm_inputs({}, {})
    assert result is base
    assert result.hf_data.keys() == original.keys()
    for key, value in original.items():
        assert result.hf_data[key] is value


def test_hooks_tm2s_and_pad_hop_zero(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("DOTS_AUDIO_TIME_MARKER_INTERVAL_S", "2.0")
    monkeypatch.setenv("DOTS_AUDIO_TIME_MARKER_FORMAT", "seconds")
    monkeypatch.setenv("DOTS_AUDIO_PAD_HOP", "0")

    mod = _build_fake_vllm_module()
    assert vllm_plugin.apply_vllm_hooks(mod) is True

    proc = mod.Qwen3OmniMoeThinkerMultiModalProcessor()
    wav = np.zeros(72005, dtype=np.float32)  # 4.5003125s -> 450 frames (unpadded)

    hf_in = proc._get_hf_mm_inputs({"audio": [wav]}, {})
    assert len(hf_in.hf_data["audio"][0]) == 72005

    post = proc._postprocess_hf_mm_data(
        {"audio": [wav]},
        {},
        {"audio_feature_lengths": [0], "feature_attention_mask": [[]]},
    )
    assert int(post["audio_feature_lengths"].item()) == 450
    assert post["feature_attention_mask"][0].shape == (450,)

    # Prompt interleaving matches reference `insert_time_markers_into_ids`.
    tok = _FakeTokenizer()
    n_pads = 60
    base_ids = [10, 11, tok.START_ID] + [tok.PAD_ID] * n_pads + [tok.END_ID, 20]
    expected_ids, layout = insert_time_markers_into_ids(
        base_ids,
        duration_s=len(wav) / 16000.0,
        tokenizer=tok,
        interval_s=2.0,
        marker_format="seconds",
    )
    assert [text for _off, text in layout] == ["0", "2", "4"]

    ph = _FakePlaceholder(3, [tok.PAD_ID] * n_pads)
    trailing_ph = _FakePlaceholder(3 + n_pads + 2, [99])
    mm_res = SimpleNamespace(
        prompt_ids=base_ids,
        kwargs={"audio": [{"audio_feature_lengths": 450}]},
        placeholders={"audio": [ph], "other": [trailing_ph]},
    )

    out_ids = vllm_plugin.insert_vllm_tm2s_markers(
        mm_res.prompt_ids,
        tok,
        mm_res.kwargs["audio"],
        mm_res.placeholders,
        audio_arrays=[wav],
        sampling_rate=16000,
    )
    assert out_ids == expected_ids
    assert ph.tokens == expected_ids[3:-2]
    assert ph.is_embed is not None
    assert ph.is_embed.dtype == torch.bool
    assert int(ph.is_embed.sum().item()) == n_pads
    assert trailing_ph.start_idx == (3 + n_pads + 2) + (len(expected_ids) - len(base_ids))

    # Hooked mRoPE returns sequential 3D positions with delta=0 for audio-only TM2S.
    thinker = mod.Qwen3OmniMoeThinkerForConditionalGeneration()
    positions, delta = thinker.get_mrope_input_positions(
        out_ids,
        [{"offset": 3, "modality": "audio", "data": {"audio_feature_length": n_pads}}],
    )
    assert delta == 0
    assert positions.shape == (3, len(out_ids))
    expected_pos = torch.arange(len(out_ids), dtype=torch.long).unsqueeze(0).repeat(3, 1)
    assert torch.equal(positions, expected_pos)

    # Missing <|audio_end|> raises fail-closed ValueError.
    with pytest.raises(ValueError, match="audio_end_token_id"):
        thinker.get_mrope_input_positions(
            [t for t in out_ids if t != tok.END_ID],
            [{"offset": 3, "modality": "audio", "data": {"audio_feature_length": n_pads}}],
        )

    # Non-audio modality delegates untouched to stock mRoPE.
    pos_img, _ = thinker.get_mrope_input_positions(
        base_ids,
        [{"offset": 3, "modality": "image", "data": {"grid_t": 1}}],
    )
    assert pos_img == ("stock", len(base_ids))
    assert thinker.stock_mrope_calls == 1

    # Mixed audio + image raises explicit NotImplementedError.
    with pytest.raises(NotImplementedError, match="audio-only"):
        thinker.get_mrope_input_positions(
            out_ids,
            [
                {"offset": 3, "modality": "audio", "data": {"audio_feature_length": n_pads}},
                {"offset": 50, "modality": "image", "data": {"grid_t": 1}},
            ],
        )


def test_lazy_import_hook_attaches_on_import(monkeypatch, tmp_path: Path) -> None:
    pkg = tmp_path / "dummy_tm2s_target"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "thinker.py").write_text(
        "\n".join(
            [
                "class _Base:",
                "    def _get_hf_mm_inputs(self, mm_items, hf_kwargs): return mm_items",
                "    def _postprocess_hf_mm_data(self, mm_data, kw, data): return data",
                "class Qwen3OmniMoeThinkerMultiModalProcessor(_Base):",
                "    def _get_hf_mm_inputs(self, mm_items, hf_kwargs): return super()._get_hf_mm_inputs(mm_items, hf_kwargs)",
                "    def _postprocess_hf_mm_data(self, mm_data, kw, data): return super()._postprocess_hf_mm_data(mm_data, kw, data)",
                "    def _maybe_apply_prompt_updates(self, mm_items, mm_res): return [], {}",
                "class Qwen3OmniMoeThinkerForConditionalGeneration:",
                "    def get_mrope_input_positions(self, input_tokens, mm_features): return None, 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    target_name = "dummy_tm2s_target.thinker"
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(vllm_plugin, "TARGET_MODULE", target_name)

    original_meta = list(sys.meta_path)
    try:
        vllm_plugin.register()
        assert target_name not in sys.modules  # lazy: did not eagerly import
        mod = importlib.import_module(target_name)
        assert getattr(mod, "_dots_scribe_tm2s_plugin_active", False) is True
        assert getattr(
            mod.Qwen3OmniMoeThinkerForConditionalGeneration.get_mrope_input_positions,
            vllm_plugin._WRAP_ATTR,
            False,
        ) is True
    finally:
        sys.meta_path[:] = original_meta
        sys.modules.pop(target_name, None)
        sys.modules.pop("dummy_tm2s_target", None)


def test_serve_cli_dry_run_and_plugin_env(monkeypatch, capsys) -> None:
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    rc = serve_cli.main(
        [
            "--model-name-or-path",
            "dots-studio/dots.scribe",
            "--port",
            "8123",
            "--tensor-parallel-size",
            "1",
            "--dry-run",
            "--",
            "--api-key",
            "super-secret-value",
            "--hf-token=another-secret",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "VLLM_PLUGINS=dots_scribe_tm2s" in captured
    assert "DOTS_AUDIO_TIME_MARKER_INTERVAL_S=2.0" in captured
    assert "DOTS_AUDIO_TIME_MARKER_FORMAT=seconds" in captured
    assert "DOTS_AUDIO_PAD_HOP=0" in captured
    assert "--mm-processor-cache-gb 0" in captured
    assert "--no-enable-prefix-caching" in captured
    assert "--port 8123" in captured
    assert "--trust-remote-code" not in captured
    assert "super-secret-value" not in captured
    assert "another-secret" not in captured
    argv = shlex.split(captured.split("CMD:\n")[1])
    assert argv[argv.index("--api-key") + 1] == "***REDACTED***"
    assert "--hf-token=***REDACTED***" in argv

    monkeypatch.setenv("VLLM_PLUGINS", "custom_plugin")
    rc2 = serve_cli.main(
        [
            "--model-name-or-path",
            "dots-studio/dots.scribe",
            "--trust-remote-code",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    captured2 = capsys.readouterr().out
    assert "VLLM_PLUGINS=custom_plugin,dots_scribe_tm2s" in captured2
    assert "--trust-remote-code" in captured2


def test_serve_cli_fails_when_plugin_unregistered(monkeypatch, capsys) -> None:
    monkeypatch.setattr(serve_cli, "is_plugin_registered", lambda: False)
    rc = serve_cli.main(["--model-name-or-path", "dots-studio/dots.scribe"])
    assert rc == 1
    assert "dots_scribe_tm2s" in capsys.readouterr().err
