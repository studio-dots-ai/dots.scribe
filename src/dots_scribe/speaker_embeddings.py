"""Pure-PyTorch WeSpeaker ResNet34-LM speaker embedding extractor.

Implements the exact Kaldi 80-mel FBank frontend and ResNet34 + TSTP backbone
used by ``pyannote/wespeaker-voxceleb-resnet34-LM`` (WeSpeaker ResNet34-LM,
256-dimensional embeddings) without requiring ``pyannote.audio`` or
``torchaudio`` at runtime.

Third-party attribution:
- WeSpeaker ResNet34 architecture (Apache-2.0): https://github.com/wenet-e2e/wespeaker
- Pretrained weights ``pyannote/wespeaker-voxceleb-resnet34-LM`` (CC-BY-4.0)
"""

from __future__ import annotations

import math
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dots_scribe.audio import TARGET_SAMPLE_RATE

DEFAULT_WESPEAKER_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
DEFAULT_WESPEAKER_FILENAME = "pytorch_model.bin"

_ALLOWED_PICKLE_MODULES = frozenset(
    {
        "collections",
        "torch",
        "torch._utils",
        "torch.torch_version",
    }
)
_ALLOWED_PICKLE_PREFIXES = (
    "pyannote.",
    "pytorch_lightning.",
    "lightning.",
    "omegaconf.",
)


class _DummyMetadataObject:
    """Inert placeholder for Lightning/pyannote metadata stored alongside weights."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass


class _RestrictedUnpickler(pickle.Unpickler):
    """Allowlisted unpickler that loads tensor weights while stubbing metadata."""

    def find_class(self, module: str, name: str) -> Any:
        if module in _ALLOWED_PICKLE_MODULES:
            return super().find_class(module, name)
        if module.startswith(_ALLOWED_PICKLE_PREFIXES):
            return _DummyMetadataObject
        raise pickle.UnpicklingError(
            f"Blocked disallowed pickle global {module}.{name!r} while loading "
            "WeSpeaker checkpoint."
        )


class _RestrictedPickleModule:
    """Drop-in ``pickle_module`` shim for ``torch.load``."""

    Unpickler = _RestrictedUnpickler

    @staticmethod
    def load(file_obj: Any, **kwargs: Any) -> Any:
        return _RestrictedUnpickler(file_obj, **kwargs).load()


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Long-audio speaker clustering requires PyTorch. "
            "Install with: pip install 'dots.scribe[long-audio]'"
        ) from exc
    return torch


def _mel_scale(freq_hz: Any, torch_mod: Any) -> Any:
    return 1127.0 * torch_mod.log(1.0 + freq_hz / 700.0)


def _kaldi_fbank_80(
    waveform: Any,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis_coeff: float = 0.97,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> Any:
    """Compute Kaldi-compatible 80-mel log filterbank features in pure PyTorch.

    Matches ``torchaudio.compliance.kaldi.fbank`` with:
    ``num_mel_bins=80, frame_length=25.0, frame_shift=10.0, dither=0.0,
    round_to_power_of_two=True, snip_edges=True, window_type='hamming',
    use_energy=False, remove_dc_offset=True, preemphasis_coefficient=0.97``.

    Args:
        waveform: 1D float32 tensor of samples in ``[-1, 1]`` (scaled internally
            by ``2**15`` to match Kaldi/WeSpeaker convention).

    Returns:
        2D tensor of shape ``(num_frames, num_mel_bins)`` with utterance-level
        cepstral mean normalization applied.
    """
    torch = _import_torch()

    if waveform.ndim == 2:
        waveform = waveform.squeeze(0)
    wav = waveform.to(dtype=torch.float32) * float(1 << 15)

    window_size = int(sample_rate * frame_length_ms * 0.001)
    window_shift = int(sample_rate * frame_shift_ms * 0.001)
    if wav.numel() < window_size:
        wav = torch.nn.functional.pad(wav, (0, window_size - wav.numel()))

    # Frame extraction with snip_edges=True
    num_frames = 1 + (wav.numel() - window_size) // window_shift
    frames = wav.unfold(0, window_size, window_shift)[:num_frames].clone()

    # Remove per-frame DC offset
    frames = frames - frames.mean(dim=1, keepdim=True)

    # Pre-emphasis (Kaldi style: x[0] -= coeff * x[0])
    if preemphasis_coeff != 0.0:
        prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=1)
        frames = frames - preemphasis_coeff * prev

    # Periodic=False Hamming window (matches Kaldi / torchaudio)
    n = torch.arange(window_size, device=wav.device, dtype=torch.float32)
    hamming = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n / float(window_size - 1))
    frames = frames * hamming.unsqueeze(0)

    # Zero-pad to next power of two and compute power spectrum
    padded_size = 1 << (window_size - 1).bit_length()
    if padded_size > window_size:
        frames = torch.nn.functional.pad(frames, (0, padded_size - window_size))

    spectrum = torch.fft.rfft(frames, n=padded_size, dim=1)
    power_spec = spectrum.real.square() + spectrum.imag.square()

    # Triangular Kaldi mel filterbank
    nyquist = 0.5 * float(sample_rate)
    resolved_high = nyquist + high_freq if high_freq <= 0.0 else float(high_freq)
    fft_bin_width = float(sample_rate) / float(padded_size)
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + resolved_high / 700.0)
    mel_delta = (mel_high - mel_low) / float(num_mel_bins + 1)

    bins = torch.arange(num_mel_bins, device=wav.device, dtype=torch.float32)
    left_mel = (mel_low + bins * mel_delta).unsqueeze(1)
    center_mel = (mel_low + (bins + 1.0) * mel_delta).unsqueeze(1)
    right_mel = (mel_low + (bins + 2.0) * mel_delta).unsqueeze(1)

    fft_freqs = (
        torch.arange(padded_size // 2 + 1, device=wav.device, dtype=torch.float32)
        * fft_bin_width
    )
    mel_freqs = _mel_scale(fft_freqs, torch).unsqueeze(0)

    up_slope = (mel_freqs - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel_freqs) / (right_mel - center_mel)
    mel_banks = torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)
    # Kaldi zeroes the Nyquist bin (matching torchaudio.compliance.kaldi)
    mel_banks[:, -1] = 0.0

    eps = torch.finfo(torch.float32).eps
    mel_energies = torch.matmul(power_spec, mel_banks.t()).clamp(min=eps)
    log_mel = torch.log(mel_energies)

    # Utterance-level cepstral mean normalization (WeSpeaker convention)
    return log_mel - log_mel.mean(dim=0, keepdim=True)


def _build_wespeaker_resnet34_module() -> Any:
    """Build the pure-PyTorch WeSpeaker ResNet34-LM module matching pyannote keys."""
    torch = _import_torch()
    nn = torch.nn
    F = torch.nn.functional

    class _StatsPool(nn.Module):
        def forward(self, sequences: Any) -> Any:
            mean = sequences.mean(dim=-1)
            if sequences.shape[-1] > 1:
                std = sequences.std(dim=-1, correction=1)
            else:
                std = torch.zeros_like(mean)
            return torch.cat([mean, std], dim=-1)

    class _TSTP(nn.Module):
        def __init__(self, in_dim: int) -> None:
            super().__init__()
            self.in_dim = in_dim
            self.stats_pool = _StatsPool()

        def forward(self, features: Any) -> Any:
            # (B, C, F', T') -> (B, C * F', T')
            flat = features.flatten(1, 2)
            return self.stats_pool(flat)

    class _BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(
                planes, planes, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = nn.BatchNorm2d(planes)
            self.shortcut = nn.Sequential()
            if stride != 1 or in_planes != self.expansion * planes:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(
                        in_planes,
                        self.expansion * planes,
                        kernel_size=1,
                        stride=stride,
                        bias=False,
                    ),
                    nn.BatchNorm2d(self.expansion * planes),
                )

        def forward(self, x: Any) -> Any:
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = F.relu(out + self.shortcut(x))
            return out

    class _ResNet34(nn.Module):
        def __init__(
            self,
            feat_dim: int = 80,
            embed_dim: int = 256,
            m_channels: int = 32,
        ) -> None:
            super().__init__()
            self.in_planes = m_channels
            self.feat_dim = feat_dim
            self.embed_dim = embed_dim
            self.stats_dim = int(feat_dim / 8) * m_channels * 8

            self.conv1 = nn.Conv2d(
                1, m_channels, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(m_channels)
            self.layer1 = self._make_layer(_BasicBlock, m_channels, 3, stride=1)
            self.layer2 = self._make_layer(_BasicBlock, m_channels * 2, 4, stride=2)
            self.layer3 = self._make_layer(_BasicBlock, m_channels * 4, 6, stride=2)
            self.layer4 = self._make_layer(_BasicBlock, m_channels * 8, 3, stride=2)

            self.pool = _TSTP(in_dim=self.stats_dim)
            self.seg_1 = nn.Linear(self.stats_dim * 2, embed_dim)

        def _make_layer(
            self, block: Any, planes: int, num_blocks: int, stride: int
        ) -> Any:
            strides = [stride] + [1] * (num_blocks - 1)
            layers = []
            for s in strides:
                layers.append(block(self.in_planes, planes, s))
                self.in_planes = planes * block.expansion
            return nn.Sequential(*layers)

        def forward(self, fbank: Any) -> Any:
            # fbank: (B, T, F) -> (B, 1, F, T)
            x = fbank.permute(0, 2, 1).unsqueeze(1)
            x = F.relu(self.bn1(self.conv1(x)))
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            stats = self.pool(x)
            return self.seg_1(stats)

    class _WeSpeakerResNet34Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.resnet = _ResNet34(feat_dim=80, embed_dim=256, m_channels=32)

        def forward(self, fbank: Any) -> Any:
            return self.resnet(fbank)

    return _WeSpeakerResNet34Wrapper()


def _resolve_wespeaker_checkpoint(
    model_name_or_path: str | Path,
    *,
    filename: str = DEFAULT_WESPEAKER_FILENAME,
    hf_token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    candidate = Path(model_name_or_path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for name in (
            filename,
            "model.safetensors",
            "pytorch_model.bin",
            "resnet34.pt",
        ):
            fp = candidate / name
            if fp.is_file():
                return fp
        raise FileNotFoundError(
            f"No WeSpeaker checkpoint file found inside directory: {candidate}"
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Downloading WeSpeaker weights from Hugging Face Hub requires "
            "huggingface-hub. Install with: pip install 'dots.scribe[long-audio]'"
        ) from exc

    resolved_token = hf_token or os.environ.get("HF_TOKEN")
    downloaded = hf_hub_download(
        repo_id=str(model_name_or_path),
        filename=filename,
        token=resolved_token,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return Path(downloaded)


def _load_wespeaker_state_dict(checkpoint_path: Path) -> dict[str, Any]:
    torch = _import_torch()

    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError(
                "Loading .safetensors speaker weights requires safetensors."
            ) from exc
        raw: Any = load_file(str(checkpoint_path), device="cpu")
    else:
        try:
            raw = torch.load(
                str(checkpoint_path),
                map_location="cpu",
                weights_only=True,
            )
        except Exception:
            raw = torch.load(
                str(checkpoint_path),
                map_location="cpu",
                weights_only=False,
                pickle_module=_RestrictedPickleModule,
            )

    if (
        isinstance(raw, dict)
        and "state_dict" in raw
        and isinstance(raw["state_dict"], dict)
    ):
        state = raw["state_dict"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise ValueError(
            f"Unexpected checkpoint object type {type(raw).__name__} in {checkpoint_path}"
        )

    # Normalize key prefixes: checkpoints may store `resnet.conv1...` or `conv1...`
    cleaned: dict[str, Any] = {}
    for key, tensor in state.items():
        if key.startswith("resnet."):
            cleaned[key] = tensor
        elif key.startswith(("conv1.", "bn1.", "layer", "seg_1.")):
            cleaned[f"resnet.{key}"] = tensor
    return cleaned


class WeSpeakerResNet34Extractor:
    """Batched WeSpeaker ResNet34-LM 256-dim speaker embedding extractor."""

    embedding_dim: int = 256

    def __init__(
        self,
        model_name_or_path: str | Path = DEFAULT_WESPEAKER_REPO,
        *,
        device: str = "auto",
        hf_token: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        torch = _import_torch()
        self._torch = torch

        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device
        self.device = torch.device(resolved_device)

        ckpt_path = _resolve_wespeaker_checkpoint(
            model_name_or_path,
            hf_token=hf_token,
            cache_dir=cache_dir,
        )
        state_dict = _load_wespeaker_state_dict(ckpt_path)

        self.model = _build_wespeaker_resnet34_module()
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(
                f"WeSpeaker checkpoint {ckpt_path} is missing required weights: "
                f"{missing[:5]}"
            )
        if unexpected:
            raise RuntimeError(
                f"WeSpeaker checkpoint {ckpt_path} has unexpected keys: "
                f"{unexpected[:5]}"
            )
        self.model.to(self.device)
        self.model.eval()

    def extract_waveforms(
        self,
        waveforms: Sequence[np.ndarray],
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract raw 256-d x-vectors for a sequence of 16 kHz mono waveforms.

        Equal-length clips are batched together without zero-padding so temporal
        statistics pooling (TSTP) is never biased by artificial silence.
        """
        if not waveforms:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        torch = self._torch
        out = np.zeros((len(waveforms), self.embedding_dim), dtype=np.float32)

        # Group indices by exact waveform length so batching introduces zero padding
        by_len: dict[int, list[int]] = {}
        for idx, wav in enumerate(waveforms):
            arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            by_len.setdefault(len(arr), []).append(idx)

        with torch.inference_mode():
            for length, indices in by_len.items():
                clip_s = max(float(length) / float(sample_rate), 0.1)
                eff_batch = max(1, min(batch_size, int(60.0 / clip_s)))
                for start in range(0, len(indices), eff_batch):
                    batch_idxs = indices[start : start + eff_batch]
                    fbanks = [
                        _kaldi_fbank_80(
                            torch.from_numpy(
                                np.asarray(waveforms[i], dtype=np.float32).reshape(-1)
                            ).to(self.device),
                            sample_rate=sample_rate,
                        )
                        for i in batch_idxs
                    ]
                    batch_fbank = torch.stack(fbanks, dim=0)
                    embs = self.model(batch_fbank).detach().cpu().numpy()
                    for pos, orig_idx in enumerate(batch_idxs):
                        out[orig_idx] = embs[pos]

        return out


@dataclass(frozen=True)
class IntervalSpan:
    """A half-open time interval ``[start_s, end_s]`` in seconds."""

    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


def merge_intervals(
    intervals: Sequence[tuple[float, float]],
    *,
    min_gap_s: float = 0.0,
) -> list[tuple[float, float]]:
    """Sort and merge overlapping or nearly adjacent ``(start_s, end_s)`` spans."""
    valid = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for st, et in valid[1:]:
        prev_st, prev_et = merged[-1]
        if st <= prev_et + min_gap_s:
            merged[-1] = (prev_st, max(prev_et, et))
        else:
            merged.append((st, et))
    return merged


def extract_non_overlapping_intervals(
    speaker_spans: dict[str, Sequence[tuple[float, float]]],
    *,
    min_span_s: float = 0.05,
) -> dict[str, list[tuple[float, float]]]:
    """Return intervals where each speaker is the *only* active speaker.

    Removes overlapping multi-speaker speech so speaker embeddings are not
    contaminated by concurrent voices.
    """
    events: list[tuple[float, int, str]] = []
    for spk, spans in speaker_spans.items():
        for st, et in merge_intervals(spans):
            events.append((st, 1, spk))
            events.append((et, -1, spk))

    events.sort(key=lambda item: (item[0], item[1]))

    active: set[str] = set()
    solo: dict[str, list[tuple[float, float]]] = {spk: [] for spk in speaker_spans}

    idx = 0
    n = len(events)
    prev_t: float | None = None
    while idx < n:
        cur_t = events[idx][0]
        if prev_t is not None and cur_t > prev_t and len(active) == 1:
            only_spk = next(iter(active))
            solo[only_spk].append((prev_t, cur_t))
        while idx < n and events[idx][0] == cur_t:
            _, delta, spk = events[idx]
            if delta > 0:
                active.add(spk)
            else:
                active.discard(spk)
            idx += 1
        prev_t = cur_t

    return {
        spk: [(st, et) for st, et in merge_intervals(spans) if (et - st) >= min_span_s]
        for spk, spans in solo.items()
    }


def collect_speaker_audio_windows(
    waveform: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
    *,
    window_s: float = 3.0,
    step_s: float = 1.5,
    min_window_s: float = 0.4,
    max_windows: int = 32,
) -> list[np.ndarray]:
    """Concatenate clean speaker speech spans and slice fixed-length windows.

    Args:
        waveform: 1D float32 mono waveform for the chunk/file.
        sample_rate: Waveform sample rate in Hz (16000).
        intervals: Clean ``(start_s, end_s)`` intervals relative to ``waveform``.
        window_s: Target sub-window duration in seconds. If ``<= 0``, returns a
            single concatenated clip (up to ``max_windows * 3`` seconds).
        step_s: Stride between consecutive sub-windows in seconds.
        min_window_s: Minimum audio duration required to emit a window.
        max_windows: Cap on windows per `(chunk, local_speaker)` to keep runtime
            bounded on very long chunks.
    """
    n_samples = len(waveform)
    pieces: list[np.ndarray] = []
    for st, et in intervals:
        i0 = max(0, min(n_samples, int(round(st * sample_rate))))
        i1 = max(0, min(n_samples, int(round(et * sample_rate))))
        if i1 > i0:
            pieces.append(waveform[i0:i1])
    if not pieces:
        return []

    concat = np.concatenate(pieces, axis=0)
    min_samples = max(400, int(round(min_window_s * sample_rate)))
    if len(concat) < min_samples:
        # Very short utterance: still emit if >= 0.1s so the speaker gets an embedding
        if len(concat) >= int(round(0.1 * sample_rate)):
            return [concat]
        return []

    if window_s <= 0.0:
        max_total = int(round(max(30.0, float(max_windows) * 3.0) * sample_rate))
        if len(concat) > max_total:
            # Uniformly sample across the concatenated speech
            starts = np.linspace(0, len(concat) - max_total, num=1, dtype=int)
            return [concat[starts[0] : starts[0] + max_total]]
        return [concat]

    win_samples = int(round(window_s * sample_rate))
    step_samples = max(1, int(round(step_s * sample_rate)))

    if len(concat) <= win_samples:
        return [concat]

    starts = list(range(0, len(concat) - win_samples + 1, step_samples))
    if not starts:
        starts = [0]
    tail_start = len(concat) - win_samples
    if (
        tail_start > starts[-1]
        and (len(concat) - (starts[-1] + win_samples)) >= min_samples
    ):
        starts.append(tail_start)

    if max_windows > 0 and len(starts) > max_windows:
        pick = np.linspace(0, len(starts) - 1, num=max_windows)
        starts = [starts[int(round(p))] for p in pick]

    return [concat[s : s + win_samples] for s in starts]
