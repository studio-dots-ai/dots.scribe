"""Audio loading, resampling, and base64 WAV serialization utilities."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000
DEFAULT_AUDIO_DURATION_S = 1200


def load_audio_mono_16k(
    audio_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int, float]:
    """Decode an audio file into float32 mono PCM at `target_sr` Hz.

    Returns:
        `(waveform_float32, sample_rate, duration_s)`
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            wav = _resample(wav, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
    except Exception:
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError(
                f"Failed to decode {path.name} with soundfile; install librosa "
                "(`pip install 'dots.scribe[audio]'`) to support compressed audio formats."
            ) from exc
        wav, sr = librosa.load(str(path), sr=target_sr, mono=True)
        wav = np.asarray(wav, dtype=np.float32)

    wav = np.asarray(wav, dtype=np.float32)
    duration_s = float(len(wav)) / float(sr) if sr > 0 else 0.0
    return wav, sr, duration_s


def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    try:
        import librosa

        return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except ImportError:
        # Lightweight linear fallback when librosa is not installed.
        ratio = float(target_sr) / float(orig_sr)
        new_len = max(1, int(round(len(wav) * ratio)))
        x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)


def encode_audio_to_wav_data_uri(
    audio_path: str | Path,
    *,
    normalize_16k_mono: bool = True,
) -> tuple[str, float]:
    """Encode an audio file as a `data:audio/wav;base64,...` URI and return `(uri, duration_s)`."""
    path = Path(audio_path)
    if not normalize_16k_mono and path.suffix.lower() == ".wav":
        info = sf.info(str(path))
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:audio/wav;base64,{b64}", float(info.duration)

    wav, sr, duration_s = load_audio_mono_16k(path)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}", duration_s
