<div align="center">

<img src="assets/logo.png" alt="dots.scribe" width="300" height="65">

<p><a href="https://studio.dots.ai/"><img src="assets/dots_studio.png" alt="by dots studio" width="137" height="28"></a></p>

<h3>Solving the Cocktail Party: Multi-Speaker ASR &amp; Diarization</h3>

<p><b>dots.scribe-mini</b> · <a href="#mini-speech-cpp">Up to <b>20 minutes</b> with speech.cpp</a> · <a href="#mini-40min">Up to <b>40 minutes</b> with offline vLLM</a></p>

<p><a href="https://huggingface.co/dots-studio/dots.scribe-mini"><img src="https://img.shields.io/badge/dots.scribe--mini-BF16-624AFF.svg" alt="dots.scribe-mini BF16"></a> <a href="https://huggingface.co/dots-studio/dots.scribe"><img src="https://img.shields.io/badge/dots.scribe-30B_BF16-007868.svg" alt="dots.scribe 30B BF16"></a> <a href="https://huggingface.co/dots-studio/dots.scribe-fp8"><img src="https://img.shields.io/badge/dots.scribe--fp8-30B_FP8-0072B2.svg" alt="dots.scribe-fp8 30B FP8"></a></p>

<p><a href="https://huggingface.co/collections/dots-studio/dotsscribe"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-dots.scribe_Collection-FFD21E.svg" alt="Hugging Face Collection"></a> <a href="https://modelscope.ai/models/dots-studio/dots.scribe-mini"><img src="https://img.shields.io/badge/ModelScope-Mini_BF16_%28earlier%29-624AFF.svg" alt="ModelScope Mini BF16 (earlier checkpoint)"></a> <a href="https://modelscope.ai/models/dots-studio/dots.scribe"><img src="https://img.shields.io/badge/ModelScope-30B_BF16-624AFF.svg" alt="ModelScope BF16"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License: Apache-2.0"></a></p>

<p><img src="https://img.shields.io/badge/Python-3.10--3.14-3776AB.svg" alt="Python 3.10-3.14"> <img src="https://img.shields.io/badge/vLLM_Mini-0.35.0-624AFF.svg" alt="vLLM Mini 0.35.0"> <img src="https://img.shields.io/badge/vLLM_30B-0.32.0-orange.svg" alt="vLLM 30B 0.32.0"> <img src="https://img.shields.io/badge/Output-JSON_%7C_RTTM_%7C_SRT_%7C_VTT-brightgreen.svg" alt="Output: JSON, RTTM, SRT, VTT"></p>

<p><a href="https://huggingface.co/spaces/dots-studio/dots-scribe"><img src="https://img.shields.io/badge/%F0%9F%A4%97_HF_Space-Try_FP8-FFD21E.svg" alt="Try FP8 on Hugging Face Spaces"></a> <a href="https://studio-dots-ai.github.io/dots.scribe/"><img src="https://img.shields.io/badge/Demo-9_Examples-6D48C7.svg" alt="Interactive demo"></a> <a href="https://arxiv.org/pdf/2612.37240"><img src="https://img.shields.io/badge/arXiv-2612.37240-B31B1B.svg" alt="arXiv:2612.37240"></a></p>

**[Benchmarks](#benchmarks)** · **[Quick Start](#quick-start)** · **[Output](#output)** · **[How TM2S Works](#how-tm2s-works)** · **[Docs](docs/USAGE.md)** · **[Technical Report](https://arxiv.org/pdf/2612.37240)**

<p><b>English</b> | <a href="README_zh.md">简体中文</a></p>

</div>

> **CHiME-8 NOTSOFAR-1** · Mini recalled **93.02%** of sustained overlap events. The 30B model achieved **91.90%** recall with **5.43% DER**. [Benchmark overview](#benchmarks) · [Mini results](#mini-benchmarks)

## Latest Update

> [!IMPORTANT]
> **We recommend 20-minute segments for long recordings.** [speech.cpp](#mini-speech-cpp) accepts up to 20 minutes per call. [Offline vLLM](#mini-40min) supports up to 40 minutes without extra flags, but evaluation at that length is still incomplete.

- **2026-12-24** · **Run dots.scribe-mini locally on Metal or CPU** with the [speech.cpp integration branch](https://github.com/nemoramo/speech.cpp/tree/dots-scribe-mini-tm2s). Transcribe up to **20 minutes** per call with speaker labels and segment timestamps. [Get started](#mini-speech-cpp)
- **2026-12-23** · **[dots.scribe-mini (BF16)](https://huggingface.co/dots-studio/dots.scribe-mini) is now available.** Mini is based on [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B). We distilled knowledge from [dots.scribe 30B](https://huggingface.co/dots-studio/dots.scribe) into Mini, then trained it using the same reinforcement learning approach as the 30B model. Mini averaged **14.88% cpWER/cpCER** and **6.26% DER** across six meeting splits. [Compare with 30B, MOSS and Nemotron 3.5](#mini-benchmarks)
- **2026-12-22** · Released the [dots.scribe Technical Report](https://arxiv.org/pdf/2612.37240) (`arXiv:2612.37240`), covering interleaved decimal temporal alignment (TM2S), dual-track synthetic multi-party data generation, 64K-context SFT + GSPO-token post-training, and full evaluations across bilingual meetings, CHiME-8 NOTSOFAR-1, open-domain OOD conversations, and single-speaker ASR.
- **2026-12-21** · The experimental [long-audio recipe](docs/USAGE.md#hour-scale-long-audio) now checks for incomplete chunks, reconciles brief turns at overlapping chunk boundaries, and applies speaker limits to the final transcript.

## Benchmarks

![Unified End-to-End Benchmark Overview with dots.scribe 30B and Mini across six meeting splits and NOTSOFAR-1](assets/benchmark_overview.png)

| Evaluation | Model | tcp@5s ↓ | DER@0.25s ↓ | SOR@0.6s ↑ |
| --- | --- | ---: | ---: | ---: |
| Six bilingual splits | dots.scribe 30B | **14.62%** | 6.28% | **84.57%** |
| Six bilingual splits | dots.scribe-mini | 15.23% | **6.26%** | 81.42% |
| NOTSOFAR-1 | dots.scribe 30B | **23.25%** | **5.43%** | 91.90% |
| NOTSOFAR-1 | dots.scribe-mini | 25.56% | 6.26% | **93.02%** |

Mini scores use **vLLM BF16 + XGrammar + AntiRep**. The six splits cover short and long meetings from AMI, AliMeeting and AISHELL-4 (2,359 clips). NOTSOFAR-1 covers 160 blind single-channel sessions. `tcp@5s` scores words in English and characters in Mandarin with a 5-second time constraint. Sustained overlap recall (SOR) counts overlap events lasting at least 600 ms with at least 50% coverage.

**DER scoring.** The six meeting splits use `final600`, which normalizes pauses within single-speaker spans at a 600 ms threshold. NOTSOFAR-1 uses the unmodified official reference. Both evaluations include overlapping speech and use a ±250 ms collar around reference boundaries.

## Overview

**dots.scribe** transcribes simultaneous speakers as separate turns with overlapping timestamps. Each JSON segment includes who spoke, when and what they said. Choose **Mini** (Qwen3-ASR-1.7B) for a smaller local model or **30B** (Qwen3-Omni MoE Thinker) for lower transcription error on the meeting benchmarks above.

<div align="center">
  <img src="assets/demo_en.gif" alt="dots.scribe: who spoke, when, and what" width="420" height="420">
</div>

> 🤗 **[Try FP8 on Hugging Face Spaces](https://huggingface.co/spaces/dots-studio/dots-scribe)** · Play five English and Mandarin meeting clips with synchronized transcripts. Only live transcription of your own audio (up to 3 minutes) uses ZeroGPU quota.
>
> 🎧 **[Explore all nine examples](https://studio-dots-ai.github.io/dots.scribe/)** · Listen to eight meeting excerpts and a scene from *Crows and Sparrows*. Select a turn to hear it and see which speakers overlap.

- 🎙️ **30B overlap detection** keeps simultaneous turns separate (**91.90%** sustained overlap recall on CHiME-8 NOTSOFAR-1; **84.57%** across 6 meeting splits), covering Chinese, English, Cantonese, and code-switching in one pass.
- ⏱️ **TM2S temporal grounding**: plain-text second anchors inside the audio token span give dense time references across long windows.
- 🧾 **Strict JSON, many formats**: a validated `{speaker_count, segments[]}` contract with built-in `RTTM`, `SRT`, and `VTT` exporters.
- 🚀 **30B serving** uses the same vLLM `0.32.0` launcher with TM2S for BF16 and FP8. A standalone Transformers backend is also available.

## Quick Start

<a id="mini"></a>

### dots.scribe-mini

Use the [current BF16 checkpoint on Hugging Face](https://huggingface.co/dots-studio/dots.scribe-mini) to reproduce the Mini benchmarks or convert to GGUF. [ModelScope hosts an earlier checkpoint](https://modelscope.ai/models/dots-studio/dots.scribe-mini).

<a id="mini-speech-cpp"></a>

#### speech.cpp · Metal / CPU

[Build speech.cpp and convert Mini to GGUF](docs/MINI.md#speech-cpp) once. Then run this command from the speech.cpp directory with a WAV file of up to **20 minutes**. On macOS the default build uses Metal. Add `--device cpu` to run on CPU.

```bash
./build/speech asr ./dots.scribe-mini-Q8_0.gguf --speakers --timestamps --format json meeting.wav
```

The C++ runtime uses `json-antirep` by default. Each call starts a new timeline and a new set of speaker labels.

#### Transformers

The Transformers and offline vLLM entry points enable **XGrammar** for JSON structure and **AntiRep** for repetition control by default. No extra flags are needed.

From the repository root, use a separate Python 3.12 environment. The first run downloads 4.70 GB of weights. Audio stays local.

```bash
python3.12 -m venv .venv-mini
source .venv-mini/bin/activate
python -m pip install -e '.[mini]'
dots.scribe-mini meeting.wav --device cpu --output transcript.json
```

Use `--device cuda` on a BF16-capable NVIDIA GPU. Mini runs directly in Transformers and shares 81,920 tokens across input and output. [Inference guide](docs/MINI.md)

<a id="mini-40min"></a>

#### Offline vLLM inference for Mini

Use a separate Python 3.12 environment with the Mini vLLM dependencies. This path uses BF16, TM2S, XGrammar and AntiRep.

```bash
python3.12 -m venv .venv-mini-vllm
source .venv-mini-vllm/bin/activate
python -m pip install -e '.[mini-vllm]'
VLLM_WORKER_MULTIPROC_METHOD=spawn python -m dots_scribe.mini_vllm meeting.wav --output transcript.json
```

**Supports up to 40 minutes in one pass (20-minute segments recommended).** Recordings up to 20 minutes use the 22,000-token output budget and are the recommended unit while 40-minute evaluation is still being expanded. For recordings over 20 minutes, the offline vLLM command automatically expands the audio cache and raises the default output budget to 44,000 tokens; dense speech or long quiet stretches can still hit output limits or degrade stability, so split into 20-minute segments when needed.

### dots.scribe 30B · BF16 / FP8

> [!IMPORTANT]
> **Up to 20 minutes per request by default.** `dots.scribe-serve` sets limits of 1,200 seconds and 50 MiB per clip for BF16 and FP8. We tested [20 minutes in one FP8 request](docs/USAGE.md#fp8-20-minute-example). For longer recordings, try experimental [`--long-audio` stitching](docs/USAGE.md#hour-scale-long-audio) and see [Issue #1](https://github.com/studio-dots-ai/dots.scribe/issues/1).
>
> BF16 and FP8 support **64K (65,536) tokens** shared by the prompt, audio, time markers and transcript. With 22,000 tokens reserved for output, the [context budget](docs/USAGE.md#audio-length) alone allows roughly 48 minutes at 64K. The launcher defaults to 40,960 tokens.

**1. Install**

Use Python 3.12 and a compatible Linux GPU for the CUDA 12.9 serving example. The client supports Python 3.10–3.14.

```bash
git clone https://github.com/studio-dots-ai/dots.scribe.git dots-scribe
cd dots-scribe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints/recommended.txt \
  --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  "vllm==0.32.0+cu129" "torch==2.13.0+cu129" ".[vllm]"
```

Client-only, Transformers, Docker, and development setups: see [docs/USAGE.md](docs/USAGE.md#installation-profiles).

**2. Launch the server**

BF16 and FP8 use the same `dots.scribe-serve` defaults on **vLLM 0.32.0**. The launcher serves `dots-scribe` at `http://127.0.0.1:8000` on one GPU (TP 1), with a 40,960-token context, 90% GPU memory utilization and up to 16 sequences. It keeps compilation and CUDA Graphs enabled. Leave `--dtype` at `bfloat16` for both checkpoints. vLLM reads FP8 quantization from the checkpoint configuration.

Choose a checkpoint from the [dots.scribe collection](https://huggingface.co/collections/dots-studio/dotsscribe). Use the Hugging Face repository IDs below with `hf download`.

<div align="center">

| Precision | Model repository | Download size | Local directory | Notes |
|:---:|:---:|:---:|:---:|:---:|
| FP8 | [dots-studio/dots.scribe-fp8](https://huggingface.co/dots-studio/dots.scribe-fp8) | 34.5 GB | `./dots.scribe-fp8` | Requires a GPU with blockwise FP8 support |
| BF16 | [dots-studio/dots.scribe](https://huggingface.co/dots-studio/dots.scribe)<br>[ModelScope](https://modelscope.ai/models/dots-studio/dots.scribe) | 63.5 GB | `./dots.scribe-bf16` | Original fine-tuned precision. |

</div>

**FP8**

```bash
hf download dots-studio/dots.scribe-fp8 --local-dir ./dots.scribe-fp8
dots.scribe-serve --model-name-or-path ./dots.scribe-fp8
```

**BF16**

```bash
hf download dots-studio/dots.scribe --local-dir ./dots.scribe-bf16
dots.scribe-serve --model-name-or-path ./dots.scribe-bf16
```

> **⚠️ Important:** **If you call `vllm serve` directly, always pass `--mm-processor-cache-gb 0 --no-enable-prefix-caching`**, otherwise timestamps can drift. `dots.scribe-serve` adds both automatically. See [Running `vllm serve` manually](docs/USAGE.md#running-vllm-serve-manually).

**3. Transcribe:**

In a second terminal, activate the same environment and replace `sample.wav` with your audio file. The client uses the training prompts and greedy decoding by default.

Only send audio to a server authorized to process it.

```bash
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav                          # strict JSON
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav --format srt -o out.srt  # subtitles
```

```python
from dots_scribe import DotsScribeClient

client = DotsScribeClient(base_url="http://127.0.0.1:8000", model="dots-scribe")
result = client.transcribe("sample.wav")
print(result.to_text())  # also: to_json(), to_rttm(), to_srt(), to_vtt()
```

Jing Peng ([@PigeonDan1](https://github.com/PigeonDan1)), a co-first author of dots.scribe, developed the optional [long-audio speaker stitching recipe](docs/USAGE.md#hour-scale-long-audio) in [PR #2](https://github.com/studio-dots-ai/dots.scribe/pull/2).

> [!NOTE]
> Long-audio stitching is an experimental feature. Cross-chunk speaker alignment may introduce occasional speaker-count discrepancies, particularly for brief or overlapping utterances. For recordings within the supported context window, single-pass inference is recommended.

No GPU server? Run locally with Hugging Face Transformers (`python -m pip install ".[hf]" -c constraints/recommended.txt`):

```bash
dots.scribe --backend hf --model-name-or-path ./dots.scribe-bf16 --audio sample.wav --format text
```

## Output

```json
{
  "speaker_count": 2,
  "segments": [
    {
      "speaker": "speaker_0",
      "start_s": 0.42,
      "end_s": 3.18,
      "text": "Good morning, everyone. Let's go through the release checklist."
    },
    {
      "speaker": "speaker_1",
      "start_s": 2.85,
      "end_s": 5.46,
      "text": "Sounds good. All unit tests are green."
    }
  ]
}
```

> **💡 Tip:** The two segments overlap (`2.85 s – 3.18 s`) because both people talk at once; dots.scribe keeps both instead of trimming the overlap away.

Switch formats with `--format compact-json | json | rttm | srt | vtt | text`. Field definitions and examples: [docs/USAGE.md](docs/USAGE.md#output-reference).

<a id="mini-benchmarks"></a>

## Mini, 30B, MOSS and Nemotron 3.5 Transcribe

![dots.scribe-mini, dots.scribe 30B, MOSS-Transcribe-Diarize, Nemotron 3.5 Transcribe](assets/benchmark_mini.png)

This comparison uses untimed cpWER/cpCER for transcription. On 160 blind single-channel NOTSOFAR-1 sessions, Mini had the highest sustained overlap recall (93.02%). dots.scribe 30B had the lowest cpWER (22.50%) and DER (5.43%).

Mini used **vLLM BF16 + XGrammar + AntiRep**. Across six meeting splits, macro DER was **6.26%** for Mini and **9.44%** for MOSS-Transcribe-Diarize. Nemotron used untimed turns for cpWER/cpCER and its native Sortformer for diarization and overlap. [Results and evaluation setup](docs/MINI.md#results)

## How TM2S Works

dots.scribe is trained with **TM2S** (2-second interleaved time markers): integer second anchors (`"0"`, `"2"`, `"4"`, …) are interleaved inside the `<|audio_pad|>` span at exact frame offsets, anchoring audio tokens to wall-clock time. Audio features go only to `<|audio_pad|>` positions; the anchors are ordinary text tokens.

<div align="center">
  <img src="assets/tm2s_architecture.png" alt="TM2S: 2-second interleaved time markers" width="860" height="484">
</div>

The four runtime conditions for exact training/serving parity are listed in [docs/USAGE.md](docs/USAGE.md#tm2s-parity-conditions).

## Citation

```bibtex
@misc{ma2026dotsscribetechnicalreport,
  title         = {dots.scribe Technical Report},
  author        = {Yufeng Ma and Jing Peng and Junfeng Tian and Da Zheng and Bohan Li and Hankun Wang and Shi Lian and Changtao Li and Chiyang Zeng and Yun Xing and Yun Tian and La Mi and Hongye Luan and Colin Zhang and Shuai Wang and Kai Yu},
  year          = {2026},
  eprint        = {2612.37240},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/pdf/2612.37240}
}
```

## License

Source code is released under the [Apache License 2.0](LICENSE); model weights are distributed separately under the terms on their model cards. Third-party attributions for optional long-audio clustering components are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). dots.scribe builds on the [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) architecture, Hugging Face [Transformers](https://github.com/huggingface/transformers), and [vLLM](https://github.com/vllm-project/vllm), and is an independent project not affiliated with or endorsed by the Qwen team or the vLLM project. Please obtain proper consent before transcribing recordings that contain personal data.
