# dots.scribe Usage Guide

**English** | [简体中文](USAGE_zh.md) · [Back to README](../README.md)

- [Installation profiles](#installation-profiles)
- [Docker](#docker)
- [Audio length](#audio-length)
- [Transcription examples](#transcription-examples)
- [Hour-scale long audio](#hour-scale-long-audio)
- [Output reference](#output-reference)
- [`dots.scribe` CLI](#dotsscribe-cli)
- [`dots.scribe-serve` launcher](#dotsscribe-serve-launcher)
- [Running `vllm serve` manually](#running-vllm-serve-manually)
- [TM2S parity conditions](#tm2s-parity-conditions)
- [Python API](#python-api)
- [Evaluation](#evaluation)
- [Verification and tests](#verification-and-tests)
- [FAQ](#faq)
- [Limitations](#limitations)

## Installation profiles

| Profile | Command | GPU |
|---|---|---|
| vLLM serving | See [README → Quick Start](../README.md#quick-start) | Required |
| Client / CLI | `pip install -e ".[audio]"` | Not required |
| Hour-scale long audio | `pip install -e ".[long-audio]"` | Optional (CPU or GPU) |
| Transformers | `pip install -e ".[hf]" -c constraints/recommended.txt` | Recommended |
| Development | `pip install -e ".[dev]"` | Not required |

BF16 and FP8 use the same `dots.scribe-serve` defaults on **vLLM 0.32.0**. The launcher serves `dots-scribe` at `http://127.0.0.1:8000` on one GPU (TP 1), with a 40,960-token context, 90% GPU memory utilization and up to 16 sequences. It keeps compilation and CUDA Graphs enabled. Leave `--dtype` at `bfloat16` for both checkpoints. vLLM reads FP8 quantization from the checkpoint configuration.

The toolkit registers `dots_scribe_tm2s` through `vllm.general_plugins`. The launcher inserts two-second time markers and disables both multimodal processor caching and prefix caching to avoid timestamp drift.

Weights are published in the [dots.scribe Hugging Face collection](https://huggingface.co/collections/dots-studio/dotsscribe):

| Checkpoint | Download size | Local directory |
|---|---:|---|
| [BF16](https://huggingface.co/dots-studio/dots.scribe) | 63.5 GB | `./dots.scribe-bf16` |
| [FP8](https://huggingface.co/dots-studio/dots.scribe-fp8) | 34.5 GB | `./dots.scribe-fp8` |

## Docker

For Docker, use the matching vLLM image with the toolkit checkout and a downloaded checkpoint. The example mounts BF16. For FP8, change only the host directory to `$PWD/dots.scribe-fp8`.

```bash
docker run --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/dots.scribe-bf16:/models/dots-scribe:ro" \
  -v "$PWD:/workspace/dots-scribe:ro" \
  --entrypoint bash vllm/vllm-openai:v0.32.0-cu129 -lc '
    set -e
    build_dir=$(mktemp -d)
    cd /workspace/dots-scribe
    cp -R pyproject.toml README.md LICENSE src "$build_dir/"
    python -m pip install --no-deps "$build_dir"
    python -m pip install soundfile librosa
    dots.scribe-serve --model-name-or-path /models/dots-scribe --host 0.0.0.0
  '
```

The server listens on `0.0.0.0` inside the container, while `-p 127.0.0.1:8000:8000` publishes it on the host loopback interface only. Keep this binding unless you have your own authentication layer in front of the server.

## Audio length

**Up to 20 minutes per request by default.** For BF16 and FP8, `dots.scribe-serve` sets `VLLM_MAX_AUDIO_DECODE_DURATION_S=1200` and `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=50` unless you set them in the environment. The size limit applies to the converted file, normally a 16 kHz mono PCM16 WAV. Running [vLLM 0.32.0](https://docs.vllm.ai/en/v0.32.0/configuration/env_vars/) directly defaults to 600 seconds and 25 MiB. Changing `--max-model-len` alone leaves both checks in place.

BF16 and FP8 support 65,536 tokens (64K) in total. The default prompt and two-second TM2S markers add to the roughly 13 audio tokens per second. Leave room for the generated JSON as well. The estimates below reserve the client's maximum automatic output budget of 22,000 tokens and account for **context length only**.

| Context | Audio duration | Estimated input + reserved output |
|---|---:|---:|
| 40,960 (launcher default) | 21 min | 18,900 + 22,000 |
| 65,536 (model limit) | 48 min | 43,200 + 22,000 |

These estimates ignore media limits and GPU memory. Frequent speaker changes and overlap can exhaust the output budget earlier. For truncated results, try [`--long-audio`](#hour-scale-long-audio) with `--chunk-duration-s 300 --chunk-overlap-s 30`. See [Issue #1](https://github.com/studio-dots-ai/dots.scribe/issues/1) for the discussion of cross-chunk speaker alignment.

### FP8 20-minute example

We tested one 20-minute FP8 request on vLLM 0.32.0 with the launcher’s default media limits and `--max-model-len 40960`.

```bash
dots.scribe-serve --model-name-or-path ./dots.scribe-fp8
```

A 20-minute 16 kHz mono PCM16 WAV takes about 36.6 MiB. Our test used 18,022 input tokens including the default prompt and TM2S markers. With 22,000 tokens reserved for output, the request budget was 40,022 tokens. Monitor GPU memory when increasing clip length. If the transcript ends early or `finish_reason` is `length`, try shorter chunks.

## Transcription examples

```bash
# NIST RTTM for DER scoring
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav --format rttm -o sample.rttm

# Verify byte-identical greedy determinism across 2 runs
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav --repeat 2

# No server: local Hugging Face Transformers backend (Transformers profile)
dots.scribe --backend hf --model-name-or-path ./dots.scribe-bf16 --audio sample.wav --format text
```

```python
from dots_scribe import DotsScribeClient
from dots_scribe.hf_runtime import DotsScribeHF

client = DotsScribeClient(base_url="http://127.0.0.1:8000", model="dots-scribe")
results = client.transcribe_batch(["clip_1.wav", "clip_2.wav"], max_workers=4)

runtime = DotsScribeHF("./dots.scribe-bf16", device_map="auto", dtype="bfloat16")
print(runtime.transcribe("sample.wav").to_json(compact=True))
```

A runnable example is in [scripts/example_client.py](../scripts/example_client.py).

## Hour-scale long audio

[@PigeonDan1](https://github.com/PigeonDan1), a co-first author of dots.scribe, developed the original AHC + PLDA-VBx speaker stitching recipe and reported the tuning results in [PR #2](https://github.com/studio-dots-ai/dots.scribe/pull/2). The dots.scribe maintainers subsequently revised overlap handling, chunk boundaries and credential handling, and added regression tests.

> [!NOTE]
> Long-audio stitching is an experimental feature. Cross-chunk speaker alignment may introduce occasional speaker-count discrepancies, particularly for brief or overlapping utterances. For recordings within the supported context window, single-pass inference is recommended.

The experimental pipeline runs in four stages.

1. **Pause-aligned chunking**. By default, recordings up to 1,200 seconds run in one pass. For longer recordings, the planner looks for a low-energy pause within 15 seconds of the target. Each request stays within 1,200 seconds including overlap and trailing audio. With stock vLLM limits, set `--chunk-duration-s 600`. For targets above 1,200 seconds, check the [server limits and context budget](#audio-length).
2. **Per-chunk SA-ASR**: each chunk is transcribed and diarized by `dots.scribe` (concurrently across `--chunk-workers` when targeting a vLLM server).
3. **Clean single-speaker x-vectors**: overlapping speech intervals within each chunk are excluded, and a pure-PyTorch **WeSpeaker ResNet34-LM** (`pyannote/wespeaker-voxceleb-resnet34-LM`, 256-dim) extracts embeddings over 5 s clean speech sub-windows (`2.5 s` stride) without requiring `pyannote.audio` or `torchaudio`.
4. **Two-stage AHC + PLDA-VBx clustering**: embeddings are projected through pretrained PLDA parameters from `pyannote/speaker-diarization-community-1`, initialized with centroid-linkage Euclidean AHC (`ahc_threshold=0.65`), and refined via Variational Bayes clustering (`vbx_fa=0.22, vbx_fb=0.8, vbx_max_iters=20`) to converge automatically to global speaker identities (`speaker_0, speaker_1, ...` in chronological order).

> **Pretrained clustering weights:** `pyannote/wespeaker-voxceleb-resnet34-LM` is ungated (CC-BY-4.0). `pyannote/speaker-diarization-community-1` PLDA files (`plda/xvec_transform.npz`, `plda/plda.npz`) are gated CC-BY-4.0 on Hugging Face — accept the model terms once and provide `HF_TOKEN` through your secret manager, or pass a local directory via `--plda-model /path/to/plda`.

**Speaker identity and privacy**

- Embeddings use only intervals labeled as solo speech. By default, speakers with less than 0.5 s of solo speech get no embedding. Unmatched local IDs stay separate and may inflate the count. An explicit one-speaker limit assigns a single ID. Unsatisfiable count constraints raise an error. Context-only IDs discarded at a boundary do not count toward the output limit.
- Multi-chunk stitching emits a `UserWarning`. If simultaneous speakers in a chunk share a global ID, the warning flags the attribution for review. The cluster assignment is preserved. Overlap alone never splits a cluster.
- Chunk overlap defaults to zero. With overlap enabled, turns spanning the same boundary can be paired one-to-one if their text matches and their time intervals have at least 80% intersection over union. Matching global IDs take priority. If either side lacks an embedding, the pair selects a copy to keep without linking speaker identities. Wording changes, different segmentation and simultaneous identical words can still cause omissions or duplicates.
- Use authorized recordings. Chunks are written to a temporary directory and cleaned up on return or exception. The vLLM client sends audio to the configured server. Check its access and retention policies. Speaker embeddings stay local to the stitching process. Supply credentials through a secret manager and keep them out of command history and logs.
- For offline clustering, specify both `--embedding-model /path/to/model.safetensors` and `--plda-model /path/to/plda`. Fully offline inference also requires a local ASR model and backend.

```bash
# Install optional clustering dependencies (pure PyTorch + SciPy + huggingface-hub)
pip install -e ".[long-audio]"

# Transcribe a 2-hour recording against a running vLLM server (4 concurrent chunks)
dots.scribe --server http://127.0.0.1:8000 \
  --audio two_hour_meeting.wav \
  --long-audio \
  --chunk-workers 4 \
  --format text -o transcript.txt
```

```python
from dots_scribe import DotsScribeClient, LongAudioConfig

client = DotsScribeClient(base_url="http://127.0.0.1:8000", model="dots-scribe")
cfg = LongAudioConfig(
    chunk_duration_s=1200.0,
    max_workers=4,
    ahc_threshold=0.65,
    vbx_fa=0.22,
    vbx_fb=0.8,
)
result = client.transcribe_long("two_hour_meeting.wav", long_audio_config=cfg)
print(result.speaker_count, len(result.segments))
```

### Original stitching experiments

[@PigeonDan1](https://github.com/PigeonDan1) tuned the original recipe on 100 sessions (71.2 hours), including splits labeled Test. These historical tuning results predate the changes to overlap handling. Independent held-out evaluation of the updated implementation is pending.

**Full meetings** used approximately 10-minute dots.scribe chunk outputs for AMI, AliMeeting and AISHELL-4.

| Benchmark (Full Session) | Unstitched Chunks (`DER@0.25s↓`) | Stock Community-1 (`0.60 / 0.07 / 0.80`) | **Original tuning (`0.65 / 0.22 / 0.80`)** | Oracle Stitching Bound |
|---|---:|---:|---:|---:|
| **AMI Test** *(EN, 16 meetings, 12.5–47.8 m)* | 55.06% | 9.07% *(cpWER 12.35%)* | **9.07%** *(cpWER 12.31%, tcp@5s 12.93%, MAE 0.31)* | 8.98% *(cpWER 12.13%)* |
| **AliMeeting Test** *(ZH, 20 meetings, 29.4–34.8 m)* | 63.05% | 19.36% *(cpCER 40.56%)* | **5.47%** *(cpCER 16.67%, tcp@5s 16.91%, MAE 0.05)* | 4.57% *(cpCER 15.07%)* |
| **AISHELL-4 Test** *(ZH, 20 meetings, 36.3–39.6 m)* | 46.80% | 25.95% *(cpCER 49.73%)* | **5.73%** *(cpCER 15.52%, tcp@5s 16.04%, MAE 0.40)* | 4.34% *(cpCER 13.37%)* |

**Earnings21 measures stitching DER only.** End-to-end diarization error was not measured in this table. The 16 calls lasting at least 60 minutes are included in the 44 calls. The longest lasted 95.6 minutes.

| Benchmark (Full Session) | Unstitched Chunks (`Stitching DER@0.25s↓`) | Stock Community-1 (`0.60 / 0.07 / 0.80`) | **Original tuning (`0.65 / 0.22 / 0.80`)** | Oracle Stitching Bound |
|---|---:|---:|---:|---:|
| **Earnings21 All** *(EN, 44 calls, 18.3–95.6 m, 2–20 spk)* | 55.23% | 8.30% *(MAE 3.11)* | **2.32%** *(SpkAcc 63.6%, MAE 0.41)* | 0.00% |
| **Earnings21 ≥ 60 min** *(EN, 16 calls, 60.0–95.6 m)* | — | 8.91% *(MAE 5.31)* | **1.92%** *(SpkAcc 62.5%, MAE 0.50)* | 0.00% |

## Output reference

<div align="center">
  <img src="../assets/task_overview.png" alt="dots.scribe task overview" width="680" height="599">
</div>

| Field | Type | Description |
|---|---|---|
| `speaker_count` | `int` | Number of unique speakers |
| `segments[].speaker` | `str` | `speaker_0`, `speaker_1`, … numbered by first appearance |
| `segments[].start_s` / `end_s` | `float` | Segment start / end time in seconds |
| `segments[].text` | `str` | Verbatim transcript in the spoken language |

| `--format` | Output | Typical use |
|---|---|---|
| `compact-json` *(default)* | Canonical `{speaker_count, segments[]}` | Downstream pipelines |
| `json` | Adds `strict_json_ok`, `raw_text`, `duration_s`, `elapsed_s`, `finish_reason`, `model` | Debugging |
| `rttm` | NIST RTTM speaker turns | DER scoring |
| `srt` / `vtt` | Subtitles with `[speaker_N]` / `<v speaker_N>` tags | Video / web players |
| `text` | `[start - end] speaker: text` lines | Quick reading |

```text
# --format rttm
SPEAKER sample 1 0.420 2.760 <NA> <NA> speaker_0 <NA> <NA>
SPEAKER sample 1 2.850 2.610 <NA> <NA> speaker_1 <NA> <NA>

# --format srt
1
00:00:00,420 --> 00:00:03,180
[speaker_0] Good morning, everyone. Let's go through the release checklist.

# --format vtt
WEBVTT

00:00:00.420 --> 00:00:03.180
<v speaker_0>Good morning, everyone. Let's go through the release checklist.

# --format text
[0000.42 - 0003.18] speaker_0: Good morning, everyone. Let's go through the release checklist.
[0002.85 - 0005.46] speaker_1: Sounds good. All unit tests are green.
```

Default prompts live in [prompts/system_prompt.txt](../prompts/system_prompt.txt) and [prompts/user_prompt.txt](../prompts/user_prompt.txt); override them with `--system-prompt-file` / `--user-prompt-file`.

## `dots.scribe` CLI

| Flag | Default | Description |
|---|---|---|
| `--audio` | *(required)* | Input audio (`wav`, `flac`, `mp3`, `m4a`, `ogg`) |
| `--backend` | `vllm` | `vllm` (server) or `hf` (local Transformers) |
| `--server` | `http://127.0.0.1:8000` | Server URL (`vllm` backend) |
| `--model` | `dots-scribe` | Served model name (`vllm` backend) |
| `--api-key` | `$DOTS_SCRIBE_API_KEY` | Optional Bearer token (prefer the env var) |
| `--allow-insecure-http` | off | Allow Bearer credentials over plaintext HTTP to non-loopback hosts |
| `--model-name-or-path` | — | Checkpoint path or HF repo ID (required with `--backend hf`) |
| `--trust-remote-code` | off | Opt in to custom model code (`hf` backend) |
| `--dtype` / `--device-map` | `bfloat16` / `auto` | `hf` backend options |
| `--format` | `compact-json` | `compact-json`, `json`, `rttm`, `srt`, `vtt`, `text` |
| `--output`, `-o` | stdout | Output file |
| `--temperature` / `--top-p` | `0.0` / `1.0` | Sampling (greedy by default) |
| `--max-tokens` | auto | `min(22000, max(4096, int(duration_s * 18) + 2048))` |
| `--timeout` | `600.0` | HTTP timeout in seconds |
| `--repeat` | `1` | Run N greedy repeats and compare output hashes |
| `--system-prompt[-file]` / `--user-prompt[-file]` | built-in | Override prompts |
| `--long-audio` | off | Enable pause-aligned chunking and AHC + PLDA-VBx global speaker stitching |
| `--chunk-duration-s` / `--chunk-overlap-s` | `1200.0` / `0.0` | Target chunk length and optional boundary overlap (`--long-audio`) |
| `--chunk-workers` | `1` | Concurrent chunk requests for `--backend vllm --long-audio` |
| `--ahc-threshold` / `--vbx-fa` / `--vbx-fb` / `--vbx-max-iters` | `0.65` / `0.22` / `0.8` / `20` | Two-stage AHC + PLDA-VBx hyperparameters |
| `--num-speakers` / `--min-speakers` / `--max-speakers` | auto | Optional global speaker count constraints (`--long-audio`) |
| `--embedding-model` / `--plda-model` / `--embedding-device` | HF defaults / `auto` | WeSpeaker ResNet34-LM and PLDA paths or HF repo IDs |

The CLI returns `0` on success, `2` for non-strict JSON or incomplete long-audio chunks, and `3` when `--repeat` outputs differ.

## `dots.scribe-serve` launcher

| Flag | Default | Description |
|---|---|---|
| `--model-name-or-path` | *(required)* | Checkpoint directory or HF repo ID |
| `--served-model-name` | `dots-scribe` | Model ID exposed by the API |
| `--host` / `--port` | `127.0.0.1` / `8000` | Bind address |
| `--dtype` | `bfloat16` | Model dtype |
| `--tensor-parallel-size` | `1` | Tensor parallel size |
| `--max-model-len` | `40960` | Maximum context length |
| `--gpu-memory-utilization` | `0.90` | GPU memory fraction |
| `--max-num-seqs` | `16` | Maximum concurrent sequences |
| `--allowed-local-media-path` | — | Forwarded to vLLM |
| `--time-marker-interval-s` / `--time-marker-format` | `2.0` / `seconds` | Keep the trained defaults |
| `--trust-remote-code` | off | Opt in to forwarding `--trust-remote-code` |
| `--dry-run` | off | Print the resolved environment and command only |
| `-- <args>` | — | Extra flags forwarded to `vllm serve` |

The launcher always sets `VLLM_PLUGINS=dots_scribe_tm2s` (appended to any existing list) plus the TM2S environment variables, and adds `--mm-processor-cache-gb 0 --no-enable-prefix-caching`, `--limit-mm-per-prompt '{"audio": 1}'`, and `--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'`. `scripts/serve_vllm.sh` is an equivalent shell launcher configured via `MODEL_PATH`, `PORT`, `TP_SIZE`, and similar environment variables.

## Running `vllm serve` manually

Install `dots.scribe` into the same Python environment as vLLM (so the plugin entry point is registered), then:

```bash
export VLLM_MAX_AUDIO_DECODE_DURATION_S="${VLLM_MAX_AUDIO_DECODE_DURATION_S:-1200}"
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB="${VLLM_MAX_AUDIO_CLIP_FILESIZE_MB:-50}"
export VLLM_PLUGINS="dots_scribe_tm2s"
export DOTS_AUDIO_TIME_MARKER_INTERVAL_S="2.0"
export DOTS_AUDIO_TIME_MARKER_FORMAT="seconds"
export DOTS_AUDIO_PAD_HOP="0"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

vllm serve ./dots.scribe-bf16 \
  --served-model-name dots-scribe \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 40960 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 \
  --mm-processor-cache-gb 0 \
  --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"audio": 1}' \
  --compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'
```

> **⚠️ Caution:** **Never drop `--mm-processor-cache-gb 0 --no-enable-prefix-caching`.** Cached multimodal placeholders or prefix KV blocks can cause timestamp drift.

| Variable | Value | Purpose |
|---|---|---|
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | `1200` | Maximum decoded seconds per clip |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | `50` | Maximum file size per clip (MiB) |
| `VLLM_PLUGINS` | `dots_scribe_tm2s` | Load the dots.scribe vLLM plugin |
| `DOTS_AUDIO_TIME_MARKER_INTERVAL_S` | `2.0` | TM2S anchor interval; unset = stock vLLM behavior |
| `DOTS_AUDIO_TIME_MARKER_FORMAT` | `seconds` | Anchor text format |
| `DOTS_AUDIO_PAD_HOP` | `0` | Keep raw `len(waveform) // hop_length` mel frames |

## TM2S parity conditions

Audio encoder features are scattered **only** onto `<|audio_pad|>` positions, while the interleaved anchors are ordinary text embeddings. Exact training/serving parity under vLLM requires four runtime conditions, all handled by the `dots_scribe_tm2s` plugin and `dots.scribe-serve`:

1. **`DOTS_AUDIO_PAD_HOP=0`**: keep raw `len(waveform) // hop_length` mel frames, without zero-padding to a hop multiple.
2. **TM2S interleaving and the `placeholder.is_embed` mask**: anchors are inserted inside `<|audio_pad|>`, and audio embeddings go strictly onto `<|audio_pad|>` tokens.
3. **mRoPE span accounting**: pads and anchors up to `<|audio_end|>` are counted, so position IDs stay sequential and identical to Hugging Face `get_rope_index`.
4. **Caching disabled**: **`--mm-processor-cache-gb 0 --no-enable-prefix-caching`**, so every clip gets its own exact per-waveform TM2S positions.

## Python API

| Object | Key members |
|---|---|
| `DotsScribeClient(base_url, model, *, api_key, system_prompt, user_prompt, timeout_s, allow_insecure_http)` | `transcribe()`, `transcribe_batch(paths, max_workers=...)`, `transcribe_long(path, long_audio_config=...)`, `verify_determinism()` |
| `DotsScribeHF(model_name_or_path, *, device_map, dtype, attn_implementation, trust_remote_code, ...)` | `transcribe()`, `transcribe_long(path, long_audio_config=...)` |
| `LongAudioConfig`, `LongAudioTranscriber`, `stitch_chunk_results`, `plan_audio_chunks` | Hour-scale chunk planning, custom backend wrapping, and offline chunk stitching |
| `TranscriptionResult` | `speaker_count`, `segments`, `strict_json_ok`, …; `to_json()`, `to_rttm()`, `to_srt()`, `to_vtt()`, `to_text()` |

## Evaluation

| Metric | Tool | Input |
|---|---|---|
| `DER` | `pyannote.metrics` | `--format rttm` files |
| `cpWER` / `tcpWER` / `ORC-WER` | [MeetEval](https://github.com/fgnt/meeteval) | `segments[]` mapped to SegLST (`speaker`, `start_time`, `end_time`, `words`, `session_id`) |

## Verification and tests

```bash
# CPU-only: checks plugin loading, token layout, embed mask, and mRoPE parity vs Hugging Face
python scripts/verify_tm2s_parity.py --model-name-or-path ./dots.scribe-bf16

pytest -v
```

## FAQ

**"vLLM plugin 'dots_scribe_tm2s' is not registered"** — install `dots.scribe` into the same environment as vLLM (`pip install --no-deps -e .`); setting `PYTHONPATH` alone is not enough.

**Timestamps drift** — make sure the server runs with `--mm-processor-cache-gb 0 --no-enable-prefix-caching` and the TM2S environment variables. `dots.scribe-serve --model-name-or-path ./dots.scribe-bf16 --dry-run` prints what will be launched.

**FlashInfer sampler JIT errors** — run `export VLLM_USE_FLASHINFER_SAMPLER=0` before starting the server.

**Exit code 2** — For single-pass inference, inspect `raw_text` and `finish_reason` with `--format json`; if `finish_reason` is `length`, shorten the clip or increase `--max-tokens` only if the context has room. Multi-chunk stitching leaves `raw_text` empty; check stderr for the zero-based chunk index, time range and reason.

- For truncated or abnormally terminated long-audio chunks, or non-strict JSON with no recoverable segments, the SDK raises `IncompleteChunkError`. The CLI leaves the output file untouched. For `length`, increase `--max-tokens` within the context budget or reduce `--chunk-duration-s`.
- When non-strict JSON contains usable segments, the SDK warns and returns `strict_json_ok=False`. The CLI writes the recovered output and returns `2`. A valid empty transcript for a normally completed silent chunk is allowed.

**Exit code 3 with `--repeat`** — repeated greedy runs differed; confirm the server uses the launcher defaults.

**Maximum audio length** — the launcher defaults to 20 minutes and 50 MiB per clip. The [context budget](#audio-length) also limits the transcript. For longer recordings, review the [experimental long-audio recipe and stitching limitations](#hour-scale-long-audio).

**`--backend hf` fails with "requires optional HF dependencies"** — install the Transformers profile: `pip install -e ".[hf]" -c constraints/recommended.txt`.

## Limitations

- **Audio length**: for single-request limits and chunking guidance, see [Audio length](#audio-length).
- **Cross-chunk stitching** can split one speaker into several IDs or merge simultaneous voices. Review brief turns and reverberant recordings carefully.
- **Acoustic extremes**: heavy noise, severe clipping, or many similar voices talking at once may still cause speaker confusion or missed short interjections.
- **Privacy and consent**: obtain proper authorization and consent before transcribing recordings that contain personal data.
