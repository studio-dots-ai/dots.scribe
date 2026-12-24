# dots.scribe-mini · BF16

[Hugging Face (current BF16)](https://huggingface.co/dots-studio/dots.scribe-mini) · [ModelScope (earlier BF16)](https://modelscope.ai/models/dots-studio/dots.scribe-mini) · [Results](#results) · [中文快速开始](../README_zh.md#mini)

The benchmark results below use the Hugging Face checkpoint.

Mini transcribes a single recording locally, including speaker labels and start and end times in seconds. Mini is based on [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B). We distilled knowledge from [dots.scribe 30B](https://huggingface.co/dots-studio/dots.scribe) into Mini, then trained it using the same reinforcement learning approach as the 30B model. The full BF16 checkpoint includes the audio encoder and contains approximately 2.35 billion parameters (4.70 GB).

If you have an older local copy, download the weights from `main` again and pass `--model ./dots.scribe-mini` to use the updated directory.

`model.safetensors` SHA-256 · `519dff27b7201d603511f6ff4b0147b9ada6efac99f99fed66ba0f10db73cb82`

## Run locally

Use a separate Python 3.12 environment for Mini. Its Transformers dependency differs from the 30B vLLM environment. Run these commands from the repository root.

```bash
python3.12 -m venv .venv-mini
source .venv-mini/bin/activate
python -m pip install -e '.[mini]'
dots.scribe-mini meeting.wav --device cpu --output transcript.json
```

- CPU inference uses FP32. Allow about 9.4 GB for the weights alone, plus memory for loading, audio features and decoding. Start with a short clip.
- For a BF16-capable NVIDIA GPU, use `--device cuda` with a CUDA build of PyTorch.
- By default the CLI downloads the model from Hugging Face. Pass `--model ./dots.scribe-mini` to use a local copy. Omit `--output` to print JSON.
- The CLI runs in one pass. The prompt, audio, two-second time markers and output share 81,920 tokens. The Transformers command defaults to 22,000 output tokens. Shorten the input if it exceeds the context or available memory. A truncated generation raises an error.

```python
from dots_scribe.mini import transcribe

result = transcribe("meeting.wav", device="cpu")
print(result.to_json(compact=True))
print(result.to_srt())
```

The Python function loads the model on each call. It uses greedy decoding with a compact JSON grammar and repetition control scoped to text loops and duplicate segments. Speaker labels are local to each recording. Check timestamps, speaker counts and overlapping speech before relying on the transcript.

## Offline vLLM

For a single recording on an NVIDIA GPU, install the separate vLLM 0.35.0 environment. The 30B server plugin handles a different architecture. Mini needs its own audio slots interleaved with two-second markers.

```bash
python3.12 -m venv .venv-mini-vllm
source .venv-mini-vllm/bin/activate
python -m pip install -e '.[mini-vllm]'
VLLM_WORKER_MULTIPROC_METHOD=spawn python -m dots_scribe.mini_vllm meeting.wav --output transcript.json
```

Use a dedicated process for this command. It temporarily adapts the Qwen3-ASR audio placeholder expansion in that process and uses one greedy sequence with XGrammar and AntiRep. It accepts `--model` and `--max-new-tokens`. The model and KV cache must fit within the configured GPU memory budget.

### Segment length (20 minutes recommended, up to 40 minutes supported)

The offline vLLM command above supports up to **40 minutes in one pass** with its default settings, but **we recommend 20-minute segments** because 40-minute evaluation is still incomplete across diverse audio domains. In a separate BF16 evaluation with XGrammar and AntiRep, all 12 standard meetings lasting 31–40 minutes finished without truncation and the speaker count matched the reference in 11 of 12 meetings; however, very long recordings with extended silences or dense speech may still repeat, stop early, or exhaust the output budget.

| Recording length | Encoder cache setting | Default output budget | Status |
| --- | --- | ---: | --- |
| Up to 20 minutes | vLLM default | 22,000 tokens | **Recommended** |
| 20–40 minutes | `max_num_batched_tokens=40960` | 44,000 tokens | Up to 40 min (evaluation ongoing) |

At 13 audio tokens per second, 40 minutes require 31,200 audio tokens. With the two-second time markers and prompt, the input takes about 36,000 tokens. That leaves room for the default output budget in the 81,920-token context. An explicit `--max-new-tokens` overrides the output budget.

The 81,920-token context and available GPU memory limit the usable duration. Fast speech, frequent speaker changes, or long quiet stretches can cause repetition, early stopping, or token-limit truncation. Always check that the final turns cover the end of the conversation, and split into 20-minute segments if needed. This example applies to offline Mini inference. The 30B server and the hosted FP8 demo have separate limits.

## Results

All values are percentages. Lower cpWER/cpCER and DER are better. Higher overlap F1 and sustained overlap recall (SOR) are better.

| Evaluation | Model | cpWER/cpCER ↓ | DER@0.25s ↓ | Overlap F1 ↑ | SOR@0.6s ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Six splits | dots.scribe-mini | 14.88 | **6.26** | **77.10** | 81.42 |
| Six splits | dots.scribe 30B | **14.31** | 6.28 | 76.00 | **84.57** |
| Six splits | MOSS-Transcribe-Diarize | 15.62 | 9.44 | 61.26 | 60.76 |
| Six splits | Nemotron 3.5 Transcribe | 29.10 | 12.58 | 67.97 | 63.45 |
| NOTSOFAR-1 | dots.scribe-mini | 24.67 | 6.26 | **87.20** | **93.02** |
| NOTSOFAR-1 | dots.scribe 30B | **22.50** | **5.43** | 85.19 | 91.90 |
| NOTSOFAR-1 | MOSS-Transcribe-Diarize | 28.20 | 11.09 | 66.57 | 57.48 |
| NOTSOFAR-1 | Nemotron 3.5 Transcribe | 25.68 | 6.67 | 81.48 | 85.41 |

The first four rows are unweighted averages across short and long splits of AMI, AliMeeting and AISHELL-4 (2,359 clips). We use cpWER for English and cpCER for Mandarin. NOTSOFAR-1 uses pooled single-channel blind evaluation over 160 English sessions. SOR measures the share of overlap events lasting at least 600 ms with at least 50% coverage.

**DER scoring.** The six meeting splits use `final600`, which normalizes pauses within single-speaker spans at a 600 ms threshold. NOTSOFAR-1 uses the unmodified official reference. Both evaluations include overlapping speech and use a ±250 ms collar around reference boundaries.

Mini scores come from the BF16 vLLM evaluation with XGrammar JSON constraints and AntiRep. The local Transformers example can produce different results. The 30B scores come from the original dots.scribe evaluation. For [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) at revision `9d8cd6b7`, we used untimed speaker turns for cpWER/cpCER and the built-in Sortformer for diarization and overlap. The table above reports untimed transcription error. The overview uses the time-constrained scores below.

MOSS-Transcribe-Diarize (0.9B) results come from Tables 2 and 3 of the [dots.scribe technical report](dots_scribe_technical_report.pdf). We averaged the six displayed per-split scores and rounded half up to two decimals. Rounding can affect the last digit. The 30B cpWER/cpCER here follows the original head-to-head comparison (14.31%, versus 14.30% in Table 2). For Nemotron the untimed six-split score is 29.10%. Table 2 instead uses CTC-backfilled timestamps in its main rows.

### Time-constrained transcription

The [overview chart](../assets/benchmark_overview.png) uses tcpWER for English and tcpCER for Mandarin. We rescored the same 2,359 Mini predictions with MeetEval 0.4.3 and a five-second collar. Each split pools errors over its own reference length. The macro average gives equal weight to each split.

| Mini evaluation | Recordings | cpWER/cpCER ↓ | tcpWER/tcpCER@5s ↓ |
| --- | ---: | ---: | ---: |
| AMI Short | 602 | 13.27% | 13.62% |
| AliMeeting Short | 737 | 17.84% | 18.09% |
| AISHELL-4 Short | 824 | 15.03% | 15.18% |
| AMI Long | 56 | 12.35% | 12.92% |
| AliMeeting Long | 60 | 15.71% | 15.91% |
| AISHELL-4 Long | 80 | 15.09% | 15.66% |
| **Six-split macro** | **2,359** | **14.88%** | **15.23%** |
| **NOTSOFAR-1 blind** | **160** | **24.67%** | **25.56%** |

For Nemotron, the overview uses the timestamped CTC output on the six bilingual splits. Its NOTSOFAR-1 output has no timestamps, so we leave that tcpWER entry unscored.
