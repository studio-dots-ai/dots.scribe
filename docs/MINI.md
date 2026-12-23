# dots.scribe-mini

[Model and weights](https://huggingface.co/dots-studio/dots.scribe-mini) · [Results](#results) · [中文快速开始](../README_zh.md#mini)

Mini transcribes a single recording locally, including speaker labels and start and end times in seconds. It is derived from [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B). The full BF16 checkpoint includes the audio encoder and contains approximately 2.35 billion parameters (4.70 GB).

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
- The CLI runs in one pass. The prompt, audio, two-second time markers and output share 81,920 tokens. The default output budget is 22,000 tokens. Shorten the input if it exceeds the context or available memory. A truncated generation raises an error.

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

## Results

All values are percentages. Lower cpWER/cpCER and DER are better. Higher overlap F1 and sustained overlap recall (SOR) are better.

| Evaluation | Model | cpWER/cpCER ↓ | DER@0.25s ↓ | Overlap F1 ↑ | SOR@0.6s ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Six splits | dots.scribe-mini | 15.01 | **6.17** | **78.25** | 84.22 |
| Six splits | dots.scribe 30B | **14.31** | 6.28 | 76.00 | **84.57** |
| Six splits | MOSS-Transcribe-Diarize | 15.62 | 9.44 | 61.26 | 60.76 |
| Six splits | Nemotron 3.5 Transcribe | 29.10 | 12.58 | 67.97 | 63.45 |
| NOTSOFAR-1 | dots.scribe-mini | 25.20 | 6.99 | **86.90** | **93.10** |
| NOTSOFAR-1 | dots.scribe 30B | **22.50** | **5.43** | 85.19 | 91.90 |
| NOTSOFAR-1 | MOSS-Transcribe-Diarize | 28.20 | 11.09 | 66.57 | 57.48 |
| NOTSOFAR-1 | Nemotron 3.5 Transcribe | 25.68 | 6.67 | 81.48 | 85.41 |

The first four rows are unweighted averages across short and long splits of AMI, AliMeeting and AISHELL-4 (2,359 clips). We use cpWER for English and cpCER for Mandarin. NOTSOFAR-1 uses pooled single-channel blind evaluation over 160 English sessions. SOR measures the share of overlap events lasting at least 600 ms with at least 50% coverage.

**DER scoring.** The six meeting splits use `final600`, which normalizes pauses within single-speaker spans at a 600 ms threshold. NOTSOFAR-1 uses the unmodified official reference. Both evaluations include overlapping speech and use a ±250 ms collar around reference boundaries.

Mini scores come from the BF16 vLLM evaluation with XGrammar JSON constraints and AntiRep. The local Transformers example can produce different results. The 30B scores come from the original dots.scribe evaluation. For [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) at revision `9d8cd6b7`, we used untimed speaker turns for cpWER/cpCER and the built-in Sortformer for diarization and overlap. The table reports no time-constrained WER.

MOSS-Transcribe-Diarize (0.9B) results come from Tables 2 and 3 of the [dots.scribe technical report](dots_scribe_technical_report.pdf). We averaged the six displayed per-split scores and rounded half up to two decimals. Rounding can affect the last digit. The 30B cpWER/cpCER here follows the original head-to-head comparison (14.31%, versus 14.30% in Table 2). For Nemotron the untimed six-split score is 29.10%. Table 2 instead uses CTC-backfilled timestamps in its main rows.
