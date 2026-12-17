#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM server for dots.scribe using the
# `dots_scribe_tm2s` vLLM general plugin (no vLLM source patching required).
#
# Usage:
#   MODEL_PATH=/path/to/dots.scribe bash scripts/serve_vllm.sh
#   MODEL_PATH=dots-studio/dots.scribe-fp8 bash scripts/serve_vllm.sh --dry-run
#
# Optional environment variables:
#   MODEL_PATH         Local checkpoint path or Hugging Face repo id (required)
#   SERVED_MODEL_NAME  OpenAI model id exposed by vLLM (default: dots-scribe)
#   HOST               Bind host (default: 127.0.0.1)
#   PORT               Bind port (default: 8000)
#   DTYPE              Model dtype (default: bfloat16)
#   TP_SIZE            Tensor parallel size (default: 1)
#   MAX_MODEL_LEN      Maximum context length (default: 40960)
#   GPU_MEM_UTIL       GPU memory utilization fraction (default: 0.90)
#   MAX_NUM_SEQS       Maximum concurrent sequences (default: 16)
#   TRUST_REMOTE_CODE  Set to 1 to opt in to `--trust-remote-code` (default: 0)
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH to a local dots.scribe directory or HF repo id}"
# Let the Python launcher own defaults, TM2S setup and plugin registration.
args=(--model-name-or-path "$MODEL_PATH")
[[ -n "${SERVED_MODEL_NAME:-}" ]] && args+=(--served-model-name "$SERVED_MODEL_NAME")
[[ -n "${HOST:-}" ]] && args+=(--host "$HOST")
[[ -n "${PORT:-}" ]] && args+=(--port "$PORT")
[[ -n "${DTYPE:-}" ]] && args+=(--dtype "$DTYPE")
[[ -n "${TP_SIZE:-}" ]] && args+=(--tensor-parallel-size "$TP_SIZE")
[[ -n "${MAX_MODEL_LEN:-}" ]] && args+=(--max-model-len "$MAX_MODEL_LEN")
[[ -n "${GPU_MEM_UTIL:-}" ]] && args+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
[[ -n "${MAX_NUM_SEQS:-}" ]] && args+=(--max-num-seqs "$MAX_NUM_SEQS")
[[ "${TRUST_REMOTE_CODE:-0}" == 1 ]] && args+=(--trust-remote-code)

if [[ "${1:-}" == --dry-run ]]; then
  args+=(--dry-run)
  shift
fi

exec python -m dots_scribe.serve_cli "${args[@]}" -- "$@"
