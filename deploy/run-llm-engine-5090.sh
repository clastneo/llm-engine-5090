#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-18105}"
KV="${2:-q4}"
CTX="${3:-262144}"
MODEL_NAME="${4:-qwen38-engine5090}"
ABLATION="${5:-}"
MODEL_DIR="${6:-${LLM_ENGINE_MODEL_DIR:-/opt/models/qwen38-27b-nvfp4}}"
MODE="${7:-auto}"

export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

EXTRA_ARGS=()
if [ -n "$ABLATION" ] && [ -f "$ABLATION" ]; then
  EXTRA_ARGS+=(--ablation "$ABLATION")
fi
if [ "$MODE" != "auto" ]; then
  EXTRA_ARGS+=(--mode "$MODE")
fi

echo "$$" > "/tmp/llm_engine_5090_${PORT}.pid"
exec /opt/llm-engine-5090/zig-out/bin/llm-engine-5090 serve "$MODEL_DIR" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --kv "$KV" \
  --ctx "$CTX" \
  --temp 0.7 \
  --top-p 0.95 \
  --top-k 20 \
  --model-name "$MODEL_NAME" \
  "${EXTRA_ARGS[@]}"
