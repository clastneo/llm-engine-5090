#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-18080}"
IDLE_UNLOAD="${2:-900}"
PRELOAD="${3:-}"

export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

EXTRA_ARGS=()
if [ -n "$PRELOAD" ]; then
  EXTRA_ARGS+=(--preload "$PRELOAD")
fi

echo "$$" > "/tmp/llm_router_5090_${PORT}.pid"
exec /opt/llm-engine-5090/zig-out/bin/llm-engine-5090 router \
  --host 0.0.0.0 \
  --port "$PORT" \
  --idle-unload "$IDLE_UNLOAD" \
  "${EXTRA_ARGS[@]}"
