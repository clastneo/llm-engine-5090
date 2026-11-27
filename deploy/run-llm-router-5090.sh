#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-8765}"
IDLE_UNLOAD="${2:-1800}"
PRELOAD="${3:-inkling-2-mini}"
LOG_FILE="${4:-}"

if [ -n "$LOG_FILE" ]; then
  exec >"$LOG_FILE" 2>&1
fi

export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

BIN_SRC="/opt/llm-engine-5090/zig-out/bin/llm-engine-5090"
BIN_RUN="/tmp/llm-engine-5090-router-${PORT}"
cp -f "$BIN_SRC" "$BIN_RUN"
chmod +x "$BIN_RUN"

EXTRA_ARGS=()
if [ -n "$PRELOAD" ] && [ "$PRELOAD" != "none" ]; then
  EXTRA_ARGS+=(--preload "$PRELOAD")
fi

echo "$$" > "/tmp/llm_router_5090_${PORT}.pid"
exec "$BIN_RUN" router \
  --host 0.0.0.0 \
  --port "$PORT" \
  --idle-unload "$IDLE_UNLOAD" \
  "${EXTRA_ARGS[@]}"
