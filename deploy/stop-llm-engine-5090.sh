#!/usr/bin/env bash
PORT="${1:-}"
PIDFILE="/tmp/llm_engine_5090_${PORT}.pid"
PID=""
if [ -n "$PORT" ] && [ -f "$PIDFILE" ]; then
  PID="$(cat "$PIDFILE" 2>/dev/null || true)"
fi
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  kill -TERM "$PID" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.3
  done
  kill -0 "$PID" 2>/dev/null && kill -KILL "$PID" 2>/dev/null || true
  rm -f "$PIDFILE"
  sleep 1
  exit 0
fi
if [ -n "$PORT" ]; then
  pkill -TERM -f "llm-engine-5090 serve.*--port ${PORT}(\$|[[:space:]])" 2>/dev/null || true
fi
exit 0
