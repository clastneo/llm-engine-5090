#!/usr/bin/env bash
# Restart the benchmark router with the freshly built binary. Used by ab_wide.py, which needs one
# router restart per arm, and handy on its own after `zig build`.
#
# The default port is 38900, not 8765: 8765 belongs to the llama-swap production broker
# (C:\dev\self_custom_llm\START-ROUTER.cmd) and its backends live at 18100+. Benchmarking on the
# production port means the two can never run at the same time.
#
# Every setting is overridable from the environment, and the child inherits the whole environment on
# purpose: LE5090_QWEN38_CTX / LE5090_WIDE_MINB / LE5090_SHAPE_LOG are the experiment knobs.
#
#   PORT=38900 BIN=/opt/llm-engine-5090/zig-out/bin/llm-engine-5090
#   PRELOAD=qwen3.8-27b IDLE=1800 ./restart_router.sh
set -uo pipefail

PORT="${PORT:-38900}"
BIN="${BIN:-/opt/llm-engine-5090/zig-out/bin/llm-engine-5090}"
RUNBIN="${RUNBIN:-/tmp/llm-engine-5090-router-$PORT}"
LOG="${LOG:-/var/log/llm_router_$PORT.log}"
PRELOAD="${PRELOAD:-qwen3.8-27b}"
IDLE="${IDLE:-1800}"
MODEL="${LE5090_MODEL:-qwen3.8-27b}"
PATTERN="llm-engine-5090-router-$PORT router"

if [ ! -x "$BIN" ]; then
  echo "restart_router: no binary at $BIN (set BIN=...)" >&2
  exit 1
fi

for p in $(pgrep -f "$PATTERN"); do kill "$p" 2>/dev/null; done
for i in $(seq 1 20); do
  pgrep -f "$PATTERN" >/dev/null || break
  sleep 2
done
for p in $(pgrep -f "$PATTERN"); do kill -9 "$p" 2>/dev/null; done
sleep 3

cp -f "$BIN" "$RUNBIN"
setsid nohup "$RUNBIN" router --host 0.0.0.0 --port "$PORT" \
  --idle-unload "$IDLE" --preload "$PRELOAD" \
  > "$LOG" 2>&1 < /dev/null &

for i in $(seq 1 60); do
  curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 2
done

# /health answers before the weights are resident, so wait for a real generation before returning.
for i in $(seq 1 60); do
  if curl -s -m 180 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8,\"temperature\":0.0,\"reasoning_effort\":\"none\"}" \
      | grep -q decode_ms; then
    break
  fi
  sleep 3
done

curl -s -m 5 "http://127.0.0.1:$PORT/health"; echo
grep -E "Loaded 64L|runtime_vram" "$LOG" | tail -2
nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null
