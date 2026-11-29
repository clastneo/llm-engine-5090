#!/usr/bin/env bash
# nsys-profile one CLI `generate` run and export sqlite, for bench/prefill_sum.py or bench/prof_sum.py.
#
# The router holds ~20 GiB, so it is stopped first; restart it afterwards with
# `LE5090_QWEN38_CTX=65536 ./bench/restart_router.sh`.
#
# The CLI does NOT load the ablation sidecar, so absolute tok/s sits slightly below the router's;
# kernel shapes and bandwidth conclusions are unaffected.
#
#   PROMPT=bench/prompts/long_a.txt TOKENS=8 CTX=32768 OUT=/tmp/prof_prefill ./bench/profile_run.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BIN="${BIN:-/opt/llm-engine-5090/zig-out/bin/llm-engine-5090}"
MODEL="${MODEL:-/opt/models/qwen38-27b-nvfp4}"
PROMPT="${PROMPT:-$HERE/prompts/long_a.txt}"
TOKENS="${TOKENS:-8}"
CTX="${CTX:-32768}"
KV="${KV:-q4}"
OUT="${OUT:-/tmp/prof_run}"

export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

pkill -f 'llm-engine-5090-router-8765' 2>/dev/null
sleep 5

rm -f "$OUT.nsys-rep" "$OUT.sqlite"
nsys profile -o "$OUT" --force-overwrite true -t cuda --cuda-graph-trace=node \
  "$BIN" generate "$MODEL" --prompt-file "$PROMPT" --kv "$KV" --ctx "$CTX" \
  --max-tokens "$TOKENS" --effort none 2>&1 | grep -E "llm-engine-5090-generate" || true

nsys export --type sqlite --force-overwrite true -o "$OUT.sqlite" "$OUT.nsys-rep" >/dev/null 2>&1
echo "sqlite: $OUT.sqlite"
