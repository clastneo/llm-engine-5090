# bench — measurement harness for the Qwen3.8 engine

Every number in `BENCHMARKS.md` §1.24 comes from these scripts. They live in the repo so a claim can
be re-derived and reviewed instead of depending on whatever survived in `/opt` or `/tmp`.

```
bench5.py        headline edit_code / edit_jsonl tok/s, 5 alternating runs
spec_split.py    splits tok/s into draft length x acceptance x pass time
ab_wide.py       paired A/B of two arms that differ only by environment
case_sha.py      one case's token-stream hash, for attributing a change
e2e.py           engine-independent end-to-end tok/s, for cross-engine comparisons
prof_sum.py      per-kernel ms/pass from an nsys sqlite trace
prefill_sum.py   where a prefill goes, with ms per 1K prompt tokens
pass_timeline.py one decode pass as a collapsed kernel sequence
restart_router.sh  restart the bench router on :38900 (ab_wide.py needs one restart per arm)
profile_run.sh   nsys wrapper for one CLI generate (stops the router first)
yasakani_cases.json, prompts/   fixtures (see "Fixtures" below)
```

Run `python3 bench/<script> --help` for options. Data paths resolve relative to the script;
override with `LE5090_BENCH_DATA`, `LE5090_API`, `LE5090_MODEL`, `LE5090_RESTART_SCRIPT`.

## Protocol — why the guards exist

`nvidia-smi -lgc` is rejected on this GeForce + WSL ("Unknown Error"), so the GPU idles at ~550 MHz
and the first work after idle runs 4–5x slow. Two consequences that have both bitten this repo:

* **Absolute numbers need a clock gate.** Every harness warms until the SM clock reaches
  `CLOCK_TARGET` (2700 MHz) and records `min(clock before, clock after)` per run, flagging `COLD`
  below 2400 MHz. Without it the same suite read 1,065–1,247 tok/s (17 % spread); with it, 1–3 %.
* **Ratios need it too, not just absolutes.** The wide-vs-narrow B=8 comparison read 12 % while the
  chip was ramping and 3.1 % once every arm was warmed — same binary, same arms. `ab_wide.py`
  therefore alternates A,B,A,B and scores the median of per-pair ratios.

Outside GPU clients (ComfyUI, Wallpaper Engine) add up to 2.6x wander on their own. Quiet box or
paired arms; a single measurement minutes apart from its comparison is not evidence.

## Guards that stop a measurement from lying

| guard | caught in practice |
| :--- | :--- |
| `TRUNC` (stop at `max_tokens`) | a truncated stream scored as a model failure; `code_ctx` needs ~8 K output tokens and is always truncated at its 4,096 cap |
| `COLD` (clock floor) | everything above |
| `sha_ok` vs `expected_sha` | a stale fixture entry, not a model regression (below) |
| per-run output hash | an unjustified bit-identity claim: matching `tok/step` counts do **not** imply matching streams, a hash does |
| arm pairing keyed by pair index | a failed arm silently shifting every later pair |
| ablation forwarded | see Fixtures |

## Fixtures

`yasakani_cases.json` holds three cases; `edit_code` and `edit_jsonl` carry `expected` text and are
gated on it.

* `expected` carries a **trailing newline** that a generation stopped by EOS cannot emit, so the
  comparator strips both sides. A raw compare can never pass, and a raw-similarity number next to an
  exact verdict is meaningless.
* `edit_jsonl.expected_sha` equals `sha256(text)[:16]`. `edit_code.expected_sha`
  (`2b186838b625ca18`) matches its recorded text under no natural encoding (raw / stripped / CRLF /
  sha1 / md5 / blake2b), i.e. it is stale. Scripts report it as `sha_ok 0/5` and deliberately do not
  gate on it — rewriting it to agree with observed output would turn an independent check into a
  tautology.
* `jsonl_orders_8k` has no `expected`: throughput only.

## Serving-config traps

Benchmarking through a hand-written `--route` is not equivalent to the shipped route: it replaces
the built-in route table, which (a) drops the Fisher-LDA ablation — a different model, same speed,
different token stream, `exact` fails 0/5 — and (b) removes every other model (`routes: 1`). Use
`LE5090_QWEN38_CTX=<n>` to tune the KV reservation instead; the KV cache is sized for the whole ctx
up front (~20 KiB/token, 6.18 GiB at 262144 vs 2.19 GiB at 65536) and on WSL2 it shares VRAM with the
Windows desktop.

A CLI `generate` run does not load the ablation, which is why traces captured that way read slightly
below the router's tok/s. Kernel shapes are unaffected.

## Ports

The benchmark router runs on **:38900**, deliberately away from production. `:8765` belongs to the
llama-swap broker (`C:\dev\self_custom_llm\START-ROUTER.cmd`) whose backends start at 18100, so
benchmarking on 8765 would make the two configurations mutually exclusive. Override with
`PORT=` for `restart_router.sh` and `LE5090_API=` for the Python harnesses.

## Not here

Build output and the rsync+build helper are environment-specific (`zig build`, then
`restart_router.sh` with `BIN=` pointing at `zig-out/bin/llm-engine-5090`). `prof_sum.py` expects a
trace captured with `nsys profile -t cuda --cuda-graph-trace=node` and exported to sqlite; its
docstring has the exact command.
