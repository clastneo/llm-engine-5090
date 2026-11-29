#!/usr/bin/env python3
"""End-to-end comparison probe: same prompt, greedy, wall-clock tok/s.

Engine-independent, so it works against llm-engine-5090, YASAKANI or anything else that speaks
OpenAI chat completions: it uses only `usage.completion_tokens` and wall time, and prints the server's
own `timings` when present without relying on them (their meaning differs per engine — llama.cpp
reports decode-only).

tok/s here is END-TO-END (prompt processing + decode), so it is lower than the decode-only figure
bench5.py reports. Use it to compare engines; use bench5.py to track our own decode kernel.

Each server wants a different "do not think" switch, and getting it wrong invalidates the comparison
(YASAKANI thinks by default, which nearly doubles completion_tokens and halves effective tok/s):

  llm-engine-5090 : --extra '{"reasoning_effort":"none"}'
  YASAKANI        : --extra '{"chat_template_kwargs":{"enable_thinking":false}}'
                    (it answers HTTP 400 to reasoning_effort)

A server bound to 127.0.0.1 on Windows is not reachable from WSL, so run this with a Windows python in
that case and point LE5090_CASES at the case file.

Usage: e2e.py <api_base> <case> [-n 3] [--model NAME] [--extra JSON]
"""
import argparse
import difflib
import json
import os
import statistics
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.environ.get("LE5090_CASES") or os.path.join(HERE, "yasakani_cases.json")


def post(base, path, payload, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("case")
    ap.add_argument("-n", type=int, default=3)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()

    case = {c["name"]: c for c in json.load(open(CASES, encoding="utf-8"))}[a.case]
    exp = (case.get("expected") or "").strip()
    runs = []
    for i in range(a.n):
        payload = {"model": a.model, "messages": case["messages"],
                   "max_tokens": case["max_new"], "temperature": 0.0}
        payload.update(json.loads(a.extra))
        t0 = time.time()
        d = post(a.base, "/chat/completions", payload)
        wall = time.time() - t0
        usage = d.get("usage", {})
        gen = usage.get("completion_tokens", 0)
        reas = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        choice = (d.get("choices") or [{}])[0]
        text = (choice.get("message", {}).get("content") or "").strip()
        sim = difflib.SequenceMatcher(None, text, exp).ratio() if exp else 0.0
        tm = d.get("timings") or {}
        trunc = choice.get("finish_reason") == "length"
        runs.append((gen / wall if wall else 0.0, gen, text == exp, sim, wall, reas, trunc))
        print(f"  run{i+1}: gen={gen} (reason={reas}) wall={wall:.2f}s {gen/wall:.1f} tok/s "
              f"decl_tps={tm.get('predicted_per_second', 0):.0f} "
              f"prompt_tps={tm.get('prompt_per_second', 0):.0f} "
              f"exact={text == exp} sim={sim:.4f}{'  TRUNC' if trunc else ''}", flush=True)
    tps = [r[0] for r in runs]
    print(f"{a.case}: median {statistics.median(tps):.1f} tok/s "
          f"(min {min(tps):.1f} max {max(tps):.1f}) | exact {sum(r[2] for r in runs)}/{len(runs)} "
          f"| sim {statistics.median(r[3] for r in runs):.4f} "
          f"| reason_tok {statistics.median(r[5] for r in runs):.0f} "
          f"| trunc {sum(r[6] for r in runs)}")


if __name__ == "__main__":
    main()
