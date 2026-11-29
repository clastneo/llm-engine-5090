#!/usr/bin/env python3
"""5-run A/B of the edit benchmarks on the live router (:38900, LE5090_API overrides).

Data paths resolve relative to this file (override with LE5090_BENCH_DATA), so the harness runs both
from the repo and from a deployed copy.

Protocol, and why each guard exists (see BENCHMARKS.md 1.24):

  clock gate   `nvidia-smi -lgc` is rejected on this GeForce + WSL, the chip idles at ~550 MHz and
               the first work after idle runs 4-5x slow. So: warm until SM clock >= CLOCK_TARGET,
               and sample the clock BEFORE and AFTER every run, reporting the minimum and flagging
               COLD below CLOCK_MIN. A single after-the-fact sample would miss a run that started
               cold and warmed up while executing.

  exact        Compared after stripping leading/trailing whitespace on BOTH sides. `expected` in the
               case file carries a trailing newline that a generation stopped by EOS cannot emit, so
               a raw compare can never pass for edit_code. `sim` is computed on the same stripped
               text, otherwise it reports 0.999975 next to exact=True and looks like a contradiction.

  expected_sha Recorded in the case file, but for edit_code it matches the recorded text under no
               natural encoding (sha256 of raw / stripped / CRLF variants) while edit_jsonl's does
               match sha256(raw)[:16]. It is therefore REPORTED (sha_ok) but not gated on, so a stale
               fixture entry stays visible instead of silently turning a pass into a fail.

  TRUNC        A run that stops at max_tokens is measuring a truncated stream. Flagged, and its
               exact verdict is not counted as a model failure.

Usage: bench5.py [-n 5] [--no-cache-clear] [--model NAME] [--api URL]
"""
import argparse
import difflib
import hashlib
import json
import os
import statistics
import subprocess
import time
import urllib.request

HERE = os.environ.get("LE5090_BENCH_DATA") or os.path.dirname(os.path.realpath(__file__))
API = os.environ.get("LE5090_API", "http://127.0.0.1:38900/v1")
CLOCK_TARGET = 2700
CLOCK_MIN = 2400


def gpu_clock():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def post(path, payload, timeout=1800, attempts=3):
    data = json.dumps(payload).encode()
    last = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(API + path, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # transient WSL/uvm stalls have been observed under load
            last = e
            time.sleep(2 * (i + 1))
    raise last


def warm_until(model, target=CLOCK_TARGET, budget_s=120):
    t0, n = time.time(), 0
    while time.time() - t0 < budget_s:
        if gpu_clock() >= target:
            return gpu_clock(), n
        n += 1
        post("/chat/completions", {"model": model,
                                   "messages": [{"role": "user", "content": "Count slowly from 1 to 40."}],
                                   "max_tokens": 320, "temperature": 0.0,
                                   "reasoning_effort": "none"})
    return gpu_clock(), n


def norm(s):
    return (s or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--no-cache-clear", action="store_true")
    ap.add_argument("--model", default=os.environ.get("LE5090_MODEL", "qwen3.8-27b"))
    a = ap.parse_args()

    cases = {c["name"]: c for c in json.load(open(os.path.join(HERE, "yasakani_cases.json"), encoding="utf-8"))}
    names = ("edit_code", "edit_jsonl")

    print(f"clock before warm-up: {gpu_clock()} MHz")
    c, n = warm_until(a.model)
    print(f"warm-up: {n} request(s) -> {c} MHz")

    results = {nm: [] for nm in names}
    for run in range(a.n):
        for nm in names:
            case = cases[nm]
            if not a.no_cache_clear:
                try:
                    post("/router/cache/clear", {}, timeout=120)
                except Exception:
                    pass
            c0 = gpu_clock()
            d = post("/chat/completions", {"model": a.model, "messages": case["messages"],
                                           "max_tokens": case["max_new"], "temperature": 0.0,
                                           "reasoning_effort": "none"})
            c1 = gpu_clock()
            tm, u = d.get("timings", {}), d.get("usage", {})
            text = norm((d.get("choices") or [{}])[0].get("message", {}).get("content"))
            exp = norm(case.get("expected"))
            gen = u.get("completion_tokens", 0)
            exact = bool(exp) and text == exp
            sim = difflib.SequenceMatcher(None, text, exp).ratio() if exp else 0.0
            sha = hashlib.sha256(text.encode()).hexdigest()[:16]
            want = case.get("expected_sha")
            trunc = d.get("choices", [{}])[0].get("finish_reason") == "length"
            cold = min(c0, c1) < CLOCK_MIN
            flags = "".join(["TRUNC " if trunc else "", "COLD " if cold else ""]).strip()
            results[nm].append({"tps": tm.get("decode_tps", 0.0), "prefill": tm.get("prefill_ms", 0.0),
                                "exact": exact, "gen": gen, "sha": sha,
                                "sha_ok": (want == sha), "trunc": trunc, "cold": cold})
            print(f"run{run+1} {nm}: decode={tm.get('decode_tps', 0):.1f} tok/s "
                  f"prefill={tm.get('prefill_ms', 0):.0f}ms gen={gen} "
                  f"exact={exact} sim={sim:.6f} clk={c0}->{c1} "
                  f"sha={sha} sha_ok={want == sha} {flags}", flush=True)

    print("\n=== summary (%d runs) ===" % a.n)
    for nm, rs in results.items():
        tps = [r["tps"] for r in rs]
        scored = [r for r in rs if not r["trunc"]]
        ok = sum(r["exact"] for r in scored)
        print(f"{nm}: decode mean={statistics.mean(tps):.1f} median={statistics.median(tps):.1f} "
              f"min={min(tps):.1f} max={max(tps):.1f}"
              f" | prefill mean={statistics.mean(r['prefill'] for r in rs):.0f}ms"
              f" | exact {ok}/{len(scored)}"
              f" | sha_ok {sum(r['sha_ok'] for r in rs)}/{len(rs)}"
              f" | trunc {sum(r['trunc'] for r in rs)} cold {sum(r['cold'] for r in rs)}")
        print(f"    distinct output hashes: {len({r['sha'] for r in rs})} {sorted({r['sha'] for r in rs})}")


if __name__ == "__main__":
    main()
