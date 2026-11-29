#!/usr/bin/env python3
"""Split decode tok/s into its three factors: draft length x acceptance x pass time.

For each workload it reports, per run:
  drafts/step  = spec_drafted / spec_steps      (how many candidate tokens were proposed)
  accept       = spec_accepted / spec_drafted   (how many of them survived exact match)
  tok/step     = mtp_avg                        (what was actually emitted per verify pass)
  pass_ms      = decode_ms / spec_steps         (cost of one pass)
  smclk        = min(SM clock before, after) in MHz

tok/s = tok_per_step * 1000 / pass_ms, so a tok/s regression is always one of:
  fewer drafts proposed, lower acceptance, or a slower pass.

Guards (see BENCHMARKS.md 1.24):
  CLOCK   `nvidia-smi -lgc` is rejected on this GeForce + WSL; the chip idles at ~550 MHz and the
          first work after idle runs 4-5x slow. Warm up until the SM clock reaches CLOCK_TARGET, and
          record min(clock before, clock after) per run - an after-only sample would miss a run that
          started cold and warmed up while executing. Rows below CLOCK_MIN are flagged COLD.
  TRUNC   A run that stops at max_tokens measures a truncated stream and is flagged.
  sha_ok  Only meaningful for the yasakani cases, which record expected_sha. For edit_code that field
          is stale (it matches the recorded text under no natural encoding), so it is reported and
          never gated on - the text comparison is authoritative.

`code_ctx` asks for three complete modules back and is capped at 4,096 tokens, so it is always TRUNC:
the pass decomposition is valid, the task never completes.

Usage: spec_split.py [-n RUNS] [--no-warmup] [--model NAME]
"""
import argparse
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
WARM_TOKENS = 320


def gpu_clock():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def post(path, payload, timeout=1800):
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def warm_until(model, target=CLOCK_TARGET, budget_s=120):
    t0 = time.time()
    n = 0
    while time.time() - t0 < budget_s:
        c = gpu_clock()
        if c >= target:
            return c, n
        n += 1
        post("/chat/completions", {"model": model,
                                   "messages": [{"role": "user", "content": "Count slowly from 1 to 40."}],
                                   "max_tokens": WARM_TOKENS, "temperature": 0.0,
                                   "reasoning_effort": "none"})
    return gpu_clock(), n


def load_cases():
    raw = {c["name"]: c for c in json.load(open(os.path.join(HERE, "yasakani_cases.json"), encoding="utf-8"))}
    cases = [("edit_code(copy)", raw["edit_code"]["messages"], raw["edit_code"]["max_new"],
              raw["edit_code"].get("expected_sha"))]
    for name, path, mt in (("code_free", "code_refactor.txt", 900),
                           ("code_ctx", "code_ctx.txt", 4096),
                           ("long_prefill", "long_a.txt", 32),
                           ("natural", "natural.txt", 400)):
        txt = open(os.path.join(HERE, "prompts", path), encoding="utf-8").read()
        cases.append((name, [{"role": "user", "content": txt}], mt, None))
    return cases


def run(model, messages, max_new, want_sha):
    try:
        post("/router/cache/clear", {})
    except Exception:
        pass
    c0 = gpu_clock()
    d = post("/chat/completions", {"model": model, "messages": messages,
                                   "max_tokens": max_new, "temperature": 0.0,
                                   "reasoning_effort": "none"})
    c1 = gpu_clock()
    tm, u = d.get("timings", {}), d.get("usage", {})
    steps = tm.get("spec_steps", 0)
    drafted = tm.get("spec_drafted", 0)
    accepted = tm.get("spec_accepted", 0)
    content = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    sha = hashlib.sha256(content.strip().encode()).hexdigest()[:16]
    return {
        "sha": sha,
        "sha_ok": (sha == want_sha) if want_sha else None,
        "trunc": (d.get("choices") or [{}])[0].get("finish_reason") == "length",
        "gen": u.get("completion_tokens", 0),
        "prefill": tm.get("prefill_ms", 0.0),
        "tps": tm.get("decode_tps", 0.0),
        "steps": steps,
        "drafts_per_step": drafted / steps if steps else 0.0,
        "accept": accepted / drafted if drafted else 0.0,
        "tok_per_step": tm.get("mtp_avg", 0.0),
        "pass_ms": tm.get("decode_ms", 0.0) / steps if steps else 0.0,
        "smclk": min(c0, c1),
    }


HDR = (f"{'case':<18}{'gen':>6}{'steps':>7}{'draft/st':>10}{'accept':>9}"
       f"{'tok/st':>8}{'pass_ms':>9}{'tok/s':>9}{'pf_ms':>8}{'smclk':>7}{'sha':>24}  flag")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=3)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--model", default=os.environ.get("LE5090_MODEL", "qwen3.8-27b"))
    a = ap.parse_args()

    cases = load_cases()
    print(f"clock before warm-up: {gpu_clock()} MHz")
    if not a.no_warmup:
        c, n = warm_until(a.model)
        print(f"warm-up: {n} request(s) -> {c} MHz")
    print(HDR)
    summary = {}
    for name, messages, max_new, want_sha in cases:
        runs = []
        for i in range(a.n + 1):  # first run is warm-up only
            r = run(a.model, messages, max_new, want_sha)
            if i == 0:
                continue
            runs.append(r)
            flags = ""
            if r["smclk"] < CLOCK_MIN:
                flags += "COLD "
            if r["trunc"]:
                flags += "TRUNC "
            if r["sha_ok"] is False:
                flags += "SHA "
            sha_txt = r["sha"] + ("(ok)" if r["sha_ok"] else "" if r["sha_ok"] is None else "(STALE)")
            print(f"{name if i == 1 else '':<18}{r['gen']:>6}{r['steps']:>7}"
                  f"{r['drafts_per_step']:>10.2f}{r['accept']:>9.3f}{r['tok_per_step']:>8.2f}"
                  f"{r['pass_ms']:>9.1f}{r['tps']:>9.1f}{r['prefill']:>8.0f}{r['smclk']:>7}"
                  f"{sha_txt:>24}  {flags}", flush=True)
        summary[name] = {k: statistics.median(r[k] for r in runs)
                         for k in ("drafts_per_step", "accept", "tok_per_step", "pass_ms", "tps", "prefill")}
        summary[name]["shas"] = {r["sha"] for r in runs}
        summary[name]["cold"] = sum(1 for r in runs if r["smclk"] < CLOCK_MIN)
        summary[name]["trunc"] = sum(1 for r in runs if r["trunc"])

    print("\n=== median of %d runs ===" % a.n)
    print(f"{'case':<18}{'draft/st':>10}{'accept':>9}{'tok/st':>8}{'pass_ms':>9}{'tok/s':>9}{'pf_ms':>8}{'sha':>24}")
    for name, s in summary.items():
        note = ""
        if s["cold"]:
            note += f"  [{s['cold']} COLD]"
        if s["trunc"]:
            note += f"  [{s['trunc']} TRUNC]"
        print(f"{name:<18}{s['drafts_per_step']:>10.2f}{s['accept']:>9.3f}"
              f"{s['tok_per_step']:>8.2f}{s['pass_ms']:>9.1f}{s['tps']:>9.1f}{s['prefill']:>8.0f}"
              f"{','.join(sorted(s['shas'])):>24}{note}")


if __name__ == "__main__":
    main()
