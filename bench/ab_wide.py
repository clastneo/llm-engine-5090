#!/usr/bin/env python3
"""Interleaved A/B harness for engine-level experiments.

Environment reality on this box:
  - `nvidia-smi -lgc` is unavailable (GeForce + WSL), so the GPU idles at ~550 MHz and the first
    work after idle runs 4-5x slow.
  - Outside GPU clients (ComfyUI, Wallpaper Engine) can make a single measurement wander by 2.6x.
  - Therefore: never compare two arms measured minutes apart. Alternate A,B,A,B,... and score the
    median of per-pair ratios, which cancels both clock ramp and contention drift.

Correctness guards:
  - Every arm is warmed to CLOCK_TARGET before measuring. This is not optional: the wide-vs-narrow
    B=8 ratio itself read 12% while the chip ramped and 3.1% once gated, same binary and arms.
  - A pair only contributes a ratio if BOTH arms produced a measurement (pairs are keyed by pair
    index, not list position, so a failed arm cannot shift the pairing).
  - Every arm reports a hash of the generated text. Two arms claimed bit-identical must print the
    same hash - equal token/step counts alone do NOT prove the streams match.

Arms differ only by environment variables, so the same binary is restarted per arm; anything the
restart script inherits (LE5090_QWEN38_CTX, ...) applies to every arm unless the arm overrides it.

Usage: ab_wide.py --arm "A:" --arm "B:LE5090_WIDE_MINB=2" --pairs 3 [--case code_free]
       LE5090_WIDE_MINB=2 means "B, with that var set to 2"; the comma separates several vars.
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
RESTART = os.environ.get("LE5090_RESTART_SCRIPT", os.path.join(HERE, "restart_router.sh"))
MODEL = os.environ.get("LE5090_MODEL", "qwen3.8-27b")
CLOCK_TARGET = 2700
CLOCK_MIN = 2400


def post(path, payload, timeout=1800):
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gpu_clock():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def parse_arm(spec):
    name, _, envs = spec.partition(":")
    env = dict(os.environ)
    for kv in filter(None, envs.split(",")):
        k, _, v = kv.partition("=")
        env[k.strip()] = v.strip()
    return name, env


def case_payload(name):
    p = os.path.join(HERE, "prompts")
    if name == "code_free":
        return [{"role": "user", "content": open(os.path.join(p, "code_refactor.txt"), encoding="utf-8").read()}], 900
    if name == "code_ctx":
        return [{"role": "user", "content": open(os.path.join(p, "code_ctx.txt"), encoding="utf-8").read()}], 4096
    if name == "natural":
        return [{"role": "user", "content": open(os.path.join(p, "natural.txt"), encoding="utf-8").read()}], 400
    raw = {c["name"]: c for c in json.load(open(os.path.join(HERE, "yasakani_cases.json"), encoding="utf-8"))}
    c = raw[name]
    return c["messages"], c["max_new"]


def warm_until(target=CLOCK_TARGET, budget_s=120):
    """The load-time poke only proves the weights are resident; on its own it leaves the chip
    ramping up from ~550 MHz."""
    t0 = time.time()
    while time.time() - t0 < budget_s:
        if gpu_clock() >= target:
            return gpu_clock()
        post("/chat/completions", {"model": MODEL,
                                   "messages": [{"role": "user", "content": "Count slowly from 1 to 40."}],
                                   "max_tokens": 320, "temperature": 0.0, "reasoning_effort": "none"})
    return gpu_clock()


def restart_with(env):
    subprocess.run(["bash", RESTART], env=env, capture_output=True, timeout=600)
    for _ in range(30):
        try:
            d = post("/chat/completions", {"model": MODEL,
                                           "messages": [{"role": "user", "content": "Count from 1 to 30."}],
                                           "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none"})
            if d.get("timings", {}).get("decode_ms", 0) > 0:
                warm_until()
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def measure(messages, max_new, runs):
    out = []
    for _ in range(runs):
        try:
            post("/router/cache/clear", {})
        except Exception:
            pass
        c0 = gpu_clock()
        d = post("/chat/completions", {"model": MODEL, "messages": messages,
                                       "max_tokens": max_new, "temperature": 0.0,
                                       "reasoning_effort": "none"})
        c1 = gpu_clock()
        tm = d.get("timings", {})
        steps = tm.get("spec_steps", 0)
        text = ((d.get("choices") or [{}])[0].get("message", {}).get("content")) or ""
        out.append({"pass_ms": tm.get("decode_ms", 0.0) / steps if steps else 0.0,
                    "prefill_ms": tm.get("prefill_ms", 0.0),
                    "tps": tm.get("decode_tps", 0.0),
                    "tok_per_step": tm.get("mtp_avg", 0.0),
                    "sha": hashlib.sha256(text.strip().encode()).hexdigest()[:16],
                    "clock": min(c0, c1)})
    return {"pass_ms": statistics.median(r["pass_ms"] for r in out),
            "prefill_ms": statistics.median(r["prefill_ms"] for r in out),
            "tps": statistics.median(r["tps"] for r in out),
            "tok_per_step": statistics.median(r["tok_per_step"] for r in out),
            "shas": {r["sha"] for r in out},
            "clock": min(r["clock"] for r in out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--case", default="code_free")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--metric", default="pass_ms", choices=("pass_ms", "prefill_ms"),
                    help="prefill_ms for a prefill experiment, pass_ms for decode")
    a = ap.parse_args()

    metric = a.metric
    arms = [parse_arm(s) for s in a.arm]
    messages, max_new = case_payload(a.case)
    print(f"case={a.case} metric={metric} pairs={a.pairs} runs/arm={a.runs} arms={[n for n, _ in arms]}")

    per_pair = {}
    for p in range(a.pairs):
        per_pair[p] = {}
        for name, env in arms:
            if not restart_with(env):
                print(f"  pair{p} arm={name}: RESTART/WARM-UP FAILED", flush=True)
                continue
            m = measure(messages, max_new, a.runs)
            per_pair[p][name] = m
            cold = "COLD " if m["clock"] < CLOCK_MIN else ""
            print(f"  pair{p} arm={name:<5} {metric}={m[metric]:8.2f} pass={m['pass_ms']:6.2f} "
                  f"prefill={m['prefill_ms']:7.1f} clk>={m['clock']} {cold}sha={sorted(m['shas'])}",
                  flush=True)

    names = [n for n, _ in arms]
    print("\n=== per-arm ===")
    for n in names:
        v = [m[n][metric] for m in per_pair.values() if n in m]
        if v:
            print(f"{n:<5} median {metric}={statistics.median(v):8.2f} samples={[round(x, 2) for x in v]}")

    if len(names) == 2:
        a0, a1 = names
        pairs = [p for p in per_pair if a0 in per_pair[p] and a1 in per_pair[p]]
        if pairs:
            ratios = [per_pair[p][a1][metric] / per_pair[p][a0][metric] for p in pairs]
            med = statistics.median(ratios)
            print(f"paired {metric} ratio {a1}/{a0}: median={med:.3f} all={[round(r, 3) for r in ratios]}")
            print(f"=> {a1} is {abs(1 - med) * 100:.1f}% "
                  f"{'faster' if med < 1 else 'slower'} (ratio > 1 = regression)")
            sa = set().union(*(per_pair[p][a0]["shas"] for p in pairs))
            sb = set().union(*(per_pair[p][a1]["shas"] for p in pairs))
            print(f"token streams: {a0}={sorted(sa)} {a1}={sorted(sb)} "
                  f"-> {'IDENTICAL' if sa == sb else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
