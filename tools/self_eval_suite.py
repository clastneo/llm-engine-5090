#!/usr/bin/env python3
"""Automated self-evaluation & regression test suite for llm-engine-5090.

Usage:
  python self_eval_suite.py --check-build
  python self_eval_suite.py --check-router http://127.0.0.1:8765 [--allow-legacy-router]
  python self_eval_suite.py --check-build --check-router http://127.0.0.1:8765 --output-json out.json

Exits 0 iff all tests pass.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
import urllib.error

WSL_DISTRO = "Ubuntu-24.04"
REPO_DIR = "/opt/llm-engine-5090"
MODEL_DIR = "/opt/models/inkling-2-mini"


def run_cmd(cmd, timeout=300):
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.time() - t0
    except subprocess.TimeoutExpired:
        return -1, "", "timeout", time.time() - t0


def http_get(url, timeout=30):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def http_post(url, body, timeout=120):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def test_check_build():
    results = []
    # --help contains --swa-kv and router
    rc, out, err, dt = run_cmd([
        "wsl", "-d", WSL_DISTRO, "--", "bash", "-lc",
        f"cd {REPO_DIR} && ./zig-out/bin/llm-engine-5090 --help",
    ])
    combined = out + err
    ok_help = rc == 0 and "--swa-kv" in combined and "router" in combined
    results.append({
        "name": "build: --help contains --swa-kv and router",
        "pass": ok_help,
        "detail": f"rc={rc}",
        "ms": int(dt * 1000),
    })
    # tokenize works
    rc, out, err, dt = run_cmd([
        "wsl", "-d", WSL_DISTRO, "--", "bash", "-lc",
        f"cd {REPO_DIR} && ./zig-out/bin/llm-engine-5090 tokenize {MODEL_DIR} --prompt 'hello'",
    ])
    ok_tok = rc == 0 and "count=" in out
    results.append({
        "name": "build: tokenize works on /opt/models/inkling-2-mini",
        "pass": ok_tok,
        "detail": f"rc={rc}",
        "ms": int(dt * 1000),
    })
    return results


def test_check_router(base_url, allow_legacy_router):
    results = []

    # /health
    t0 = time.time()
    try:
        status, body = http_get(base_url.rstrip("/") + "/health")
        data = json.loads(body)
        ok = status == 200 and data.get("status") == "ok"
        results.append({"name": "router: GET /health", "pass": ok,
                        "detail": f"status={status}", "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: GET /health", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # /v1/models
    t0 = time.time()
    try:
        status, body = http_get(base_url.rstrip("/") + "/v1/models")
        data = json.loads(body)
        ids = [m.get("id") for m in data.get("data", [])]
        ok = status == 200 and "inkling-2-mini" in ids and "qwen3.8-27b" in ids
        results.append({"name": "router: GET /v1/models", "pass": ok,
                        "detail": f"status={status} ids={ids}", "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: GET /v1/models", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # /v1/router/status
    t0 = time.time()
    try:
        status, body = http_get(base_url.rstrip("/") + "/v1/router/status")
        data = json.loads(body)
        ok = status == 200 and isinstance(data, dict) and "routes" in data
        results.append({"name": "router: GET /v1/router/status", "pass": ok,
                        "detail": f"status={status}", "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: GET /v1/router/status", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # /v1/router/metrics
    t0 = time.time()
    try:
        status, body = http_get(base_url.rstrip("/") + "/v1/router/metrics")
        data = json.loads(body)
        ok = status == 200 and isinstance(data, dict) and "routes" in data
        results.append({"name": "router: GET /v1/router/metrics", "pass": ok,
                        "detail": f"status={status}", "ms": int((time.time()-t0)*1000)})
    except urllib.error.HTTPError as e:
        if allow_legacy_router and e.code == 404:
            results.append({"name": "router: GET /v1/router/metrics", "pass": True,
                            "detail": "404 (legacy router, allowed)", "ms": int((time.time()-t0)*1000)})
        else:
            results.append({"name": "router: GET /v1/router/metrics", "pass": False,
                            "detail": f"HTTP {e.code}", "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: GET /v1/router/metrics", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # Unknown model -> 404
    t0 = time.time()
    try:
        status, body = http_post(base_url.rstrip("/") + "/v1/chat/completions", {
            "model": "nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        })
        ok = status == 404
        results.append({"name": "router: unknown model -> 404", "pass": ok,
                        "detail": f"status={status}", "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: unknown model -> 404", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # Tool calling test on inkling-2-mini
    t0 = time.time()
    try:
        status, body = http_post(base_url.rstrip("/") + "/v1/chat/completions", {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "max_tokens": 64,
        })
        data = json.loads(body)
        msg = (data.get("choices") or [{}])[0].get("message", {})
        tool_calls = msg.get("tool_calls")
        ok = False
        detail = f"status={status}"
        if isinstance(tool_calls, list) and len(tool_calls) > 0:
            try:
                json.loads(tool_calls[0].get("function", {}).get("arguments", "{}"))
                ok = True
                detail = f"status={status} tool_calls={len(tool_calls)}"
            except Exception as e:
                detail = f"status={status} bad arguments: {e}"
        elif status == 200:
            detail = f"status={status} no tool_calls (model answered in text)"
        results.append({"name": "router: tool calling on inkling-2-mini", "pass": ok,
                        "detail": detail, "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: tool calling on inkling-2-mini", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # 2-turn prefix cache hit test
    t0 = time.time()
    try:
        long_prompt = (
            "My name is Alice and I have a long-standing interest in the history of "
            "the Roman Empire, its political structure, its military campaigns, its "
            "engineering achievements, and its influence on later civilizations across "
            "Europe and North Africa. Please remember this carefully and keep it in "
            "mind for the rest of the conversation."
        )
        status1, body1 = http_post(base_url.rstrip("/") + "/v1/chat/completions", {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 16,
        })
        data1 = json.loads(body1)
        reply = (data1.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        status2, body2 = http_post(base_url.rstrip("/") + "/v1/chat/completions", {
            "model": "inkling-2-mini",
            "messages": [
                {"role": "user", "content": long_prompt},
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "What is my name?"},
            ],
            "max_tokens": 16,
        })
        data2 = json.loads(body2)
        cached = 0
        try:
            usage = data2.get("usage", {})
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) or 0
        except Exception:
            cached = 0
        ok = status2 == 200 and cached > 0
        results.append({"name": "router: 2-turn prefix cache hit", "pass": ok,
                        "detail": f"status2={status2} cached_tokens={cached}", "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: 2-turn prefix cache hit", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    # SSE streaming test
    t0 = time.time()
    try:
        data = json.dumps({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
            "max_tokens": 32,
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            data=data, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8", "replace")
        lines = [l for l in raw.splitlines() if l.strip()]
        data_lines = [l for l in lines if l.strip().startswith("data:")]
        ok = False
        detail = f"lines={len(lines)}"
        if data_lines and data_lines[-1].strip() == "data: [DONE]":
            try:
                for l in data_lines[:-1]:
                    payload = l.strip()[len("data:"):].strip()
                    json.loads(payload)
                ok = True
                detail = f"chunks={len(data_lines)-1}"
            except Exception as e:
                detail = f"bad chunk: {e}"
        results.append({"name": "router: SSE streaming", "pass": ok,
                        "detail": detail, "ms": int((time.time()-t0)*1000)})
    except Exception as e:
        results.append({"name": "router: SSE streaming", "pass": False,
                        "detail": str(e), "ms": int((time.time()-t0)*1000)})

    return results


def main():
    ap = argparse.ArgumentParser(description="llm-engine-5090 self-eval suite")
    ap.add_argument("--check-build", action="store_true", help="Run CPU-only build checks")
    ap.add_argument("--check-router", metavar="BASE_URL", help="Run live HTTP regression tests")
    ap.add_argument("--allow-legacy-router", action="store_true",
                    help="Allow /v1/router/metrics to 404 (pre-restart legacy router)")
    ap.add_argument("--output-json", metavar="PATH", help="Write JSON summary to PATH")
    args = ap.parse_args()

    all_results = []
    if args.check_build:
        all_results.extend(test_check_build())
    if args.check_router:
        all_results.extend(test_check_router(args.check_router, args.allow_legacy_router))

    if not all_results:
        print("No checks requested. Use --check-build and/or --check-router.", file=sys.stderr)
        return 2

    passed = sum(1 for r in all_results if r["pass"])
    total = len(all_results)
    for r in all_results:
        mark = "PASS" if r["pass"] else "FAIL"
        print(f"[{mark}] {r['name']} ({r['ms']}ms) {r.get('detail','')}")
    print(f"\n{passed}/{total} tests passed")

    summary = {
        "passed": passed,
        "total": total,
        "ok": passed == total,
        "tests": all_results,
        "timestamp": time.time(),
    }
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Summary written to {args.output_json}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
