#!/usr/bin/env python3
"""Hash the greedy token stream of one yasakani case, so a token-stream change can be attributed.

`sim` and `sha` are computed on the STRIPPED text, matching the `exact` comparator: the recorded
`expected` carries a trailing newline that a generation stopped by EOS cannot emit, so a raw compare
can never pass and a raw-similarity number contradicts an exact verdict.

`sha_ok` compares against the case file's `expected_sha`. It is informational: for edit_code that
field is stale (it matches the recorded text under no natural encoding, while edit_jsonl's matches
sha256(text)[:16]), so a False here identifies a fixture problem, not a model problem.

Usage: case_sha.py [case]   (default edit_code)
"""
import difflib
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.environ.get("LE5090_BENCH_DATA") or os.path.dirname(os.path.realpath(__file__))
API = os.environ.get("LE5090_API", "http://127.0.0.1:38900/v1")
MODEL = os.environ.get("LE5090_MODEL", "qwen3.8-27b")

case = sys.argv[1] if len(sys.argv) > 1 else "edit_code"
cases = {c["name"]: c for c in json.load(open(os.path.join(HERE, "yasakani_cases.json"), encoding="utf-8"))}
c = cases[case]

req = urllib.request.Request(API + "/chat/completions",
                             data=json.dumps({"model": MODEL, "messages": c["messages"],
                                              "max_tokens": c["max_new"], "temperature": 0.0,
                                              "reasoning_effort": "none"}).encode(),
                             headers={"Content-Type": "application/json"})
d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
choice = (d.get("choices") or [{}])[0]
text = (choice.get("message", {}).get("content") or "").strip()
exp = (c.get("expected") or "").strip()
sha = hashlib.sha256(text.encode()).hexdigest()[:16]
want = c.get("expected_sha")
print(json.dumps({
    "case": case,
    "sha": sha,
    "expected_sha": want,
    "sha_ok": (sha == want) if want else None,
    "exact": text == exp,
    "sim": round(difflib.SequenceMatcher(None, text, exp).ratio() if exp else 0.0, 6),
    "chars": len(text),
    "gen": d.get("usage", {}).get("completion_tokens"),
    "trunc": choice.get("finish_reason") == "length",
    "tok_per_step": d.get("timings", {}).get("mtp_avg"),
}))
