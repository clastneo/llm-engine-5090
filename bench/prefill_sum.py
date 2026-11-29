#!/usr/bin/env python3
"""Per-kernel accounting for one prefill (CUPTI / nsys sqlite).

prefill is a single large batch, so "ms/pass" is meaningless here: what matters is where the total
time goes. The window runs from the first full-attention prefill kernel to the first
full-attention decode-stage1 launch, and throughput is reported per 1K prompt tokens so runs of
different prompt length are comparable.

Usage: prefill_sum.py <db.sqlite> --tokens 19286 [--top 18]
"""
import argparse
import collections
import sqlite3
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--tokens", type=int, required=True, help="prompt tokens from the engine's own print")
    ap.add_argument("--top", type=int, default=18)
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
    cur = con.cursor()
    S = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
    nm = lambda x: S.get(x, str(x)) if isinstance(x, int) else str(x or "")

    rows = list(cur.execute(
        "SELECT start, end, demangledName, gridX, gridY, gridZ, blockX "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"))
    if not rows:
        sys.exit("no kernels in trace")

    pre = [r for r in rows if "full_attn_prefill" in nm(r[2])]
    if not pre:
        sys.exit("no prefill kernel found - is this a generate run?")
    start = pre[0][0]
    dec = [r for r in rows if r[0] > start and "full_attn_decode_stage1" in nm(r[2])]
    end = dec[0][0] if dec else rows[-1][1]
    win = [r for r in rows if start <= r[0] < end]

    span = (end - start) / 1e6
    busy = sum(r[1] - r[0] for r in win) / 1e6
    print(f"prompt={a.tokens} tok  window={span:.0f}ms  busy={busy:.0f}ms  "
          f"{busy/span*100:.0f}% busy  {a.tokens/span*1000:.0f} tok/s")
    print(f"per 1K tokens: {span/a.tokens*1000:.2f}ms wall, {busy/a.tokens*1000:.2f}ms busy")

    agg = collections.Counter()
    cnt = collections.Counter()
    grid = {}
    for r in win:
        k = nm(r[2])
        agg[k] += (r[1] - r[0]) / 1e6
        cnt[k] += 1
        grid[k] = (r[3], r[4], r[5], r[6])

    print(f"\n{'ms':>9}{'%':>7}{'calls':>7}  {'grid':>14}  kernel")
    tot = 0.0
    for name, t in agg.most_common(a.top):
        g = grid[name]
        tot += t
        print(f"{t:9.1f}{t/span*100:7.1f}{cnt[name]:7d}  {str(g):>14}  {name[:74]}")
    print(f"{tot:9.1f}  (top {a.top})  of {busy:.1f}ms busy")


if __name__ == "__main__":
    main()
