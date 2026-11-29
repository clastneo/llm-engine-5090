#!/usr/bin/env python3
"""Per-kernel accounting for one graphed decode run (CUPTI / nsys sqlite).

Two things the older pass_split.py got wrong for this workload:
  * it hardcoded steps = 900/30.97, so ms/pass was meaningless for any other run length;
  * it aggregated whatever the trace contained, which is one node per CUDA-graph launch unless nsys
    traced with `--cuda-graph-trace=node`.

Pass counting is not inferable from the trace either: the DFlash2 context commit runs a
prefill-shaped forward on every accepted batch, so "full_attn_prefill" appears throughout decode.
The caller therefore passes the number of verify passes the engine itself reported
(passes = gen_tokens / mtp_avg), and the window starts at the first full-attention decode-stage1
launch, which only decode issues.

Typical use:
  nsys profile -o prof -t cuda --cuda-graph-trace=node \\
    llm-engine-5090 generate MODEL --prompt-file bench/prompts/code_ctx.txt \\
    --kv q4 --ctx 32768 --max-tokens 600 --effort none
  nsys export --type sqlite -o prof.sqlite prof.nsys-rep
  prof_sum.py prof.sqlite --passes 23

Note: a CLI `generate` run does not load the ablation safetensors, so its absolute tok/s sits slightly
below the router's; kernel shapes and bandwidth conclusions are unaffected.

Usage: prof_sum.py <db.sqlite> --passes 23 [--top 18]
"""
import argparse
import collections
import sqlite3
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--passes", type=float, required=True)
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

    dec0 = [r for r in rows if "full_attn_decode_stage1" in nm(r[2])]
    if not dec0:
        sys.exit("no decode-stage1 kernel found - is this a generate run?")
    cut = dec0[0][0]
    dec = [r for r in rows if r[0] >= cut]

    win = (dec[-1][1] - dec[0][0]) / 1e6
    busy = sum(r[1] - r[0] for r in dec) / 1e6
    print(f"passes={a.passes:.1f}  window={win:.0f}ms  wall/pass={win/a.passes:.2f}ms  "
          f"busy={busy:.0f}ms  busy/pass={busy/a.passes:.2f}ms  {busy/win*100:.0f}% busy")

    agg = collections.Counter()
    cnt = collections.Counter()
    grid = {}
    for r in dec:
        k = nm(r[2])
        agg[k] += (r[1] - r[0]) / 1e6
        cnt[k] += 1
        grid[k] = (r[3], r[4], r[5], r[6])

    print(f"\n{'ms/pass':>9}{'calls/pass':>12}  {'grid':>14}  kernel")
    tot = 0.0
    for name, t in agg.most_common(a.top):
        g = grid[name]
        tot += t
        print(f"{t/a.passes:9.2f}{cnt[name]/a.passes:12.2f}  {str(g):>14}  {name[:74]}")
    print(f"{tot/a.passes:9.2f}  (sum of top {a.top})  of {busy/a.passes:.2f} ms/pass busy")


if __name__ == "__main__":
    main()
