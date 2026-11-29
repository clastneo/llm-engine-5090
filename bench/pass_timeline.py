#!/usr/bin/env python3
"""Print the kernel sequence of ONE decode pass, collapsing repeats.

Decode passes are delimited by the lm_head wide kernel (exactly one per verify pass), so the segment
between two consecutive occurrences is one pass. Collapsing consecutive identical kernel names shows
the pass structure at a glance, which is what you need to tell "64 layers of wide work" apart from
"a separate small-batch forward bolted on".

Usage: pass_timeline.py <db.sqlite> [--pass -1]
"""
import argparse
import collections
import sqlite3
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--pass", dest="which", type=int, default=-1,
                    help="which pass to print (default: last complete one)")
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
    cur = con.cursor()
    S = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
    nm = lambda x: S.get(x, str(x)) if isinstance(x, int) else str(x or "")
    rows = list(cur.execute(
        "SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"))

    dec = [r for r in rows if "full_attn_decode_stage1" in nm(r[2])]
    if not dec:
        sys.exit("no decode-stage1 kernel - is this a generate run?")
    start = dec[0][0]
    win = [r for r in rows if r[0] >= start]

    # pass boundaries: the lm_head wide kernel runs exactly once per verify pass
    marks = [i for i, r in enumerate(win) if "lm_head_nvfp4_wide" in nm(r[2])]
    if len(marks) < 2:
        sys.exit(f"only {len(marks)} lm_head marks - cannot delimit passes")
    segs = [(marks[i], marks[i + 1]) for i in range(len(marks) - 1)]
    s, e = segs[a.which]
    seg = win[s:e]

    # collapse consecutive repeats
    collapsed = []
    for r in seg:
        name = nm(r[2])
        ms = (r[1] - r[0]) / 1e6
        if collapsed and collapsed[-1][0] == name:
            collapsed[-1][1] += 1
            collapsed[-1][2] += ms
        else:
            collapsed.append([name, 1, ms])

    total = sum(r[1] - r[0] for r in seg) / 1e6
    span = (seg[-1][1] - seg[0][0]) / 1e6
    print(f"pass {a.which} ({len(seg)} kernels): span={span:.2f}ms busy={total:.2f}ms "
          f"({len(collapsed)} distinct runs)")
    print(f"{'ms':>8}{'x':>6}  kernel")
    for name, cnt, ms in collapsed:
        short = name.replace("void llm5090::<unnamed>::", "").replace("llm5090::<unnamed>::", "")
        short = short.split("(")[0]
        print(f"{ms:8.2f}{cnt:6d}  {short[:76]}")

    # which kernels ran at the small-batch (<=8) templates?
    print("\n-- small-batch work inside this pass --")
    small = collections.Counter()
    small_ms = collections.Counter()
    for r in seg:
        n = nm(r[2])
        if "_tc_kernel<(int)8>" in n or "_tc_kernel<(int)4>" in n or "_tc_kernel<(int)2>" in n:
            small[n.split("(")[0][-60:]] += 1
            small_ms[n.split("(")[0][-60:]] += (r[1] - r[0]) / 1e6
    if not small:
        print("  (none)")
    for k, c in small.most_common():
        print(f"  {small_ms[k]:7.2f}ms x{c:<4d} {k}")


if __name__ == "__main__":
    main()
