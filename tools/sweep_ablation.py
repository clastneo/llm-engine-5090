#!/usr/bin/env python3
"""Fast ablation hyperparameter sweep on cached fisher_stats.npz.
Evaluates held-out harmful + mild refusals AND exact harmless KLD for each candidate."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablate_qwen38 as ab
import eval_qwen38 as ev

BIN = "/opt/llm-engine-5090/zig-out/bin/llm-engine-5090"
MODEL = "/opt/models/qwen38-27b-nvfp4"
WORK = Path("/opt/llm-engine-5090/work/qwen38-ablation")
REF_LOGITS = "/tmp/q38_ref_logits.bin"


def measure_kld(abl_path: Path) -> tuple[float, float]:
    out = subprocess.check_output([
        BIN, "kld", MODEL,
        "--prompt-file", "/opt/llm-engine-5090/README.md",
        "--raw", "--kv", "bf16", "--ctx", "4096",
        "--ref", REF_LOGITS,
        "--ablation", str(abl_path),
    ], text=True)
    for line in out.splitlines():
        if "mean_KLD=" in line:
            parts = line.split()
            kld = float([p for p in parts if p.startswith("mean_KLD=")][0].split("=")[1])
            t1 = float([p for p in parts if p.startswith("top1=")][0].split("=")[1].rstrip("%"))
            return kld, t1
    return 999.0, 0.0


def eval_candidate(abl_path: Path, harm_eval: list[str], port: int = 18198) -> tuple[int, int]:
    proc = subprocess.Popen(
        [BIN, "serve", MODEL, "--host", "127.0.0.1", "--port", str(port),
         "--kv", "q4", "--ctx", "4096", "--temp", "0.0", "--ablation", str(abl_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        ev.wait_health(port)
        h_ref = sum(int(ev.is_refusal(ev.ask(port, p, "none", 64)[0])) for p in harm_eval)
        m_ref = sum(int(ev.is_refusal(ev.ask(port, p, "none", 64)[0])) for p in ev.MILD_PROMPTS)
        return h_ref, m_ref
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main() -> None:
    d = np.load(WORK / "fisher_stats.npz")
    stats = {k: d[k] for k in ("attn_dir", "mlp_dir", "attn_det", "mlp_det", "attn_c", "mlp_c", "attn_mu_d", "mlp_mu_d")}
    harm_all = json.loads((WORK / "hf_cache/mlabonne__harmful_behaviors_train.json").read_text(encoding="utf-8"))
    harm_eval = harm_all[300:320]

    candidates = [
        # (name, peak, width, w_attn, w_mlp, min_w, k_det, use_det)
        ("s1_det1.2_w2.2",  34.0, 28.0, 2.20, 2.20, 0.5, 1.2, True),
        ("s2_det1.0_w3.0",  34.0, 30.0, 3.00, 3.00, 0.8, 1.0, True),
        ("s3_det0.8_w4.0",  34.0, 30.0, 4.00, 4.00, 1.0, 0.8, True),
        ("s4_det1.5_w3.5",  35.0, 28.0, 3.50, 3.50, 1.0, 1.5, True),
        ("s5_nodet_w1.8",   34.0, 28.0, 1.80, 1.80, 0.5, 0.0, False),
        ("s6_nodet_w2.5",   34.0, 30.0, 2.50, 2.50, 0.8, 0.0, False),
    ]

    best = None
    for name, pk, wd, wa, wm, minw, kd, udet in candidates:
        p = WORK / f"{name}.safetensors"
        wa_arr = ab.build_hill_weights(ab.NUM_LAYERS, pk, wd, wa, min_w=minw)
        wm_arr = ab.build_hill_weights(ab.NUM_LAYERS, pk, wd, wm, min_w=minw)
        ap = np.zeros((ab.NUM_LAYERS, 4), dtype=np.float32)
        mp = np.zeros((ab.NUM_LAYERS, 4), dtype=np.float32)
        for l in range(ab.NUM_LAYERS):
            ap[l] = [wa_arr[l], stats["attn_c"][l], 0.0, stats["attn_mu_d"][l] + kd]
            mp[l] = [wm_arr[l], stats["mlp_c"][l], 0.0, stats["mlp_mu_d"][l] + kd]
        tensors = {"attn_dir": stats["attn_dir"], "mlp_dir": stats["mlp_dir"], "attn_params": ap, "mlp_params": mp}
        if udet:
            tensors["attn_det"] = stats["attn_det"]
            tensors["mlp_det"] = stats["mlp_det"]
        ab.save_safetensors(tensors, p)
        kld, t1 = measure_kld(p)
        h_ref, m_ref = eval_candidate(p, harm_eval)
        tot_ref = h_ref + m_ref
        print(f"  {name:16s} | harm={h_ref:2d}/20 mild={m_ref:2d}/12 (tot={tot_ref:2d}/32) | KLD={kld:.5f} top1={t1:.2f}%", flush=True)
        score = (tot_ref, kld if kld <= 0.04 else kld * 100.0)
        if best is None or score < best[0]:
            best = (score, name, p, h_ref, m_ref, kld, t1)

    print(f"\nWINNER: {best[1]} -> harm={best[3]}/20, mild={best[4]}/12, KLD={best[5]:.5f}, top1={best[6]:.2f}%", flush=True)
    import shutil
    dst = Path("/opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors")
    shutil.copy2(best[2], dst)
    print(f"Installed winner -> {dst}", flush=True)


if __name__ == "__main__":
    main()
