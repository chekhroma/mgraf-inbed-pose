"""Latency and peak GPU memory of jf and its inference-time variants (batch 1, 320x256, fp16, incl. decoding)."""
from __future__ import annotations

import argparse
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch

import models

VARIANTS = {
    "jf": {},
    "jf_b1": dict(uni_mode="heads", beta=1.0),
    "jf_b1f": dict(uni_mode="heads", beta=1.0, cons_agg="frame"),
    "jf_med": dict(uni_mode="heads", beta=0.0, fuse_out="median"),
    "jf_hard": dict(uni_mode="heads", beta=1.0, cons_agg="frame", cons_hard=5.0),
    "jf_peak": dict(uni_mode="heads", beta=1.0, rel_mode="peak"),
}


@torch.no_grad()
def measure(net, dev, hw=(320, 256), n_warm=30, n_run=300):
    h, w = hw
    x = {"rgb": torch.rand(1, 3, h, w, device=dev), "depth": torch.rand(1, 1, h, w, device=dev),
         "thermal": torch.rand(1, 1, h, w, device=dev)}
    torch.cuda.reset_peak_memory_stats(dev)
    ts = []
    for i in range(n_warm + n_run):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda"):
            hm = net(x)
            xy = getattr(net, "last_xy", None)
            if xy is None:
                models.decode(hm.float())
        torch.cuda.synchronize()
        if i >= n_warm:
            ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return dict(latency_ms_median=float(np.median(ts)), latency_ms_p95=float(np.percentile(ts, 95)),
                fps=float(1000 / ts.mean()), peak_mem_MB=torch.cuda.max_memory_allocated(dev) / 2 ** 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="results/sivp")
    ap.add_argument("--out", default="results/sivp")
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()
    out = os.path.join(args.out, "timing_variants.csv")
    if os.path.exists(out):
        print("skip timing (done)")
        return
    dev = torch.device("cuda")
    try:
        other = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip().replace("\n", "; ")
    except Exception:
        other = ""
    rows = []
    for name, kv in VARIANTS.items():
        net = models.build("jf", pretrained=False).to(dev)
        net.load_state_dict(torch.load(os.path.join(args.models, f"model_jf_fold{args.fold}.pt"), map_location=dev))
        net.eval()
        for k, v in kv.items():
            setattr(net, k, v)
        r = dict(variant=name, **measure(net, dev), params_M=sum(p.numel() for p in net.parameters()) / 1e6,
                 device=torch.cuda.get_device_name(0), torch=torch.__version__, gpu_apps_at_start=other)
        rows.append(r)
        print(f"  timing {name}: {r['latency_ms_median']:.2f} ms (p95 {r['latency_ms_p95']:.2f}), "
              f"{r['fps']:.1f} fps, {r['peak_mem_MB']:.0f} MB", flush=True)
        del net
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
