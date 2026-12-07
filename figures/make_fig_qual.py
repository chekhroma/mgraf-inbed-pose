"""Fig. 2: real SLP frames with single-sensor, base-network and MGRAF skeletons (faces in RGB panels are blurred).

    python figures/make_fig_qual.py --root data --cache data/SLP_cache --models results/sivp \
        --examples figures/examples.json --out Fig2.pdf
"""
import argparse
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models  # noqa: E402
from slp_data import DEPTH_H, DEPTH_W, N_FRAMES, Sample, SLPDataset  # noqa: E402
from sivp_suite import Corruption  # noqa: E402
from train_eval import collate, to_dev  # noqa: E402

CM = 0.5712343665035345
BONES = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11), (2, 3), (8, 12), (9, 12),
         (12, 13), (2, 8), (3, 9)]
ORDER = ["clean", "depth_stale", "rgb_stale", "depth+thermal_stale"]
TITLE = {"clean": "(a) Original observations", "depth_stale": "(b) Depth replaced by another pose",
         "rgb_stale": "(c) RGB replaced by another pose",
         "depth+thermal_stale": "(d) Depth and thermal replaced (failure)"}
SUBST = {"clean": [], "depth_stale": ["depth"], "rgb_stale": ["rgb"], "depth+thermal_stale": ["depth", "thermal"]}
C_GT, C_BASE, C_OURS, C_UNI = "#00C08B", "#E69F00", "#56B4E9", "#F0E442"


def run(ex, cond, args, dev):
    s = Sample("danaLab", ex["subj"], ex["cover"], ex["frame"])
    ds = SLPDataset(args.root, [s], input_hw=(320, 256), train=False,
                    perturbation=Corruption(cond, 0 if cond == "clean" else 1), cache_dir=args.cache)
    clean = SLPDataset(args.root, [s], input_hw=(320, 256), train=False, cache_dir=args.cache)[0]
    b = to_dev(collate([ds[0]]), dev)
    net = models.build("jf", pretrained=False).to(dev)
    net.load_state_dict(torch.load(f"{args.models}/model_jf_fold{ex['fold']}.pt", map_location=dev))
    net.eval()
    res = {}
    for name, attrs in (("base", dict(uni_mode="heads", beta=0.0)),
                        ("ours", dict(uni_mode="heads", beta=1.0, cons_agg="frame"))):
        for k, v in attrs.items():
            setattr(net, k, v)
        with torch.no_grad(), torch.autocast("cuda"):
            hm = net(b).float()
        res[name] = dict(p=models.decode(hm)[0].cpu().numpy() * ds.stride,
                         uni=models.decode(net.last_uni.float()[0]).cpu().numpy() * ds.stride,
                         c=net.last_c[0].cpu().numpy())
    sx, sy = 256 / DEPTH_W, 320 / DEPTH_H
    gt = b["joints_depth"][0].cpu().numpy() * [sx, sy]
    for r in res.values():
        r["err"] = float(np.linalg.norm((r["p"] - gt) / [sx, sy], axis=1).mean() * CM)
    img = {m: b[m][0].float().cpu().numpy() for m in ("rgb", "depth", "thermal")}
    img["clean_rgb"] = clean["rgb"].numpy()
    heads = {"clean_rgb": gt[[12, 13]], "rgb": gt[[12, 13]]}
    if "rgb" in SUBST[cond]:
        other = Sample("danaLab", s.subj, s.cover, (s.frame - 1 + N_FRAMES // 2) % N_FRAMES + 1)
        heads["rgb"] = ds.meta(other).joints_depth[other.frame - 1][[12, 13], :2] * [sx, sy]
    return dict(res=res, gt=gt, img=img, heads=heads)


def blur_face(rgb, th):
    x = rgb.copy()
    t, h = th
    r = max(1.1 * np.linalg.norm(h - t), 18)
    c = h + 0.25 * (h - t)
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]]
    m = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) < r ** 2
    bl = cv2.GaussianBlur(cv2.GaussianBlur(x, (0, 0), 9), (0, 0), 9)
    x[m] = bl[m]
    return x


def skel(ax, p, color, lw, ls="-", z=3, marker=True):
    fx = [pe.Stroke(linewidth=lw + 1.1, foreground="black"), pe.Normal()]
    for a, b in BONES:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=color, lw=lw, ls=ls, zorder=z,
                solid_capstyle="round", path_effects=fx)
    if marker:
        ax.scatter(p[:, 0], p[:, 1], s=4, c=color, zorder=z + 0.1, linewidths=0.3, edgecolors="black")


def gray3(x):
    g = x if x.ndim == 2 else x.mean(-1)
    return np.repeat(g[..., None], 3, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--cache", default="data/SLP_cache")
    ap.add_argument("--models", default="results/sivp")
    ap.add_argument("--examples", default="figures/examples.json")
    ap.add_argument("--out", default="Fig2.pdf")
    args = ap.parse_args()
    exs = json.load(open(args.examples))
    dev = torch.device("cuda")
    data = {c: run(exs[c], c, args, dev) for c in ORDER}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig = plt.figure(figsize=(6.85, 3.85))
    W, H = 0.112, 0.385
    for bi, cond in enumerate(ORDER):
        d = data[cond]
        gt, res = d["gt"], d["res"]
        allp = np.concatenate([gt, res["base"]["p"], res["ours"]["p"]] + list(res["ours"]["uni"]))
        cx = np.clip(np.median(allp[:, 0]), 72, 184)
        col0 = 0.006 + (bi % 2) * 0.5
        row_y = 0.535 - (bi // 2) * 0.462
        fig.text(col0 + 0.002, row_y + H + 0.04, TITLE[cond], fontsize=7.5, fontweight="bold", va="bottom")
        cvals = res["ours"]["c"][:, 0]
        for pi, (m, lab) in enumerate([("rgb", "RGB"), ("depth", "Depth"), ("thermal", "Thermal"),
                                       ("fused", "Fused output")]):
            ax = fig.add_axes([col0 + pi * (W + 0.008), row_y, W, H])
            if m == "rgb":
                im = blur_face(d["img"]["rgb"].transpose(1, 2, 0), d["heads"]["rgb"])
            elif m == "fused":
                im = 0.55 * gray3(blur_face(d["img"]["clean_rgb"].transpose(1, 2, 0), d["heads"]["clean_rgb"]))
            else:
                g = d["img"][m][0]
                v = g[g > 0]
                lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0, 1)
                g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
                im = gray3(1 - g if m == "depth" else g)
            ax.imshow(np.clip(im, 0, 1), interpolation="bilinear")
            if m == "fused":
                skel(ax, gt, C_GT, 1.5, ls=(0, (2.2, 1.3)), marker=False)
                skel(ax, res["base"]["p"], C_BASE, 1.0, z=4)
                skel(ax, res["ours"]["p"], C_OURS, 1.0, z=5)
                ax.set_title(lab, fontsize=7, pad=1.5)
                ax.text(0.03, 0.015, f"base {res['base']['err']:.1f} cm\nMGRAF {res['ours']['err']:.1f} cm",
                        transform=ax.transAxes, fontsize=6.2, color="white", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
            else:
                k = ["rgb", "depth", "thermal"].index(m)
                skel(ax, res["ours"]["uni"][k], C_UNI, 0.9, z=4)
                ax.set_title(f"{lab}  $c$={cvals[k]:.2f}", fontsize=7, pad=1.5)
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            if m in SUBST[cond]:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#D55E00")
                    sp.set_linewidth(2.2)
                ax.text(0.5, 0.015, "substituted", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.2,
                        color="white", bbox=dict(boxstyle="round,pad=0.2", fc="#D55E00", ec="none"))
            ax.set_xlim(cx - 72, cx + 72)
            ax.set_ylim(312, 22)
            ax.set_xticks([])
            ax.set_yticks([])
    h = [Line2D([], [], color=C_UNI, lw=1.2, label="single-modality prediction"),
         Line2D([], [], color=C_GT, lw=1.4, ls=(0, (2, 1.2)), label="ground truth"),
         Line2D([], [], color=C_BASE, lw=1.4, label="base network"),
         Line2D([], [], color=C_OURS, lw=1.4, label="MGRAF")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.5)
    fig.savefig(args.out, dpi=600)


if __name__ == "__main__":
    main()
