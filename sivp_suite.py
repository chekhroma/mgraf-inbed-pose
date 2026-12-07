"""Test-time degradation suite for all three sensors; none of the corruptions is seen in training.

    python sivp_suite.py --models results/sivp --configs jf --folds 0,1,2 --set uni_mode=heads,beta=1,cons_agg=frame --tag _b1f
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import models
from slp_data import HEAD, N_FRAMES, N_JOINTS, SETTINGS, THORAX, Sample, SLPDataset, build_index
from train_eval import collate, to_dev, write_rows

CM = 1 / 400.0

# condition -> (modalities it touches, levels). Level values are physical, fixed a priori.
SUITE = {
    "clean":           ((), [0]),
    "rgb_lowlight":    (("rgb",), [0.5, 0.25, 0.12, 0.06, 0.03]),
    "rgb_noise":       (("rgb",), [0.02, 0.05, 0.1, 0.2, 0.3]),
    "rgb_blur":        (("rgb",), [5, 9, 15, 25, 41]),
    "rgb_overexp":     (("rgb",), [1.5, 2, 3, 5, 8]),
    "rgb_loss":        (("rgb",), [1]),
    "depth_missing":   (("depth",), [0.1, 0.2, 0.4, 0.6, 0.8]),
    "depth_noise":     (("depth",), [1, 2, 4, 8, 16]),
    "depth_bias":      (("depth",), [5, 10, 20, 40, 80]),
    "depth_loss":      (("depth",), [1]),
    "thermal_contrast": (("thermal",), [0.7, 0.5, 0.3, 0.15, 0.05]),
    "thermal_noise":   (("thermal",), [0.005, 0.01, 0.02, 0.04, 0.08]),
    "thermal_loss":    (("thermal",), [1]),
    "rgb_shift":       (("rgb",), [4, 8, 16, 32, 48]),
    "depth_shift":     (("depth",), [4, 8, 16, 32, 48]),
    "thermal_shift":   (("thermal",), [4, 8, 16, 32, 48]),
    "rgb_stale":       (("rgb",), [1]),
    "depth_stale":     (("depth",), [1]),
    "thermal_stale":   (("thermal",), [1]),
    "rgb+depth_loss":  (("rgb", "depth"), [1]),
    "rgb+thermal_loss": (("rgb", "thermal"), [1]),
    "depth+thermal_loss": (("depth", "thermal"), [1]),
}

SUITE_EXTRA = {
    "rgb_other":           (("rgb",), [1]),
    "depth_other":         (("depth",), [1]),
    "thermal_other":       (("thermal",), [1]),
    "rgb+depth_stale":     (("rgb", "depth"), [1]),
    "rgb+thermal_stale":   (("rgb", "thermal"), [1]),
    "depth+thermal_stale": (("depth", "thermal"), [1]),
}

SUITE_EXTRA2 = {
    "rgb+depth_indep":     (("rgb", "depth"), [1]),
    "rgb+thermal_indep":   (("rgb", "thermal"), [1]),
    "depth+thermal_indep": (("depth", "thermal"), [1]),
    "rgb_similar":         (("rgb",), [1]),
    "depth_similar":       (("depth",), [1]),
    "thermal_similar":     (("thermal",), [1]),
}


def _shift(img, px, rng):
    a = rng.uniform(0, 2 * np.pi)
    M = np.float32([[1, 0, px * np.cos(a)], [0, 1, px * np.sin(a)]])
    flags = cv2.INTER_NEAREST if img.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, img.shape[1::-1], flags=flags, borderValue=0)


class Corruption:

    def __init__(self, cond, level):
        self.cond, self.level = cond, level

    def __call__(self, rgb, dep, thr, rng, s, ds):
        c, v = self.cond, self.level
        if c.endswith("_loss"):
            for m in c[:-5].split("+"):
                if m == "rgb": rgb = np.zeros_like(rgb)
                if m == "depth": dep = np.zeros_like(dep)
                if m == "thermal": thr = np.zeros_like(thr)
        elif c == "rgb_lowlight":
            x = rgb * v
            x = x + rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(x * 0.002 + 0.01 ** 2)
            rgb = np.round(np.clip(x, 0, 1) * 255) / 255
        elif c == "rgb_noise":
            rgb = np.clip(rgb + rng.normal(0, v, rgb.shape), 0, 1)
        elif c == "rgb_blur":
            k = np.zeros((v, v), np.float32); k[v // 2] = 1 / v
            R = cv2.getRotationMatrix2D(((v - 1) / 2, (v - 1) / 2), rng.uniform(0, 180), 1)
            k = cv2.warpAffine(k, R, (v, v)); k /= max(k.sum(), 1e-6)
            rgb = cv2.filter2D(rgb, -1, k, borderType=cv2.BORDER_REPLICATE)
        elif c == "rgb_overexp":
            rgb = np.clip(rgb * v, 0, 1)
        elif c == "depth_missing":
            h, w = dep.shape
            f = cv2.resize(rng.random((h // 16, w // 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            dep = np.where(f < np.quantile(f, v), 0, dep)
        elif c == "depth_noise":
            dep = np.where(dep > 0, np.clip(dep + rng.normal(0, v * CM, dep.shape), 1e-4, 1), 0)
        elif c == "depth_bias":
            dep = np.where(dep > 0, np.clip(dep + v * CM, 1e-4, 1), 0)
        elif c == "thermal_contrast":
            ok = thr > 0
            m = thr[ok].mean() if ok.any() else 0
            thr = np.where(ok, np.clip(m + v * (thr - m), 1e-4, 1), 0)
        elif c == "thermal_noise":
            thr = np.where(thr > 0, np.clip(thr + rng.normal(0, v, thr.shape), 1e-4, 1), 0)
        elif c.endswith("_shift"):
            if c.startswith("rgb"): rgb = _shift(rgb, v, rng)
            if c.startswith("depth"): dep = _shift(dep, v, rng)
            if c.startswith("thermal"): thr = _shift(thr, v, rng)
        elif c.endswith("_indep"):
            for i, m in enumerate(c.rsplit("_", 1)[0].split("+")):
                other = Sample(s.setting, s.subj, s.cover, (s.frame - 1 + (i + 1) * N_FRAMES // 3) % N_FRAMES + 1)
                r2, d2, t2, _ = ds._read(other)
                if m == "rgb": rgb = r2
                if m == "depth": dep = d2
                if m == "thermal": thr = t2
        elif c.endswith("_similar"):
            J = ds.meta(s).joints_depth[..., :2]
            d = np.linalg.norm(J - J[s.frame - 1], axis=-1).mean(1)
            d[s.frame - 1] = np.inf
            r2, d2, t2, _ = ds._read(Sample(s.setting, s.subj, s.cover, int(np.argmin(d)) + 1))
            m = c.rsplit("_", 1)[0]
            if m == "rgb": rgb = r2
            if m == "depth": dep = d2
            if m == "thermal": thr = t2
        elif c.endswith("_stale") or c.endswith("_other"):
            if c.endswith("_stale"):
                other = Sample(s.setting, s.subj, s.cover, (s.frame - 1 + N_FRAMES // 2) % N_FRAMES + 1)
            else:
                other = Sample(s.setting, s.subj % SETTINGS[s.setting]["n_subj"] + 1, s.cover, s.frame)
            r2, d2, t2, _ = ds._read(other)
            mods = c.rsplit("_", 1)[0].split("+")
            if "rgb" in mods: rgb = r2
            if "depth" in mods: dep = d2
            if "thermal" in mods: thr = t2
        return rgb.astype(np.float32), dep.astype(np.float32), thr.astype(np.float32)


@torch.no_grad()
def run(net, samples, cond, level, args, dev):
    ds = SLPDataset(args.root, samples, input_hw=(320, 256), train=False,
                    perturbation=Corruption(cond, level), cache_dir=args.cache)
    dl = DataLoader(ds, batch_size=48, shuffle=False, num_workers=args.workers, collate_fn=collate,
                    persistent_workers=False)
    rows = []
    for b in dl:
        b = to_dev(b, dev)
        with torch.autocast("cuda"):
            hm = net(b).float()
        xy = getattr(net, "last_xy", None)
        p = (xy.float() if xy is not None else models.decode(hm)) * ds.stride
        p = torch.cat([p, torch.ones_like(p[..., :1])], -1) @ b["inv_affine"].transpose(1, 2)
        gt = b["joints_depth"]
        err = ((p[..., :2] / p[..., 2:3]) - gt).norm(dim=-1).cpu().numpy()
        head = (gt[:, HEAD] - gt[:, THORAX]).norm(dim=-1).cpu().numpy()
        w = net.last_weights
        wm = w.mean((2, 3)).cpu().numpy() if w is not None else None
        peak = hm.flatten(2).amax(2).mean(1).cpu().numpy()
        conf = getattr(net, "last_conf", None)
        conf = conf.mean(1).cpu().numpy() if conf is not None else None
        for i in range(err.shape[0]):
            r = dict(condition=cond, level=level, subj=b["subj"][i], cover=b["cover"][i], frame=b["frame"][i],
                     head_px=float(head[i]), peak=float(peak[i]))
            if conf is not None:
                r["conf"] = float(conf[i])
            r.update({f"e{j}": float(err[i, j]) for j in range(N_JOINTS)})
            if wm is not None:
                r.update({f"w_{m}": float(wm[i, k]) for k, m in enumerate(net.mods)})
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--cache", default="data/SLP_cache")
    ap.add_argument("--models", default="results/fast", help="folder with model_<cfg>_fold<k>.pt")
    ap.add_argument("--out", default="results/sivp")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extra", action="store_true", help="only the extra mismatch conditions (SUITE_EXTRA)")
    ap.add_argument("--tag", default="", help="suffix of the output name, e.g. _tna for test-time variants")
    ap.add_argument("--set", default="", help="test-time attributes, e.g. thermal_noise_aware=1,alpha=2")
    ap.add_argument("--conditions", default="", help="comma list: evaluate only these conditions")
    ap.add_argument("--all-frames", action="store_true", help="every test frame instead of every 3rd (clean error)")
    ap.add_argument("--setting", default="danaLab", choices=["danaLab", "simLab"],
                    help="simLab: all frames of all 7 simLab participants with the fold-k model (transfer test)")
    args = ap.parse_args()
    suite = SUITE_EXTRA if args.extra else SUITE
    if args.conditions:
        suite = {k: v for k, v in {**SUITE, **SUITE_EXTRA, **SUITE_EXTRA2}.items() if k in args.conditions.split(",")}
    os.makedirs(args.out, exist_ok=True)
    folds = json.load(open(os.path.join(args.models, "folds.json")))["folds"]
    dev = torch.device("cuda")
    for cfg in args.configs.split(","):
        mods = models.CONFIGS[cfg].get("modalities", models.MODALITIES)
        for k in [int(x) for x in args.folds.split(",")]:
            out = os.path.join(args.out, f"suite{'_extra' if args.extra else ''}_{cfg}{args.tag}_fold{k}.csv")
            mp = os.path.join(args.models, f"model_{cfg}_fold{k}.pt")
            if os.path.exists(out) or not os.path.exists(mp):
                print("skip", cfg, k, "(done)" if os.path.exists(out) else "(no model)", flush=True)
                continue
            net = models.build(cfg, pretrained=False).to(dev)
            net.load_state_dict(torch.load(mp, map_location=dev))
            net.eval()
            for kv in filter(None, args.set.split(",")):
                key, val = kv.split("=")
                if key == "thermal_noise_aware":
                    val = bool(int(val))
                else:
                    try:
                        val = float(val)
                    except ValueError:
                        pass
                setattr(net, key, val)
            if args.setting == "simLab":
                sim_dir = os.path.join(args.root, "SLP", "simLab")
                subj = [s for s in range(1, SETTINGS["simLab"]["n_subj"] + 1)
                        if os.path.exists(os.path.join(sim_dir, f"{s:05d}", "joints_gt_RGB.mat"))]
                samples = build_index(args.root, "simLab", subj)
            else:
                samples = [s for s in build_index(args.root, "danaLab", folds[k]) if args.all_frames or s.frame % 3 == 1]
            rows = []
            for cond, (touch, levels) in suite.items():
                if touch and not set(touch) & set(mods):
                    continue
                for lv in levels:
                    rows += [dict(r, fold=k) for r in run(net, samples, cond, lv, args, dev)]
                print(f"  {cfg} fold {k}: {cond} done ({len(rows)} rows)", flush=True)
            write_rows(out + ".tmp", rows)
            os.replace(out + ".tmp", out)
            print("wrote", out, flush=True)
            del net
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
