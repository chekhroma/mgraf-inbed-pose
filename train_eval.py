"""Participant-grouped cross-validation on SLP: trains each configuration on identical folds and writes
frame-level predictions.

    python train_eval.py --root data --out results/sivp --configs jf --folds 3 --epochs 12 --input 320x256
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import models
from slp_data import (COVERS, HEAD, N_JOINTS, PERTURBATIONS, SETTINGS, THORAX, SLPDataset,
                      build_cache, build_index, cm_per_px)

SEED = 20260916


def make_folds(n_subj: int, k: int, seed=SEED):
    perm = np.random.default_rng(seed).permutation(np.arange(1, n_subj + 1))
    return [sorted(int(s) for s in perm[i::k]) for i in range(k)]


def collate(batch):
    out = {}
    for key in batch[0]:
        vals = [b[key] for b in batch]
        out[key] = torch.stack(vals) if torch.is_tensor(vals[0]) else vals
    return out


def to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train_one(cfg_name, train_samples, args, dev, log, ckpt_path=None):
    """Trains one model; resumes from the last finished epoch with the same data order."""
    seed = getattr(args, "seed", SEED)
    torch.manual_seed(seed)
    net = models.build(cfg_name, pretrained=not args.no_pretrained).to(dev)
    ds = SLPDataset(args.root, train_samples, input_hw=args.input_hw, train=True, seed=seed, cache_dir=args.cache)
    gen = torch.Generator()
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=False,
                    generator=gen)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(total, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    start = 0
    if ckpt_path and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        torch.set_rng_state(st["rng_cpu"])
        if dev.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        start = st["epoch"]
        log(f"  {cfg_name}: resumed after epoch {start}/{args.epochs}")
    net.train()
    for ep in range(start, args.epochs):
        gen.manual_seed(seed + ep)
        if hasattr(net, "epoch"):
            net.epoch = ep + 1
        t0, run, run_aux = time.time(), 0.0, 0.0
        for it, b in enumerate(dl):
            b = to_dev(b, dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                pred = net(b)
                loss = F.mse_loss(pred.float(), b["heatmap"]) * 1000
                aux = getattr(net, "aux_loss", None)
                if aux is not None:
                    loss = loss + aux
                    run_aux += aux.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if args.max_iters and it + 1 >= args.max_iters:
                break
        dt = time.time() - t0
        log(f"  {cfg_name} epoch {ep + 1}/{args.epochs} loss {run / (it + 1):.4f}"
            + (f" (rel {run_aux / (it + 1):.4f})" if run_aux else "") + f" ({dt:.0f}s, "
            f"config ETA {dt * (args.epochs - ep - 1) / 60:.0f} min)")
        if ckpt_path:
            _atomic_save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                              scaler=scaler.state_dict(), epoch=ep + 1, rng_cpu=torch.get_rng_state(),
                              rng_cuda=torch.cuda.get_rng_state() if dev.type == "cuda" else None), ckpt_path)
    return net


@torch.no_grad()
def evaluate(net, samples, perturbation, args, dev):
    net.eval()
    ds = SLPDataset(args.root, samples, input_hw=args.input_hw, train=False, perturbation=perturbation,
                    cache_dir=args.cache)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)
    rows = []
    for b in dl:
        b = to_dev(b, dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            hm = net(b).float()
        p = models.decode(hm) * ds.stride
        p = torch.cat([p, torch.ones_like(p[..., :1])], -1) @ b["inv_affine"].transpose(1, 2)
        p = p[..., :2] / p[..., 2:3]
        gt = b["joints_depth"]
        err = (p - gt).norm(dim=-1).cpu().numpy()
        head = (gt[:, HEAD] - gt[:, THORAX]).norm(dim=-1).cpu().numpy()
        w = net.last_weights
        wmean = w.mean((2, 3)).cpu().numpy() if w is not None else None
        for i in range(err.shape[0]):
            st = b["setting"][i]
            row = dict(setting=st, subj=b["subj"][i], cover=b["cover"][i], frame=b["frame"][i],
                       perturbation=perturbation, cm_per_px=cm_per_px(st), head_px=float(head[i]))
            row.update({f"e{j}": float(err[i, j]) for j in range(N_JOINTS)})
            if wmean is not None:
                row.update({f"w_{m}": float(wmean[i, k]) for k, m in enumerate(net.mods)})
            rows.append(row)
    return rows


@torch.no_grad()
def timing(net, args, dev, n_warm=30, n_run=300):
    net.eval()
    h, w = args.input_hw
    x = {"rgb": torch.rand(1, 3, h, w, device=dev), "depth": torch.rand(1, 1, h, w, device=dev),
         "thermal": torch.rand(1, 1, h, w, device=dev)}
    ts = []
    for i in range(n_warm + n_run):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            hm = net(x)
            models.decode(hm.float())
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= n_warm:
            ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return dict(latency_ms_median=float(np.median(ts)), latency_ms_p95=float(np.percentile(ts, 95)),
                throughput_fps=float(1000 / ts.mean()),
                params_M=sum(p.numel() for p in net.parameters()) / 1e6,
                device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                torch=torch.__version__, batch=1, input=f"{h}x{w}")


def write_rows(path, rows):
    keys = list(rows[0]) + sorted({k for r in rows for k in r} - set(rows[0]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains SLP/danaLab and SLP/simLab")
    ap.add_argument("--out", default="results")
    ap.add_argument("--configs", default=",".join(models.CONFIGS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", default="", help="e.g. 0,1 to run a subset (resumable)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-iters", type=int, default=0, help="debug: cap iterations per epoch")
    ap.add_argument("--n-subj", type=int, default=0, help="debug: use only the first N danaLab subjects")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--input", default="384x320", help="network input HxW (depth frame is portrait)")
    ap.add_argument("--cache", default="", help="folder for the preprocessing cache (built on first use)")
    ap.add_argument("--quick", action="store_true", help="2 folds, 1 epoch, 10 subjects, 20 iters")
    ap.add_argument("--pilot", action="store_true",
                    help="rgb,depth,thermal,learned_attn,gated; fold 0 of 3; 8 epochs; 320x256; cache")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed (init, shuffling, augmentation); "
                    "the participant folds always use the fixed seed")
    ap.add_argument("--fast", action="store_true",
                    help="8 core configs; 3 folds; 12 epochs; 320x256; cache")
    args = ap.parse_args()
    if args.quick:
        args.folds, args.epochs, args.n_subj, args.max_iters = 2, 1, args.n_subj or 10, 20
    if args.pilot:
        args.configs, args.folds, args.only_folds, args.epochs, args.input =             "rgb,depth,thermal,learned_attn,gated", 3, "0", 8, "320x256"
    if args.fast:
        args.configs, args.folds, args.epochs, args.input =             "rgb,depth,thermal,early_concat,late_average,learned_attn,gated,gated_no_q", 3, 12, "320x256"
    if (args.pilot or args.fast) and not args.cache:
        args.cache = os.path.join(args.root, "SLP_cache")
    args.input_hw = tuple(int(v) for v in args.input.lower().split("x"))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "log.txt"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    n_dana = args.n_subj or SETTINGS["danaLab"]["n_subj"]
    folds = make_folds(n_dana, args.folds)
    sim_dir = os.path.join(args.root, "SLP", "simLab")
    sim_subj = [s for s in range(1, SETTINGS["simLab"]["n_subj"] + 1)
                if os.path.exists(os.path.join(sim_dir, f"{s:05d}", "joints_gt_RGB.mat"))]
    has_sim = len(sim_subj) > 0
    log(f"danaLab subjects: {n_dana}; simLab subjects found: {len(sim_subj)}")
    json.dump(dict(folds=folds, seed=SEED, args=vars(args)), open(os.path.join(args.out, "folds.json"), "w"), indent=1)
    run_folds = [int(f) for f in args.only_folds.split(",")] if args.only_folds else list(range(args.folds))

    if args.cache:
        jobs = [("danaLab", s) for s in range(1, n_dana + 1)] + [("simLab", s) for s in sim_subj]
        t0 = time.time()
        log(f"building/validating cache in {args.cache} ({len(jobs)} subjects)")
        with ProcessPoolExecutor(max(1, args.workers)) as ex:
            for i, _ in enumerate(ex.map(build_cache, [args.root] * len(jobs), [args.cache] * len(jobs),
                                         *zip(*jobs))):
                if (i + 1) % 10 == 0:
                    el = time.time() - t0
                    log(f"  cache {i + 1}/{len(jobs)} ({el / 60:.1f} min, ETA {el / (i + 1) * (len(jobs) - i - 1) / 60:.0f} min)")
        log(f"cache ready ({(time.time() - t0) / 60:.1f} min)")

    for cfg in args.configs.split(","):
        for k in run_folds:
            pred_path = os.path.join(args.out, f"pred_{cfg}_fold{k}.csv")
            if os.path.exists(pred_path):
                log(f"skip {cfg} fold {k} (exists)")
                continue
            test_s = folds[k]
            train_s = [s for i, f in enumerate(folds) if i != k for s in f]
            log(f"== {cfg} fold {k}: train {len(train_s)} subjects, test {len(test_s)}")
            model_path = os.path.join(args.out, f"model_{cfg}_fold{k}.pt")
            if os.path.exists(model_path):
                net = models.build(cfg, pretrained=False).to(dev)
                net.load_state_dict(torch.load(model_path, map_location=dev))
                log(f"  loaded {model_path}")
            else:
                ckpt = os.path.join(args.out, f"ckpt_{cfg}_fold{k}.pt")
                net = train_one(cfg, build_index(args.root, "danaLab", train_s), args, dev, log, ckpt)
                _atomic_save(net.state_dict(), model_path)
                os.remove(ckpt)
            rows = []
            for pert in PERTURBATIONS:
                rows += [dict(r, fold=k) for r in evaluate(net, build_index(args.root, "danaLab", test_s), pert, args, dev)]
                if has_sim:
                    rows += [dict(r, fold=k) for r in evaluate(net, build_index(args.root, "simLab", sim_subj), pert, args, dev)]
            write_rows(pred_path + ".tmp", rows)
            os.replace(pred_path + ".tmp", pred_path)
            if not os.path.exists(os.path.join(args.out, f"timing_{cfg}.json")):
                t = timing(net, args, dev)
                json.dump(t, open(os.path.join(args.out, f"timing_{cfg}.json"), "w"), indent=1)
                log(f"  timing {cfg}: {t['latency_ms_median']:.2f} ms, {t['throughput_fps']:.1f} fps")
            del net
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
