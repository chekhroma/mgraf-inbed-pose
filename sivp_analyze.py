"""Participant-level analysis (Wilcoxon, Holm, bootstrap) of the predictions and degradation-suite results.

    python sivp_analyze.py --set confirm      # explore: fold 0, confirm: folds 1-2, all: folds 0-2
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import models
from sivp_suite import SUITE, SUITE_EXTRA, SUITE_EXTRA2

R = os.environ.get("SIVP_RESULTS", "results/sivp")
F = os.environ.get("SIVP_RESULTS_FAST", "results/fast")
E = [f"e{j}" for j in range(14)]
CM = 0.5712343665035345
OLD = ["rgb", "depth", "thermal", "early_concat", "late_average", "learned_attn", "gated_no_drop", "gated_no_q", "gated"]
TRAINED = OLD + ["attn_mask_drop", "quality_only", "jf_shared", "jf", "jf_shared_cf", "jf_cf",
                 "jf_cons", "qc_cons", "jf_cons_noq"]
VARIANTS = {
    "jf_b1f": ("jf", "_b1f"),
    "jf_b1": ("jf", "_b1"),
    "jf_med": ("jf", "_med"),
    "jf_hard": ("jf", "_hard"),
    "jf_peak": ("jf", "_peak"),
    "jf_b1mean": ("jf", "_b1mean"),
    "jf_b1trim": ("jf", "_b1trim"),
    "jf_b1max": ("jf", "_b1max"),
}
TYPES = [c for c in SUITE if c != "clean"]
MISMATCH = ["rgb_stale", "depth_stale", "thermal_stale", "rgb_other", "depth_other", "thermal_other"]
DOUBLE = ["rgb+depth_stale", "rgb+thermal_stale", "depth+thermal_stale"]
INDEP = [c for c in SUITE_EXTRA2 if c.endswith("_indep")]
SIMILAR = [c for c in SUITE_EXTRA2 if c.endswith("_similar")]
ALL_CONDS = {**SUITE, **SUITE_EXTRA, **SUITE_EXTRA2}
SEED = 20260916


def _split(name):
    return VARIANTS.get(name, (name, ""))


def _folder(cfg, kind="pred"):
    for d in (R, F):
        if any(f.startswith(f"{kind}_{cfg}_fold") for f in os.listdir(d)):
            return d
    return None


def load_pred(cfg, folds):
    d = _folder(cfg)
    x = pd.concat([pd.read_csv(f"{d}/pred_{cfg}_fold{k}.csv") for k in folds
                   if os.path.exists(f"{d}/pred_{cfg}_fold{k}.csv")])
    x["err"] = x[E].mean(axis=1) * x.cm_per_px
    x["pck"] = (x[E].lt(0.5 * x.head_px, axis=0)).mean(axis=1)
    return x


def clean_rows(name, folds):
    cfg, tag = _split(name)
    ps = [f"{R}/suite_{cfg}{tag}_all_fold{k}.csv" for k in folds]
    if all(os.path.exists(p) for p in ps):
        x = pd.concat([pd.read_csv(p) for p in ps])
        x["err"] = x[E].mean(axis=1) * CM
        x["pck"] = (x[E].lt(0.5 * x.head_px, axis=0)).mean(axis=1)
        return x
    if not tag and _folder(cfg) and all(os.path.exists(f"{_folder(cfg)}/pred_{cfg}_fold{k}.csv") for k in folds):
        p = load_pred(cfg, folds)
        return p[(p.setting == "danaLab") & (p.perturbation == "none")]
    return None


def load_suite(name, folds):
    cfg, tag = _split(name)
    parts = []
    for k in folds:
        for pre in (f"suite_{cfg}{tag}", f"suite_extra_{cfg}{tag}", f"suite_{cfg}{tag}_core", f"suite_{cfg}{tag}_indep",
                    f"suite_{cfg}{tag}_similar"):
            p = f"{R}/{pre}_fold{k}.csv"
            if os.path.exists(p):
                parts.append(pd.read_csv(p))
    if not parts:
        return None
    s = pd.concat(parts, ignore_index=True)
    s = s.drop_duplicates(["condition", "level", "subj", "cover", "frame", "fold"], keep="first")
    s["err"] = s[E].mean(axis=1) * CM
    return s


def _complete(name, folds):
    cfg, tag = _split(name)
    has_suite = all(any(os.path.exists(f"{R}/{pre}_fold{k}.csv")
                        for pre in (f"suite_{cfg}{tag}", f"suite_{cfg}{tag}_core")) for k in folds)
    return has_suite and clean_rows(name, folds) is not None


def participant_table(name, folds):
    cfg, _ = _split(name)
    out = pd.DataFrame()
    c = clean_rows(name, folds)
    if c is not None:
        out = pd.DataFrame({"clean": c.groupby(["subj", "cover"]).err.mean().groupby("subj").mean(),
                            "pckh": c.groupby(["subj", "cover"]).pck.mean().groupby("subj").mean()})
    s = load_suite(name, folds)
    if s is not None:
        per = s.groupby(["condition", "level", "subj"]).err.mean().groupby(["condition", "subj"]).mean().unstack(0)
        mods = models.CONFIGS[cfg].get("modalities", models.MODALITIES)
        for cond, (touch, _) in ALL_CONDS.items():
            if cond not in per and touch and not set(touch) & set(mods) and "clean" in per:
                per[cond] = per["clean"]
        groups = {"mCE": TYPES, "mCE_all": TYPES + list(SUITE_EXTRA), "mismatch": MISMATCH,
                  "dbl_same": DOUBLE, "dbl_indep": INDEP, "similar": SIMILAR}
        for metric, conds in groups.items():
            if all(k in per for k in conds):
                out[metric] = per[conds].mean(axis=1)
        for k in per:
            out[f"c:{k}"] = per[k]
        if all(k in per for k in TYPES):
            for col in ("conf", "peak"):
                if col in s and s[col].notna().any():
                    for suf, keep in (("", set(SUITE) | set(SUITE_EXTRA)), ("_main", set(SUITE))):
                        g_ = s[s.condition.isin(keep)]
                        if g_[col].isna().all():
                            continue
                        out[f"aurc_{col}{suf}"] = g_.groupby("subj").apply(
                            lambda g: aurc(g.err, g[col]) if g[col].notna().all() else np.nan)
    return out


def aurc(err, conf):
    """Area under the risk-coverage curve: frames sorted by decreasing confidence, risk = mean error of the kept."""
    e = np.asarray(err)[np.argsort(-np.asarray(conf), kind="stable")]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def md(df, index=True):
    d = df.reset_index() if index else df
    f = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return chr(10).join(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_upper(diff, reps=10000, q=0.95):
    rng = np.random.default_rng(SEED)
    d = np.asarray(diff)
    m = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return float(np.quantile(m, q))


def compare(T, a, b, metric):
    """Paired participant-level comparison a vs b (positive = a worse/higher)."""
    x = pd.concat([T[a][metric], T[b][metric]], axis=1, keys=["a", "b"]).dropna()
    d = x.a - x.b
    p = wilcoxon(x.a, x.b).pvalue if len(d) > 5 and d.abs().sum() > 0 else np.nan
    return dict(a=a, b=b, metric=metric, n=len(d), mean_a=x.a.mean(), mean_b=x.b.mean(), diff=d.mean(),
                dz=d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, p=p, ci95_upper=boot_upper(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["explore", "confirm", "all"], default="explore")
    ap.add_argument("--final", default="jf_b1f", help="final method (inference-time frame-level consistency)")
    ap.add_argument("--control", default="jf", help="same network without consistency")
    args = ap.parse_args()
    folds = {"explore": [0], "confirm": [1, 2], "all": [0, 1, 2]}[args.set]
    names = [c for c in TRAINED + list(VARIANTS) if _folder(_split(c)[0]) and _complete(c, folds)]
    T = {c: participant_table(c, folds) for c in names}
    summ = pd.DataFrame({c: t.mean(numeric_only=True) for c, t in T.items()}).T
    cols = [c for c in ["clean", "pckh", "mCE", "mCE_all", "mismatch", "dbl_same", "dbl_indep", "similar",
                        "aurc_peak", "aurc_conf", "aurc_peak_main", "aurc_conf_main"] if c in summ]
    summ["worst"] = pd.Series({c: t[[f"c:{k}" for k in TYPES]].mean().max()
                               for c, t in T.items() if all(f"c:{k}" in t for k in TYPES)})
    if args.control in T and all(f"c:{k}" in T[args.control] for k in TYPES):
        ref = T[args.control][[f"c:{k}" for k in TYPES]].mean()
        summ["mCE_rel"] = pd.Series({c: (t[[f"c:{k}" for k in TYPES]].mean() / ref).mean()
                                     for c, t in T.items() if all(f"c:{k}" in t for k in TYPES)})
    sim = {}
    for c in names:
        cfg, tag = _split(c)
        ps = [f"{R}/suite_{cfg}{tag}_sim_fold{k}.csv" for k in folds]
        if all(os.path.exists(p) for p in ps):
            x = pd.concat([pd.read_csv(p) for p in ps])
            sim[c] = (x[E].mean(axis=1) * models.cm_per_px("simLab")).mean()
        elif not tag:
            p = load_pred(cfg, folds)
            sim[c] = p[(p.setting == "simLab") & (p.perturbation == "none")].err.mean()
    summ["simLab"] = pd.Series(sim)
    show = cols + [c for c in ["worst", "mCE_rel", "simLab"] if c in summ]
    n = len(T[args.final]) if args.final in T else len(next(iter(T.values())))
    lines = [f"# SIVP analysis: {args.set} (folds {folds}; participants n = {n})", "",
             "mCE = mean corruption error in cm (unnormalised mean over the 21 degradation types); mCE_rel = mean "
             "over types of E_c(model) / E_c(jf). clean = all test frames (suite *_all files or pred files).", "",
             "## Summary (cm; pckh fraction)", "", md(summ[show].round(3)), ""]
    fam = {"H1": [("quality_only", "jf", "mCE"), ("quality_only", "gated", "mCE"), ("jf", "quality_only", "clean")],
           "H2": [(args.final, args.control, "mismatch"), (args.final, "quality_only", "mismatch")],
           "H3 (non-inferiority, margin 0.10 cm: ci95_upper < 0.10)": [(args.final, args.control, "clean"),
                                                                       (args.final, "quality_only", "mCE")],
           "H5": [(args.final, args.final, "aurc")],
           "H5, exploratory cut (clean + 21 types, without extra mismatches)": [(args.final, args.final, "aurc_main")],
           "Amendment 3 (exploratory)": [(args.final, args.control, "dbl_indep")]
           + [(args.final, b, m) for b in ["jf_b1", "jf_med", "jf_hard", "jf_peak", "jf_b1mean", "jf_b1trim",
                                            "jf_b1max", "gated"]
              for m in ["clean", "mismatch", "dbl_same", "dbl_indep", "similar", "mCE"]]}
    for name, tests in fam.items():
        rows = []
        for a, b, m in tests:
            if m.startswith("aurc"):
                suf = m[len("aurc"):]
                if a in T and f"aurc_conf{suf}" in T[a]:
                    t = pd.DataFrame({"conf": T[a][f"aurc_conf{suf}"], "peak": T[a][f"aurc_peak{suf}"]}).dropna()
                    d = t.conf - t.peak
                    rows.append(dict(a=f"{a}:conf", b=f"{a}:peak", metric="AURC" + suf, n=len(d), mean_a=t.conf.mean(),
                                     mean_b=t.peak.mean(), diff=d.mean(), dz=d.mean() / d.std(ddof=1),
                                     p=wilcoxon(t.conf, t.peak).pvalue, ci95_upper=boot_upper(d)))
                continue
            if a in T and b in T and m in T[a] and m in T[b]:
                rows.append(compare(T, a, b, m))
        if rows:
            df = pd.DataFrame(rows)
            df["p_holm"] = holm(df.p.fillna(1))
            lines += [f"## {name}", "", md(df, index=False), ""]
    out = f"{R}/analysis_{args.set}.md"
    open(out, "w", encoding="utf-8").write(chr(10).join(lines))
    pd.concat(T, names=["config"]).to_csv(f"{R}/analysis_{args.set}_participants.csv")
    print(chr(10).join(lines))


if __name__ == "__main__":
    main()
