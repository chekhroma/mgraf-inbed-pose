"""Spread over three training seeds (fold 0) for gated, quality_only, jf and the final jf_b1f."""
from __future__ import annotations

import numpy as np
import pandas as pd

import sivp_analyze as A

RUNS = {20260916: ("results/sivp", "results/fast"),
        20260917: ("results/seeds/s20260917",) * 2,
        20260918: ("results/seeds/s20260918",) * 2}
NAMES = ["gated", "quality_only", "jf", "jf_b1f"]
METRICS = ["clean", "pckh", "mCE", "mismatch", "dbl_same", "worst", "aurc_peak", "aurc_conf"]
PAIRS = [("jf_b1f", "jf", "clean"),
         ("jf_b1f", "jf", "mismatch"),
         ("jf_b1f", "quality_only", "mismatch"),
         ("jf_b1f", "quality_only", "mCE"),
         ("quality_only", "jf", "mCE"),
         ("jf", "quality_only", "clean"),
         ("jf_b1f", "gated", "mismatch"),
         ("jf_b1f", "jf", "dbl_same")]
OUT = "results/seeds/analysis_seeds.md"


def seed_tables(seed):
    A.R, A.F = RUNS[seed]
    T, summ = {}, {}
    for n in NAMES:
        t = A.participant_table(n, [0])
        if "jf_b1f" == n:
            t = t.assign(**{"aurc_conf-peak": t["aurc_conf"] - t["aurc_peak"]})
        T[n] = t
        row = {m: t[m].mean() for m in METRICS if m in t}
        types = [f"c:{k}" for k in A.TYPES]
        if all(k in t for k in types):
            row["worst"] = t[types].mean().max()
        row["n"] = len(t.dropna(subset=["clean"]))
        summ[n] = row
    return T, pd.DataFrame(summ).T


def main():
    per_seed, comps = {}, []
    for seed in RUNS:
        T, s = seed_tables(seed)
        per_seed[seed] = s
        for a, b, m in PAIRS:
            comps.append({"seed": seed, **A.compare(T, a, b, m)})
        x = T["jf_b1f"][["aurc_conf", "aurc_peak"]].dropna()
        T5 = {"jf_b1f:conf": x[["aurc_conf"]].rename(columns={"aurc_conf": "AURC"}),
              "jf_b1f:peak": x[["aurc_peak"]].rename(columns={"aurc_peak": "AURC"})}
        comps.append({"seed": seed, **A.compare(T5, "jf_b1f:conf", "jf_b1f:peak", "AURC")})
    C = pd.DataFrame(comps)

    stack = pd.concat(per_seed, names=["seed", "model"])
    cols = [m for m in ["n"] + METRICS if m in stack]
    mean = stack[cols].groupby(level="model").mean().reindex(NAMES)
    sd = stack[cols].groupby(level="model").std(ddof=1).reindex(NAMES)
    ms = mean.copy().astype(object)
    for m in cols:
        ms[m] = [("" if pd.isna(a) else f"{a:.3f} ± {d:.3f}") if m != "n" else f"{a:.0f}"
                 for a, d in zip(mean[m], sd[m])]

    g = C.groupby(["a", "b", "metric"], sort=False)
    agg = g.agg(diff_mean=("diff", "mean"), diff_sd=("diff", lambda v: v.std(ddof=1)),
                diff_min=("diff", "min"), diff_max=("diff", "max"), p_max=("p", "max"),
                ci95_upper_max=("ci95_upper", "max")).reset_index()

    lines = ["# SIVP: training-seed spread (fold 0, n = 34 participants, 3 training seeds)", "",
             "Seeds: 20260916 (main run, results/sivp and results/fast), 20260917 and 20260918 (results/seeds). "
             "Folds and test frames are identical; only initialisation, shuffling and augmentation differ. "
             "Fold 0 is the exploratory fold, so this is a stability check, not a confirmatory test.", "",
             "## Mean ± SD over the 3 seeds (cm; pckh fraction)", "", A.md(ms), "",
             "## Per seed", ""]
    for seed, s in per_seed.items():
        lines += [f"### seed {seed}", "", A.md(s[cols].reindex(NAMES)), ""]
    lines += ["## Paired comparisons per seed (participant level, Wilcoxon; diff = a − b)", "",
              A.md(C[["seed", "a", "b", "metric", "n", "mean_a", "mean_b", "diff", "dz", "p", "ci95_upper"]],
                   index=False), "",
              "## Across seeds: spread of the paired difference", "", A.md(agg, index=False), ""]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
