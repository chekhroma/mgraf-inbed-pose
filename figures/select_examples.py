"""Frames shown in Fig. 2: for each scenario, the thin-sheet frame of folds 1-2 whose MGRAF error is closest to the
scenario median.

    python figures/select_examples.py --results results/sivp --out figures/examples.json
"""
import argparse
import json

import pandas as pd

CM = 0.5712343665035345
E = [f"e{j}" for j in range(14)]
SCEN = {"clean": "suite", "depth_stale": "suite", "rgb_stale": "suite", "depth+thermal_stale": "suite_extra"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/sivp")
    ap.add_argument("--out", default="figures/examples.json")
    args = ap.parse_args()

    out = {}
    for cond, pre in SCEN.items():
        parts = []
        for tag, name in (("_b1f", "mgraf"), ("", "jf")):
            x = pd.concat([pd.read_csv(f"{args.results}/{pre}_jf{tag}_fold{k}.csv") for k in (1, 2)])
            x = x[(x.condition == cond) & (x.cover == "cover1")].copy()
            x[name] = x[E].mean(axis=1) * CM
            parts.append(x.set_index(["fold", "subj", "cover", "frame"])[[name]])
        t = parts[0].join(parts[1])
        i = (t.mgraf - t.mgraf.median()).abs().idxmin()
        out[cond] = dict(fold=int(i[0]), subj=int(i[1]), cover=i[2], frame=int(i[3]),
                         mgraf=float(t.loc[i, "mgraf"]), jf=float(t.loc[i, "jf"]))
        print(cond, out[cond])
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
