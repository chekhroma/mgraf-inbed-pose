"""Fig. 3: mean error per condition and method on the confirmatory folds (participant means).

    python figures/make_fig_conditions.py --table paper_results/analysis_confirm_participants.csv --out Fig3.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

ROWS = [("quality_only", "Quality-only"), ("gated", "Gated"), ("attn_mask_drop", "Masked attention"),
        ("jf", "Base network"), ("jf_b1", "Per-joint consistency"), ("jf_b1f", "MGRAF (frame-level)")]
GROUPS = [
    ("Signal degradation", ["rgb_lowlight", "rgb_noise", "rgb_blur", "rgb_overexp", "depth_missing", "depth_noise",
                            "depth_bias", "thermal_contrast", "thermal_noise"]),
    ("Sensor loss", ["rgb_loss", "depth_loss", "thermal_loss", "rgb+depth_loss", "rgb+thermal_loss",
                     "depth+thermal_loss"]),
    ("Shift", ["rgb_shift", "depth_shift", "thermal_shift"]),
    ("Substitution", ["rgb_stale", "depth_stale", "thermal_stale", "rgb_other", "depth_other", "thermal_other"]),
    ("Double", ["rgb+depth_stale", "rgb+thermal_stale", "depth+thermal_stale"]),
]
LAB = {"rgb_lowlight": "R low light", "rgb_noise": "R noise", "rgb_blur": "R blur", "rgb_overexp": "R overexp.",
       "depth_missing": "D holes", "depth_noise": "D noise", "depth_bias": "D bias", "thermal_contrast": "T contrast",
       "thermal_noise": "T noise", "rgb_loss": "R", "depth_loss": "D", "thermal_loss": "T", "rgb+depth_loss": "R+D",
       "rgb+thermal_loss": "R+T", "depth+thermal_loss": "D+T", "rgb_shift": "R", "depth_shift": "D",
       "thermal_shift": "T", "rgb_stale": "R pose", "depth_stale": "D pose", "thermal_stale": "T pose",
       "rgb_other": "R person", "depth_other": "D person", "thermal_other": "T person",
       "rgb+depth_stale": "R+D", "rgb+thermal_stale": "R+T", "depth+thermal_stale": "D+T"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="paper_results/analysis_confirm_participants.csv")
    ap.add_argument("--out", default="Fig3.pdf")
    args = ap.parse_args()

    T = pd.read_csv(args.table)
    cols = [c for _, g in GROUPS for c in g]
    M = np.array([[T[T.config == cfg][f"c:{c}"].mean() for c in cols] for cfg, _ in ROWS])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, ax = plt.subplots(figsize=(6.85, 2.35))
    im = ax.imshow(M, cmap="YlOrRd", norm=LogNorm(vmin=3.8, vmax=32), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.1f}" if v < 9.95 else f"{v:.0f}", ha="center", va="center", fontsize=5.6,
                    color="white" if v > 12 else "black", fontweight="bold" if v <= M[:, j].min() + 1e-9 else "normal")
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
    ax.set_xticks(range(len(cols)), [LAB[c] for c in cols], rotation=90, fontsize=6.2)
    ax.tick_params(length=0)
    x = -0.5
    for name, g in GROUPS:
        ax.text(x + len(g) / 2, -0.85, name, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        x += len(g)
        if x < len(cols) - 0.5:
            ax.axvline(x, color="white", lw=2.2)
    ax.axhline(2.5, color="white", lw=1.4)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=[4, 5, 7, 10, 15, 20, 30])
    cb.ax.set_yticklabels(["4", "5", "7", "10", "15", "20", "30"], fontsize=6)
    cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.set_label("mean error, cm", fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out, dpi=600)


if __name__ == "__main__":
    main()
