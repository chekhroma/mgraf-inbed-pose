"""Fig. 1: block diagram of MGRAF (vector PDF).

    python figures/make_fig_overview.py --out Fig1.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, GREEN, RED = "#DCEBF7", "#FDE8D0", "#E3F2E1", "#C0392B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Fig1.pdf")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(6.85, 2.72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EFEFEF", fs=6.8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc,
                                    ec="#444444", lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, ls="-", color="#333333", rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color,
                                     ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    ys = [29.5, 22.0, 14.5]
    for y, m, sub in zip(ys, ["RGB\nimage", "Depth\nimage", "Thermal\nimage"], ["R", "D", "T"]):
        box(0.6, y, 9.6, 5.2, m, fc="white", fs=6.6)
        box(12.3, y, 14.4, 5.2, "ResNet-18 encoder\n+ decoder $\\rightarrow D_" + sub + "$", fc=BLUE, fs=6.5)
        arrow(10.5, y + 2.6, 12.1, y + 2.6)
    ax.plot([26.9, 27.9, 27.9, 73.0], [32.1, 32.1, 37.2, 37.2], color="#333333", lw=0.8)
    arrow(73.0, 37.2, 73.0, 32.9)
    ax.text(50.0, 37.5, "feature maps $D_R, D_D, D_T$", ha="center", va="bottom", fontsize=6.3)

    box(12.3, 3.6, 14.4, 7.2, "availability $a_m$\n(per sensor)\nquality map $q_m(p)$\n(per pixel)", fc=GREEN, fs=6.5)
    ax.text(19.5, 1.2, "computed from the inputs", ha="center", fontsize=6.0, style="italic", color="#555555")

    box(29.6, 22.0, 11.8, 10.4, "learned gate\n$g_{mj}(p)$\n(joint level)", fc=BLUE)
    for y in ys:
        arrow(26.9, y + 2.6, 29.4, min(max(y + 2.6, 23.2), 31.2))
    box(44.2, 18.5, 18.2, 13.9, "fusion weights\n$w_{mj}(p) \\propto a_m\\, q_m(p)\\, c_m\\, e^{g_{mj}(p)}$\n"
        "normalised over the\nthree sensors", fc=ORANGE, fs=6.6)
    arrow(41.6, 27.2, 44.0, 27.2)
    arrow(26.9, 7.2, 44.0, 19.6)
    box(65.4, 22.0, 15.2, 10.4, "per-joint fusion\n$F_j=\\Sigma_m\\, w_{mj} D_m$\n+ joint heads", fc=BLUE)
    arrow(62.6, 27.2, 65.2, 27.2)
    box(83.6, 22.0, 15.6, 10.4, "14 keypoints\n(final output)", fc="white", bold=True)
    arrow(80.8, 27.2, 83.4, 27.2)

    # inference-only consistency branch
    ax.add_patch(FancyBboxPatch((44.6, 0.8), 54.9, 15.0, boxstyle="round,pad=0.25,rounding_size=0.8", fc="none",
                                ec=RED, lw=0.9, ls=(0, (4, 2))))
    ax.text(45.3, 13.6, "inference only, no training", ha="left", fontsize=6.4, color=RED, fontweight="bold")
    box(46.0, 2.5, 13.0, 9.0, "single-modality\nkeypoints\n(same heads,\none sensor at a time)", fc="white", fs=6.3)
    box(61.5, 2.5, 12.0, 9.0, "pairwise distances\n$d_{RD}, d_{RT}, d_{DT}$\nper joint", fc="white", fs=6.3)
    box(76.0, 2.5, 11.0, 9.0, "odd-one-out\nscore $s_{mj}$\n(soft 2-of-3)", fc="white", fs=6.3)
    box(89.5, 2.5, 9.7, 9.0, "median over\n14 joints\n$\\rightarrow c_m$\n(frame level)", fc="white", fs=6.3)
    arrow(59.2, 7.0, 61.3, 7.0)
    arrow(73.7, 7.0, 75.8, 7.0)
    arrow(87.2, 7.0, 89.3, 7.0)
    arrow(70.0, 21.8, 56.0, 11.7, color="#777777")
    arrow(94.3, 11.7, 61.0, 18.3, ls=(0, (3, 2)), color=RED, rad=0.12)
    ax.text(86.0, 16.6, "$c_m$", fontsize=7.5, color=RED)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
