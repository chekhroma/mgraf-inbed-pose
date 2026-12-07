"""SOFTWARE TEST ONLY: writes a tiny random dataset with the SLP layout to check the pipeline.
Numbers produced from it mean nothing.

    python make_fake_slp.py --root _fake --n 6
"""
import argparse
import os

import cv2
import numpy as np
import scipy.io as sio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="_fake")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--frames", type=int, default=45)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for setting, n in (("danaLab", a.n), ("simLab", 2)):
        for s in range(1, n + 1):
            d = os.path.join(a.root, "SLP", setting, f"{s:05d}")
            _mk(d)
            np.save(os.path.join(d, "align_PTr_RGB.npy"), np.diag([84 / 1024, 192 / 576, 1]))
            np.save(os.path.join(d, "align_PTr_IR.npy"), np.diag([84 / 160, 192 / 120, 1]))
            np.save(os.path.join(d, "align_PTr_depth.npy"), np.diag([84 / 512, 192 / 424, 1]))
            jt = np.zeros((3, 14, 45))
            jt[0] = rng.uniform(300, 700, (14, 45))
            jt[1] = rng.uniform(100, 480, (14, 45))
            sio.savemat(os.path.join(d, "joints_gt_RGB.mat"), {"joints_gt": jt})
            for cov in ("uncover", "cover1", "cover2"):
                for m in ("RGB", "IR", "depthRaw"):
                    _mk(os.path.join(d, m, cov))
                for f in range(1, a.frames + 1):
                    cv2.imwrite(os.path.join(d, "RGB", cov, f"image_{f:06d}.png"), rng.integers(0, 255, (576, 1024, 3), dtype=np.uint8))
                    cv2.imwrite(os.path.join(d, "IR", cov, f"image_{f:06d}.png"), rng.integers(0, 255, (120, 160), dtype=np.uint8))
                    np.save(os.path.join(d, "depthRaw", cov, f"{f:06d}.npy"), rng.uniform(1500, 2500, (424, 512)).astype(np.float32))
    print("fake SLP written to", a.root)


def _mk(p):
    os.makedirs(p, exist_ok=True)
    return p


if __name__ == "__main__":
    main()
