"""SLP dataset loader (RGB, Kinect v2 depth, LWIR thermal; danaLab and simLab).

All modalities are warped into the depth-camera plane (424 x 512 px) and returned in [0, 1].
"""
from __future__ import annotations

import os
import zlib
from dataclasses import dataclass

import cv2
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

COVERS = ("uncover", "cover1", "cover2")
N_FRAMES = 45
N_JOINTS = 14
JOINT_NAMES = ("R_Ankle", "R_Knee", "R_Hip", "L_Hip", "L_Knee", "L_Ankle", "R_Wrist",
               "R_Elbow", "R_Shoulder", "L_Shoulder", "L_Elbow", "L_Wrist", "Thorax", "Head")
FLIP_PAIRS = ((0, 5), (1, 4), (2, 3), (6, 11), (7, 10), (8, 9))
HEAD, THORAX = 13, 12

SETTINGS = {
    "danaLab": dict(n_subj=102, d_bed=2.101),
    "simLab": dict(n_subj=7, d_bed=2.264),
}
DEPTH_F = 367.8
DEPTH_W, DEPTH_H = 424, 512
DEPTH_MAX_MM = 4000.0

PERTURBATIONS = ("none", "lowlight", "rgb_loss")


def cm_per_px(setting: str) -> float:
    """Metric scale of one depth-image pixel at the mattress plane, cm."""
    return SETTINGS[setting]["d_bed"] * 100.0 / DEPTH_F


@dataclass(frozen=True)
class Sample:
    setting: str
    subj: int
    cover: str
    frame: int


def subject_dir(root: str, setting: str, subj: int) -> str:
    return os.path.join(root, "SLP", setting, f"{subj:05d}")


def _available(root, setting, subj, cover, frame):
    d = subject_dir(root, setting, subj)
    return (os.path.exists(os.path.join(d, "RGB", cover, f"image_{frame:06d}.png")) and
            os.path.exists(os.path.join(d, "IR", cover, f"image_{frame:06d}.png")) and
            os.path.exists(os.path.join(d, "depthRaw", cover, f"{frame:06d}.npy")))


def build_index(root: str, setting: str, subjects, covers=COVERS, check=True):
    return [Sample(setting, s, c, f) for s in subjects for c in covers for f in range(1, N_FRAMES + 1)
            if not check or _available(root, setting, s, c, f)]


def _to_depth(PTr_mod: np.ndarray, PTr_depth: np.ndarray) -> np.ndarray:
    H = np.linalg.inv(PTr_depth) @ PTr_mod
    return H / H[2, 2]


def _apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ H.T
    return p[:, :2] / p[:, 2:3]


def _read_gray01(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale


class SubjectMeta:

    def __init__(self, root: str, setting: str, subj: int):
        d = subject_dir(root, setting, subj)
        P_rgb = np.load(os.path.join(d, "align_PTr_RGB.npy"))
        P_ir = np.load(os.path.join(d, "align_PTr_IR.npy"))
        P_d = np.load(os.path.join(d, "align_PTr_depth.npy"))
        self.H_rgb = _to_depth(P_rgb, P_d)
        self.H_ir = _to_depth(P_ir, P_d)
        jt = sio.loadmat(os.path.join(d, "joints_gt_RGB.mat"))["joints_gt"]
        jt = np.transpose(jt, (2, 1, 0)).astype(np.float64)
        jt[:, :, :2] -= 1.0
        self.joints_depth = np.stack([_apply_h(self.H_rgb, jt[f, :, :2]) for f in range(jt.shape[0])])
        self.dir = d


class SLPDataset(Dataset):

    def __init__(self, root, samples, input_hw=(384, 320), heat_stride=4, sigma=2.0,
                 train=False, perturbation="none", seed=0, cache_dir=None):
        self.root, self.samples = root, list(samples)
        self.in_h, self.in_w = input_hw
        self.stride, self.sigma = heat_stride, sigma
        self.train, self.perturbation = train, perturbation
        self.rng = np.random.default_rng(seed)
        self.cache_dir = cache_dir
        self._meta: dict[tuple, SubjectMeta] = {}
        self._cache: dict[tuple, dict] = {}

    def __len__(self):
        return len(self.samples)

    def meta(self, s: Sample) -> SubjectMeta:
        k = (s.setting, s.subj)
        if k not in self._meta:
            self._meta[k] = SubjectMeta(self.root, s.setting, s.subj)
        return self._meta[k]

    def _read(self, s: Sample):
        if self.cache_dir:
            k = (s.setting, s.subj)
            if k not in self._cache:
                self._cache[k] = load_cache(self.cache_dir, s.setting, s.subj)
            c = self._cache[k]
            i = COVERS.index(s.cover) * N_FRAMES + s.frame - 1
            rgb = c["rgb"][i].astype(np.float32) / 255.0
            dep = np.clip(c["depth"][i].astype(np.float32) / DEPTH_MAX_MM, 0.0, 1.0)
            thr = c["thermal"][i].astype(np.float32)
            return rgb, dep, thr, c["joints"][i].copy()
        return self._read_raw(s)

    def _read_raw(self, s: Sample):
        m = self.meta(s)
        rgb = cv2.imread(os.path.join(m.dir, "RGB", s.cover, f"image_{s.frame:06d}.png"), cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(os.path.join(m.dir, "RGB", s.cover, f"image_{s.frame:06d}.png"))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        thr = _read_gray01(os.path.join(m.dir, "IR", s.cover, f"image_{s.frame:06d}.png"))
        dep = np.load(os.path.join(m.dir, "depthRaw", s.cover, f"{s.frame:06d}.npy")).astype(np.float32)
        dep = np.clip(dep / DEPTH_MAX_MM, 0.0, 1.0)
        size = (DEPTH_W, DEPTH_H)
        rgb = cv2.warpPerspective(rgb, m.H_rgb, size, flags=cv2.INTER_LINEAR, borderValue=0)
        thr = cv2.warpPerspective(thr, m.H_ir, size, flags=cv2.INTER_LINEAR, borderValue=0)
        if dep.shape[::-1] != size:
            dep = cv2.resize(dep, size, interpolation=cv2.INTER_NEAREST)
        return rgb, dep, thr, m.joints_depth[s.frame - 1].copy()

    def _perturb(self, rgb, rng):
        if self.perturbation == "lowlight":
            x = rgb * 0.08
            x = x + rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(x * 0.002 + 0.01 ** 2)
            rgb = np.round(np.clip(x, 0, 1) * 255) / 255
        elif self.perturbation == "rgb_loss":
            rgb = np.zeros_like(rgb)
        return rgb.astype(np.float32)

    def __getitem__(self, i):
        s = self.samples[i]
        rgb, dep, thr, jts = self._read(s)
        rng = np.random.default_rng(int(torch.randint(1 << 31, (1,))) if self.train else
                                    zlib.crc32(f"{s.setting}/{s.subj}/{s.cover}/{s.frame}".encode()))
        if callable(self.perturbation):
            rgb, dep, thr = self.perturbation(rgb, dep, thr, rng, s, self)
        elif self.perturbation != "none":
            rgb = self._perturb(rgb, rng)

        sx, sy = self.in_w / DEPTH_W, self.in_h / DEPTH_H
        A = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], np.float64)
        flip = False
        if self.train:
            ang = rng.uniform(-15, 15)
            sc = rng.uniform(0.9, 1.1)
            c = (self.in_w / 2, self.in_h / 2)
            R = np.vstack([cv2.getRotationMatrix2D(c, ang, sc), [0, 0, 1]])
            T = np.array([[1, 0, rng.uniform(-12, 12)], [0, 1, rng.uniform(-12, 12)], [0, 0, 1]])
            A = T @ R @ A
            if rng.random() < 0.5:
                flip = True
                A = np.array([[-1, 0, self.in_w - 1], [0, 1, 0], [0, 0, 1]]) @ A
        M = A[:2]
        out = (self.in_w, self.in_h)
        rgb_i = cv2.warpAffine(rgb, M, out, flags=cv2.INTER_LINEAR, borderValue=0)
        thr_i = cv2.warpAffine(thr, M, out, flags=cv2.INTER_LINEAR, borderValue=0)
        dep_i = cv2.warpAffine(dep, M, out, flags=cv2.INTER_NEAREST, borderValue=0)
        j_in = _apply_h(A, jts)
        if flip:
            j_in = j_in.copy()
            for a, b in FLIP_PAIRS:
                j_in[[a, b]] = j_in[[b, a]]

        hm = self._heatmaps(j_in)
        return {
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb_i.transpose(2, 0, 1))),
            "depth": torch.from_numpy(dep_i[None]),
            "thermal": torch.from_numpy(thr_i[None]),
            "heatmap": torch.from_numpy(hm),
            "joints_depth": torch.from_numpy(jts.astype(np.float32)),
            "inv_affine": torch.from_numpy(np.linalg.inv(A).astype(np.float32)),
            "subj": s.subj, "frame": s.frame, "cover": s.cover, "setting": s.setting,
        }

    def _heatmaps(self, j_in):
        hh, ww = self.in_h // self.stride, self.in_w // self.stride
        ys, xs = np.mgrid[0:hh, 0:ww].astype(np.float32)
        hm = np.zeros((N_JOINTS, hh, ww), np.float32)
        for k, (x, y) in enumerate(j_in / self.stride):
            if -3 <= x < ww + 3 and -3 <= y < hh + 3:
                hm[k] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * self.sigma ** 2))
        return hm


def _cache_paths(cache_dir, setting, subj):
    base = os.path.join(cache_dir, setting, f"{subj:05d}")
    return {k: f"{base}_{k}.npy" for k in ("rgb", "depth", "thermal", "joints")}


def build_cache(root, cache_dir, setting, subj):
    paths = _cache_paths(cache_dir, setting, subj)
    if all(os.path.exists(p) for p in paths.values()):
        return
    os.makedirs(os.path.dirname(paths["rgb"]), exist_ok=True)
    ds = SLPDataset(root, build_index(root, setting, [subj]))
    n = len(COVERS) * N_FRAMES
    rgb = np.zeros((n, DEPTH_H, DEPTH_W, 3), np.uint8)
    dep = np.zeros((n, DEPTH_H, DEPTH_W), np.uint16)
    thr = np.zeros((n, DEPTH_H, DEPTH_W), np.float16)
    jts = np.zeros((n, N_JOINTS, 2), np.float64)
    for s in ds.samples:
        i = COVERS.index(s.cover) * N_FRAMES + s.frame - 1
        r, d, t, j = ds._read_raw(s)
        rgb[i] = np.round(np.clip(r, 0, 1) * 255)
        dep[i] = np.round(d * DEPTH_MAX_MM)
        thr[i] = t
        jts[i] = j
    for k, v in (("joints", jts), ("thermal", thr), ("depth", dep), ("rgb", rgb)):
        np.save(paths[k] + ".tmp.npy", v)
        os.replace(paths[k] + ".tmp.npy", paths[k])


def load_cache(cache_dir, setting, subj):
    return {k: np.load(p, mmap_mode="r") for k, p in _cache_paths(cache_dir, setting, subj).items()}
