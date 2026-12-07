"""Pose networks: single-modality baselines, standard fusion baselines, gated fusion and JointFusionNet.

All variants share the backbone (ResNet-18), the deconvolution head and the training budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from slp_data import DEPTH_H, DEPTH_W, N_JOINTS, cm_per_px

_CM_PER_DEPTH_PX = cm_per_px("danaLab")

MODALITIES = ("rgb", "depth", "thermal")
IN_CH = {"rgb": 3, "depth": 1, "thermal": 1}
MEAN = {"rgb": (0.388, 0.392, 0.376), "depth": (0.548,), "thermal": (0.192,)}
STD = {"rgb": (0.215, 0.226, 0.213), "depth": (0.189,), "thermal": (0.078,)}

Q_WIN = 31
Q_RGB_L0, Q_RGB_L1 = 0.04, 0.24
Q_RGB_SAT = 0.98
Q_DEPTH_MIN, Q_DEPTH_MAX = 0.05, 0.95
Q_THERM_C1 = 0.03
Q_FLOOR = 1e-8
# Learned logits are bounded to [-G_MAX, G_MAX], so that the learned preference can change the
# odds between channels by at most exp(2*G_MAX) and can never override q_m = 0.
G_MAX = 5.0


def _local_mean(x, k=Q_WIN):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


_IMMERKAER = torch.tensor([[1., -2., 1.], [-2., 4., -2.], [1., -2., 1.]]).view(1, 1, 3, 3)


def thermal_noise_sigma(t: torch.Tensor) -> torch.Tensor:
    k = _IMMERKAER.to(t.device, t.dtype)
    r = F.conv2d(t, k).abs()
    inside = (F.avg_pool2d((t > 0).float(), 3, stride=1) > 0.999).float()
    s = (r * inside).flatten(1).sum(1) / inside.flatten(1).sum(1).clamp_min(1)
    return (s * (torch.pi / 2) ** 0.5 / 6).view(-1, 1, 1, 1)


def quality_maps(inp: dict, thermal_noise_aware: bool = False) -> dict:
    q = {}
    if "rgb" in inp:
        lum = inp["rgb"].mean(1, keepdim=True)
        mean_l = _local_mean(lum)
        sat = _local_mean((lum > Q_RGB_SAT).float())
        q["rgb"] = ((mean_l - Q_RGB_L0) / (Q_RGB_L1 - Q_RGB_L0)).clamp(0, 1) * (1 - sat)
    if "depth" in inp:
        d = inp["depth"]
        q["depth"] = _local_mean(((d > Q_DEPTH_MIN) & (d < Q_DEPTH_MAX)).float())
    if "thermal" in inp:
        t = inp["thermal"]
        var = (_local_mean(t * t) - _local_mean(t) ** 2).clamp_min(0)
        if thermal_noise_aware:
            var = (var - thermal_noise_sigma(t) ** 2).clamp_min(0)
        alive = (_local_mean((t > 0).float()) > 0.5).float()
        q["thermal"] = (var.sqrt() / Q_THERM_C1).clamp(0, 1) * alive
    return q


class Encoder(nn.Module):
    def __init__(self, in_ch: int, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        if in_ch != 3:
            conv = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
            with torch.no_grad():
                wt = r.conv1.weight
                if in_ch < 3:
                    conv.weight.copy_(wt.mean(1, keepdim=True).repeat(1, in_ch, 1, 1))
                else:
                    conv.weight[:, :3] = wt
                    conv.weight[:, 3:] = wt.mean(1, keepdim=True)
            r.conv1 = conv
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)

    def forward(self, x):
        return self.body(x)


class Head(nn.Module):
    def __init__(self, in_ch=512, n_joints=N_JOINTS):
        super().__init__()
        layers, c = [], in_ch
        for _ in range(3):
            layers += [nn.ConvTranspose2d(c, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)]
            c = 256
        self.deconv = nn.Sequential(*layers)
        self.out = nn.Conv2d(256, n_joints, 1)

    def forward(self, f):
        return self.out(self.deconv(f))


def _norm(x, m):
    mean = torch.tensor(MEAN[m], device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(STD[m], device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


class PoseNet(nn.Module):

    def __init__(self, modalities, fusion, use_quality=True, modality_dropout=0.0, pretrained=True,
                 hard_mask=False, learned_gate=True, thermal_noise_aware=False):
        super().__init__()
        self.thermal_noise_aware = thermal_noise_aware
        self.mods = tuple(modalities)
        self.fusion = fusion
        self.use_quality = use_quality
        self.p_drop = modality_dropout
        self.hard_mask = hard_mask
        self.learned_gate = learned_gate
        if fusion == "single":
            assert len(self.mods) == 1
        if fusion in ("single", "early"):
            self.enc = Encoder(sum(IN_CH[m] for m in self.mods), pretrained)
            self.head = Head()
        elif fusion == "late":
            self.encs = nn.ModuleDict({m: Encoder(IN_CH[m], pretrained) for m in self.mods})
            self.heads = nn.ModuleDict({m: Head() for m in self.mods})
        elif fusion in ("attention", "gated"):
            self.encs = nn.ModuleDict({m: Encoder(IN_CH[m], pretrained) for m in self.mods})
            self.gate = nn.Sequential(nn.Conv2d(512 * len(self.mods), 256, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(256, len(self.mods), 1))
            self.head = Head()
        else:
            raise ValueError(fusion)
        self.last_weights = None

    def _drop(self, inp):
        if not (self.training and self.p_drop > 0 and len(self.mods) > 1):
            return inp
        b = next(iter(inp.values())).shape[0]
        dev = next(iter(inp.values())).device
        keep = torch.rand(b, len(self.mods), device=dev) >= self.p_drop
        none = ~keep.any(1)
        if none.any():
            keep[none, torch.randint(len(self.mods), (int(none.sum()),), device=dev)] = True
        return {m: inp[m] * keep[:, i].view(b, 1, 1, 1).float() for i, m in enumerate(self.mods)}

    def forward(self, batch):
        inp = self._drop({m: batch[m] for m in self.mods})
        if self.fusion in ("single", "early"):
            x = torch.cat([_norm(inp[m], m) for m in self.mods], 1)
            return self.head(self.enc(x))
        if self.fusion == "late":
            return torch.stack([self.heads[m](self.encs[m](_norm(inp[m], m))) for m in self.mods]).mean(0)
        feats = [self.encs[m](_norm(inp[m], m)) for m in self.mods]
        logits = self.gate(torch.cat(feats, 1)).float()
        logits = G_MAX * torch.tanh(logits / G_MAX)
        if not self.learned_gate:
            logits = torch.zeros_like(logits)
        if self.fusion == "gated" and self.use_quality:
            q = quality_maps({m: v.float() for m, v in inp.items()}, getattr(self, "thermal_noise_aware", False))
            qf = torch.cat([F.adaptive_avg_pool2d(q[m], logits.shape[-2:]) for m in self.mods], 1)
            logits = logits + torch.log(qf + Q_FLOOR)
        if self.hard_mask:
            logits = logits + torch.log(availability(inp, self.mods))[..., None, None]
        w = torch.softmax(logits, 1)
        self.last_weights = w.detach()
        fused = sum(w[:, i:i + 1].to(f.dtype) * f for i, f in enumerate(feats))
        return self.head(fused)


def availability(inp: dict, mods) -> torch.Tensor:
    return torch.stack([(inp[m].flatten(1).abs().amax(1) > 0).float() for m in mods], 1)


class JointFusionNet(nn.Module):
    """Joint-level reliability-aware fusion:

        w_mj(p) = a_m q_m(p)^alpha c_mj^beta exp(gamma g_mj(p)) / sum_k (same for k),   F_j(p) = sum_m w_mj(p) D_m(p)

    a_m - availability, q_m - analytic quality map, c_mj - cross-modal consistency (applied at inference),
    g_mj - bounded learned per-joint logit. An unavailable modality or a pixel with q_m = 0 gets exactly zero weight.
    """

    def __init__(self, modalities=MODALITIES, per_joint=True, cf_lambda=0.0, cf_T=0.5, alpha=1.0,
                 modality_dropout=0.25, use_quality=True, pretrained=True, hidden=64,
                 beta=0.0, gamma=1.0, tau_cm=5.0, uni_heads=False, lambda_uni=1.0, cf_start=1, cf_ramp=0,
                 thermal_noise_aware=False, uni_mode=None):
        super().__init__()
        self.mods = tuple(modalities)
        self.fusion = "joint"
        self.per_joint, self.cf_lambda, self.cf_T, self.alpha = per_joint, cf_lambda, cf_T, alpha
        self.use_quality, self.p_drop = use_quality, modality_dropout
        self.beta, self.gamma, self.tau_cm, self.lambda_uni = beta, gamma, tau_cm, lambda_uni
        self.cf_start, self.cf_ramp, self.epoch = cf_start, cf_ramp, None
        self.thermal_noise_aware = thermal_noise_aware
        self.uni_mode = uni_mode or ("probe" if uni_heads else "none")
        assert beta == 0 or self.uni_mode != "none", "consistency needs unimodal predictions"
        M, J = len(self.mods), N_JOINTS
        self.encs = nn.ModuleDict({m: Encoder(IN_CH[m], pretrained) for m in self.mods})
        self.gate = nn.Sequential(nn.Conv2d(512 * M, 256, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(256, M * (J if per_joint else 1), 1))
        self.trunk = Head().deconv
        self.jh1 = nn.Conv2d(J * 256, J * hidden, 1, groups=J)
        self.jh2 = nn.Conv2d(J * hidden, J, 1, groups=J)
        self.uni = nn.Conv2d(M * 256, M * J, 1, groups=M) if uni_heads else None
        self.last_weights = self.last_joint_weights = None
        self.last_uni = self.last_conf = self.last_peak = self.last_c = None
        self.aux_loss = None

    _drop = PoseNet._drop

    def _cf_weight(self):
        e = self.epoch if self.epoch is not None else 10 ** 6
        if self.cf_lambda <= 0 or e < self.cf_start:
            return 0.0
        if self.cf_ramp > 0:
            return self.cf_lambda * min(1.0, (e - self.cf_start + 1) / self.cf_ramp)
        return self.cf_lambda

    @staticmethod
    def _to_cm(xy, hw):
        h, w = hw
        sc = torch.tensor([DEPTH_W / w, DEPTH_H / h], device=xy.device) * _CM_PER_DEPTH_PX
        return xy * sc

    def _consistency(self, uni_xy, a):
        """Consistency: s_m = max(0, min(d_mk, d_ml) - d_kl), log c_m = -s_m^2 / (2 tau^2); defined for three modalities."""
        B, M, J, _ = uni_xy.shape
        d = (uni_xy[:, :, None] - uni_xy[:, None]).norm(dim=-1)
        logc = torch.zeros(B, M, J, device=uni_xy.device)
        if M != 3:
            return logc
        for m in range(3):
            k, l = [i for i in range(3) if i != m]
            s = (torch.minimum(d[:, m, k], d[:, m, l]) - d[:, k, l] - getattr(self, "cons_margin_cm", 0.0)).clamp_min(0)
            agg = getattr(self, "cons_agg", "joint")
            if agg != "joint":
                # frame-level consistency (final method): median of s over the joints of a frame, applied to every joint;
                # mean / trimmed / max are ablations
                sf = s.float()
                if agg == "frame":
                    S = torch.quantile(sf, 0.5, dim=1, keepdim=True)
                elif agg == "mean":
                    S = sf.mean(1, keepdim=True)
                elif agg == "trimmed":
                    q = J // 4
                    S = sf.sort(1).values[:, q:J - q].mean(1, keepdim=True)
                elif agg == "max":
                    S = sf.amax(1, keepdim=True)
                else:
                    raise ValueError(f"cons_agg={agg}")
                s = S.expand_as(s)
            hard = float(getattr(self, "cons_hard", 0.0))
            if hard > 0:
                logc[:, m] = torch.where(s > hard, torch.full_like(s, -1e4), torch.zeros_like(s))
            else:
                logc[:, m] = -s ** 2 / (2 * self.tau_cm ** 2)
        return logc * (a.sum(1) == 3).float()[:, None, None]

    def _logits(self, inp, feats, out_hw, logc=None):
        B, M, J = feats[0].shape[0], len(self.mods), N_JOINTS
        g = self.gate(torch.cat(feats, 1)).float()
        g = G_MAX * torch.tanh(g / G_MAX)
        g = F.interpolate(g, size=out_hw, mode="bilinear", align_corners=False)
        g = g.view(B, M, J if self.per_joint else 1, *out_hw)
        la = torch.log(availability(inp, self.mods)).view(B, M, 1, 1, 1)
        base = self.gamma * g + la
        out = base
        if self.use_quality and self.alpha != 0:
            q = quality_maps({m: v.float() for m, v in inp.items()}, getattr(self, "thermal_noise_aware", False))
            q = torch.stack([F.adaptive_avg_pool2d(q[m], out_hw) for m in self.mods], 1)
            lq = torch.where(q > 0, self.alpha * torch.log(q.clamp_min(1e-30)), torch.full_like(q, float("-inf")))
            full = base + lq
            none_ok = torch.isinf(full).all(1, keepdim=True)
            out = torch.where(none_ok, base.expand_as(full), full)
        if logc is not None and self.beta != 0:
            out = out + self.beta * logc[..., None, None]
        return out

    def _heads(self, D, w):
        B, M, C, h, wd = D.shape
        Fj = torch.einsum("bmjhw,bmchw->bjchw", w.to(D.dtype), D).reshape(B, -1, h, wd)
        return self.jh2(F.relu(self.jh1(Fj)))

    def forward(self, batch):
        inp = self._drop({m: batch[m] for m in self.mods})
        feats = [self.encs[m](_norm(inp[m], m)) for m in self.mods]
        B, M = feats[0].shape[0], len(self.mods)
        D = self.trunk(torch.cat(feats, 0))
        D = D.view(M, B, *D.shape[1:]).transpose(0, 1)
        hw = D.shape[-2:]
        a = availability(inp, self.mods)
        U = logc = uni_xy = None
        self.last_xy = None
        mode = getattr(self, "uni_mode", "probe" if self.uni is not None else "none")
        if mode == "probe" and self.uni is not None:
            U = self.uni(D.reshape(B, -1, *hw)).view(B, M, N_JOINTS, *hw)
        elif mode == "heads" and (self.beta != 0 or not self.training):
            with torch.no_grad():
                Us = []
                for m in range(M):
                    oh = torch.zeros(B, M, N_JOINTS, *hw, device=D.device)
                    oh[:, m] = 1
                    Us.append(self._heads(D, oh))
                U = torch.stack(Us, 1)
        if U is not None:
            with torch.no_grad():
                uni_px = decode(U.detach().float().reshape(B * M, N_JOINTS, *hw)).view(B, M, N_JOINTS, 2)
                uni_xy = self._to_cm(uni_px, hw)
                if getattr(self, "rel_mode", "consistency") == "peak":
                    pk = U.detach().float().flatten(3).amax(3)
                    logc = torch.log(pk.clamp_min(1e-3))
                else:
                    logc = self._consistency(uni_xy, a)
                if getattr(self, "fuse_out", "") == "median":
                    n = a.sum(1)
                    med = uni_px.median(1).values
                    mean = (uni_px * a[:, :, None, None]).sum(1) / n.clamp_min(1)[:, None, None]
                    self.last_xy = torch.where((n == 3)[:, None, None], med, mean)
            self.last_uni, self.last_c = U.detach(), logc.exp()
        logits = self._logits(inp, feats, hw, logc)
        w = torch.softmax(logits, 1)
        if w.shape[2] == 1:
            w = w.expand(-1, -1, N_JOINTS, -1, -1)
        self.last_joint_weights = w.detach()
        self.last_weights = w.detach().mean(2)
        hm = self._heads(D, w)
        with torch.no_grad():
            hmf = hm.detach().float()
            self.last_peak = hmf.flatten(2).amax(2)
            if uni_xy is not None:
                fx = self._to_cm(decode(hmf), hw)
                dist = (uni_xy - fx[:, None]).norm(dim=-1)
                dbar = (dist * a[:, :, None]).sum(1) / a.sum(1, keepdim=True).clamp_min(1)
                self.last_conf = self.last_peak * torch.exp(-dbar ** 2 / (2 * self.tau_cm ** 2))
        self.aux_loss = None
        if self.training and "heatmap" in batch:
            terms = []
            lam = self._cf_weight()
            if lam > 0:
                terms.append(lam * self._cf_loss(D, logits, w, hm, batch["heatmap"]))
            if mode == "probe" and U is not None and self.lambda_uni > 0:
                per = ((U.float() - batch["heatmap"][:, None]) ** 2).flatten(2).mean(2)
                terms.append(self.lambda_uni * 1000 * (per * a).sum() / a.sum().clamp_min(1))
            if terms:
                self.aux_loss = sum(terms)
        return hm

    def _cf_loss(self, D, logits, w, hm, target):
        M = len(self.mods)
        avail = torch.isfinite(logits).flatten(2).any(2)
        with torch.no_grad():
            L_all = ((hm.float() - target) ** 2).flatten(2).mean(2)
            delta = torch.zeros(*L_all.shape[:1], M, L_all.shape[1], device=hm.device)
            for m in range(M):
                lg = logits.clone()
                lg[:, m] = float("-inf")
                ok = torch.isfinite(lg).any(1, keepdim=True)
                wm = torch.where(ok, torch.softmax(torch.where(ok, lg, torch.zeros_like(lg)), 1), torch.zeros_like(lg))
                if not self.per_joint:
                    wm = wm.expand(-1, -1, N_JOINTS, -1, -1)
                L_m = ((self._heads(D, wm).float() - target) ** 2).flatten(2).mean(2)
                delta[:, m] = (L_m - L_all) / (L_all + 1e-6)
            n_av = avail.sum(1)
            valid = (n_av >= 2)[:, None] & (target.flatten(2).amax(2) > 0.5)
            d = torch.where(avail[:, :, None], delta / self.cf_T, torch.full_like(delta, float("-inf")))
            r = torch.softmax(d, 1)
            dm = torch.where(avail[:, :, None], delta, torch.nan)
            c = (dm.nan_to_num(-1e9).amax(1) - dm.nan_to_num(1e9).amin(1)).clamp(0, 1) * valid
        tw = target / target.flatten(2).sum(2).clamp_min(1e-6)[..., None, None]
        wbar = (w * tw[:, None]).flatten(3).sum(3)
        kl = (r * (torch.log(r.clamp_min(1e-8)) - torch.log(wbar.clamp_min(1e-6)))).sum(1)
        return (c * kl).sum() / c.sum().clamp_min(1.0)


# Configurations evaluated in the paper. All share backbone, head, training schedule and data.
CONFIGS = {
    "rgb":            dict(modalities=("rgb",), fusion="single"),
    "depth":          dict(modalities=("depth",), fusion="single"),
    "thermal":        dict(modalities=("thermal",), fusion="single"),
    "early_concat":   dict(modalities=MODALITIES, fusion="early"),
    "late_average":   dict(modalities=MODALITIES, fusion="late"),
    "learned_attn":   dict(modalities=MODALITIES, fusion="attention"),
    "gated":          dict(modalities=MODALITIES, fusion="gated", use_quality=True, modality_dropout=0.25),
    "gated_no_q":     dict(modalities=MODALITIES, fusion="gated", use_quality=False, modality_dropout=0.25),
    "gated_no_drop":  dict(modalities=MODALITIES, fusion="gated", use_quality=True, modality_dropout=0.0),
    "gated_rgb_d":    dict(modalities=("rgb", "depth"), fusion="gated", use_quality=True, modality_dropout=0.25),
    "gated_rgb_t":    dict(modalities=("rgb", "thermal"), fusion="gated", use_quality=True, modality_dropout=0.25),
    "gated_d_t":      dict(modalities=("depth", "thermal"), fusion="gated", use_quality=True, modality_dropout=0.25),
    "attn_mask_drop": dict(modalities=MODALITIES, fusion="gated", use_quality=False, modality_dropout=0.25,
                           hard_mask=True),
    "quality_only":   dict(modalities=MODALITIES, fusion="gated", use_quality=True, modality_dropout=0.25,
                           learned_gate=False),
    "jf_shared":      dict(net="joint", per_joint=False, cf_lambda=0.0),
    "jf_shared_cf":   dict(net="joint", per_joint=False, cf_lambda=0.3),
    "jf":             dict(net="joint", per_joint=True, cf_lambda=0.0),
    "jf_cf":          dict(net="joint", per_joint=True, cf_lambda=0.3),
    "jf_cf_weak":     dict(net="joint", per_joint=True, cf_lambda=0.05),
    "jf_cf_delayed":  dict(net="joint", per_joint=True, cf_lambda=0.05, cf_start=6),
    "jf_cf_ramp":     dict(net="joint", per_joint=True, cf_lambda=0.05, cf_start=6, cf_ramp=4),
    "jf_cf_veryweak": dict(net="joint", per_joint=True, cf_lambda=0.01, cf_start=6),
    "jf_uni":                 dict(net="joint", per_joint=True, uni_heads=True, alpha=1.0, beta=0.0, gamma=1.0),
    "jf_consistency":         dict(net="joint", per_joint=True, uni_heads=True, alpha=0.0, beta=1.0, gamma=1.0),
    "quality_consistency":    dict(net="joint", per_joint=True, uni_heads=True, alpha=1.0, beta=1.0, gamma=0.0),
    "jf_quality_consistency": dict(net="joint", per_joint=True, uni_heads=True, alpha=1.0, beta=1.0, gamma=1.0),
    "jf_cons":        dict(net="joint", per_joint=True, uni_mode="heads", alpha=1.0, beta=1.0, gamma=1.0),
    "jf_cons_noq":    dict(net="joint", per_joint=True, uni_mode="heads", alpha=0.0, beta=1.0, gamma=1.0),
    "qc_cons":        dict(net="joint", per_joint=True, uni_mode="heads", alpha=1.0, beta=1.0, gamma=0.0),
}


def build(name: str, pretrained=True) -> nn.Module:
    cfg = dict(CONFIGS[name])
    if cfg.pop("net", None) == "joint":
        return JointFusionNet(pretrained=pretrained, **cfg)
    return PoseNet(pretrained=pretrained, **cfg)


def decode(heatmaps: torch.Tensor) -> torch.Tensor:
    b, j, h, w = heatmaps.shape
    flat = heatmaps.reshape(b, j, -1)
    idx = flat.argmax(-1)
    x = (idx % w).float()
    y = (idx // w).float()
    hm = heatmaps
    xi, yi = x.long(), y.long()
    bi = torch.arange(b, device=hm.device)[:, None].expand(b, j)
    ji = torch.arange(j, device=hm.device)[None].expand(b, j)
    def at(yy, xx):
        return hm[bi, ji, yy.clamp(0, h - 1), xx.clamp(0, w - 1)]
    dx = torch.sign(at(yi, xi + 1) - at(yi, xi - 1)) * 0.25
    dy = torch.sign(at(yi + 1, xi) - at(yi - 1, xi)) * 0.25
    return torch.stack([x + dx, y + dy], -1)
